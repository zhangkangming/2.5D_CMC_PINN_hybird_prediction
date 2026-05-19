import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import os


class ThermoMechanicalDatasetPINN(Dataset):
    """
    热力耦合 PINN/DEM 解耦数据集：
    - Data点 (1%)：均匀分层抽样，用于锚定刚体平移/旋转并提供数值标尺。
    - PDE点 (30%)：全空间动态重采样，用于计算 DEM 应变能/热耗散泛函。
    """

    def __init__(self,
                 npz_file,
                 data_ratio=0.01,
                 pde_ratio=0.30,
                 random_state=42):

        self.npz_file = npz_file
        self.data_ratio = data_ratio
        self.pde_ratio = pde_ratio
        self.random_state = random_state

        # 归一化统计量
        self.output_std = None
        self.output_mean = None
        self.input_std = None
        self.input_mean = None

        self.pde_inputs_tensor = None
        self.pde_mask_matrix = None
        self.pde_mask_warp = None
        self.pde_mask_weft = None
        self.num_pde = None

        self.data_indices = None
        self.data_inputs_tensor = None
        self.data_outputs_tensor = None
        self.num_data = None

        self.norm_stats = None

        np.random.seed(random_state)

        if not os.path.exists(npz_file):
            raise FileNotFoundError(f"NPZ文件不存在: {npz_file}")

        print(f"加载热力耦合 NPZ 数据文件: {npz_file}")
        data = np.load(npz_file)

        # ===== 原始数据提取 =====
        self.coords = data["coords"]
        self.region = data["region"]
        self.parameters = data["parameters"]
        self.fields = data["fields"] # 此处 fields 是 4D 的 (T, u, v, w)
        self.ptr = data["ptr"]

        # ===== 展平处理 =====
        self.coords_flat = self.coords.reshape(-1, 3)
        self.region_flat = self.region.reshape(-1)
        self.fields_flat = self.fields.reshape(-1, 4)

        points_per_sample = np.diff(self.ptr)
        self.params_flat = np.repeat(self.parameters, points_per_sample, axis=0)

        print(f"总数据点数: {len(self.coords_flat)}")

        # 确定设备 (GPU加速数据提取与供给)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # ===== 核心执行步骤 =====
        self.sample_data_points()  # Step 1: 抽取固定比例监督数据
        self.compute_normalization_stats()  # Step 2: 计算全局归一化
        self.prepare_data_tensors()  # Step 3: 归一化并加载 Data Tensors
        self.resample_pde()  # Step 4: 动态初始化 PDE Tensors

    # =========================================================
    #  1. Data 点采样（均匀分层采样，防止刚体位移）
    # =========================================================
    def sample_data_points(self):
        """对 Data 点执行按区域的均匀分层抽样，充当力学的边界/刚体锚定点"""
        print(f"执行 Data 点均匀分层采样 (锚定刚体位移)，比例: {self.data_ratio}")

        num_samples = len(self.ptr) - 1
        selected_indices = []

        for i in range(num_samples):
            start = self.ptr[i]
            end = self.ptr[i + 1]
            curr_region = self.region_flat[start:end]

            # 分别在基体(0), 经纱(1), 纬纱(2)中按比例抽取，确保各材料都有锚点
            for label in [0, 1, 2]:
                local_idx = np.where(curr_region == label)[0]
                if len(local_idx) == 0:
                    continue

                n_samples = max(1, int(len(local_idx) * self.data_ratio))
                sampled = np.random.choice(local_idx, n_samples, replace=False)
                selected_indices.extend(sampled + start)

        self.data_indices = np.array(selected_indices)
        print(f" Data 点采样完成: 共 {len(self.data_indices)} 个监督数据点。")

    # =========================================================
    #  2. 归一化（全局统计，处理 4D 场）
    # =========================================================
    def compute_normalization_stats(self):
        # 输入：坐标(3) + 区域(1) + 参数(4) = 8D
        inputs = np.column_stack([
            self.coords_flat,
            self.region_flat.reshape(-1, 1),
            self.params_flat
        ])

        self.input_mean = inputs.mean(axis=0)
        self.input_std = inputs.std(axis=0)
        self.input_std[self.input_std == 0] = 1.0

        # 输出：(T, u, v, w) = 4D，按列独立归一化
        outputs = self.fields_flat
        self.output_mean = outputs.mean(axis=0)
        self.output_std = outputs.std(axis=0)
        self.output_std[self.output_std == 0] = 1.0

        self.norm_stats = {
            'input_mean': self.input_mean,
            'input_std': self.input_std,
            'output_mean': self.output_mean,
            'output_std': self.output_std
        }

    # =========================================================
    #  3. 准备 Data Tensors
    # =========================================================
    def prepare_data_tensors(self):
        data_inputs = np.column_stack([
            self.coords_flat[self.data_indices],
            self.region_flat[self.data_indices].reshape(-1, 1),
            self.params_flat[self.data_indices]
        ])

        data_outputs = self.fields_flat[self.data_indices]

        # 归一化操作
        data_inputs = (data_inputs - self.input_mean) / self.input_std
        data_outputs = (data_outputs - self.output_mean) / self.output_std

        # 直接常驻 GPU
        self.data_inputs_tensor = torch.tensor(data_inputs, dtype=torch.float32, device=self.device)
        self.data_outputs_tensor = torch.tensor(data_outputs, dtype=torch.float32, device=self.device)

        self.num_data = len(self.data_indices)

    # =========================================================
    #  4. PDE 点动态采样
    # =========================================================
    def resample_pde(self, pde_ratio=0.30):
        """按样本、按材料区域分层抽取 PDE 配点，供物理损失计算"""
        print(f"动态重采样 PDE 配点，抽取比例: {pde_ratio * 100}%")

        num_samples = len(self.ptr) - 1
        pde_indices = []

        for i in range(num_samples):
            start = self.ptr[i]
            end = self.ptr[i + 1]
            curr_region = self.region_flat[start:end]

            for label in [0, 1, 2]:
                local_idx = np.where(curr_region == label)[0]
                if len(local_idx) == 0:
                    continue

                num_pde = max(1, int(len(local_idx) * self.pde_ratio))
                curr_pde = np.random.choice(local_idx, size=num_pde, replace=False)
                pde_indices.extend(curr_pde + start)

        pde_indices = np.array(pde_indices)
        np.random.shuffle(pde_indices)

        pde_coords = self.coords_flat[pde_indices]
        pde_region = self.region_flat[pde_indices]
        pde_params = self.params_flat[pde_indices]

        inputs = np.column_stack([pde_coords, pde_region.reshape(-1, 1), pde_params])
        inputs = (inputs - self.input_mean) / self.input_std

        self.pde_inputs_tensor = torch.tensor(inputs, dtype=torch.float32, device=self.device)

        self.pde_mask_matrix = torch.tensor(pde_region == 0, dtype=torch.float32, device=self.device)
        self.pde_mask_warp = torch.tensor(pde_region == 1, dtype=torch.float32, device=self.device)
        self.pde_mask_weft = torch.tensor(pde_region == 2, dtype=torch.float32, device=self.device)

        self.num_pde = len(self.pde_inputs_tensor)

    # =========================================================
    #  5. Dataset 双流接口
    # =========================================================
    def __len__(self):
        # 往往 PDE 点更多，决定了一个 Epoch 的步数
        return max(self.num_data, self.num_pde)

    def __getitem__(self, idx):
        # 利用取模机制对齐长短不一的 Data 流和 PDE 流
        data_idx = idx % self.num_data
        pde_idx = idx % self.num_pde

        return {
            "data_inputs": self.data_inputs_tensor[data_idx],
            "data_outputs": self.data_outputs_tensor[data_idx],  # 这里是 4D 的: [T, u, v, w]
            "pde_inputs": self.pde_inputs_tensor[pde_idx],
            "pde_mask_matrix": self.pde_mask_matrix[pde_idx],
            "pde_mask_warp": self.pde_mask_warp[pde_idx],
            "pde_mask_weft": self.pde_mask_weft[pde_idx]
        }

    def get_normalization_stats(self):
        return self.norm_stats


# =========================================================
#  DataLoader 构建器
# =========================================================
def create_thermo_mech_dataloader(npz_file,
                                  batch_size=4096,
                                  data_ratio=0.01,
                                  pde_ratio=0.30):
    dataset = ThermoMechanicalDatasetPINN(
        npz_file,
        data_ratio=data_ratio,
        pde_ratio=pde_ratio
    )

    # 因为 Dataset 内部的数据已经是 Tensor 且位于 GPU，必须设 num_workers=0
    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )

    return data_loader, dataset
