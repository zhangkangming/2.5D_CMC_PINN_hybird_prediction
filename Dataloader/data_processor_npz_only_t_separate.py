import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import os


class MultiVariableThermalDatasetPINN(Dataset):
    """
    PINN/DEM 通用数据集：
    - Data点（监督）
    - PDE点（物理约束，动态采样）
    """

    def __init__(self,
                 npz_file,
                 data_ratio=0.01,
                 pde_ratio=0.05,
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

        print(f"加载NPZ数据文件: {npz_file}")
        data = np.load(npz_file)

        # ===== 原始数据 =====
        self.coords = data["coords"]
        self.region = data["region"]
        self.parameters = data["parameters"]
        self.fields = data["fields"]
        self.ptr = data["ptr"]

        # ===== 展平 =====
        self.coords_flat = self.coords.reshape(-1, 3)
        self.region_flat = self.region.reshape(-1)
        self.fields_flat = self.fields.reshape(-1, 1)

        points_per_sample = np.diff(self.ptr)
        self.params_flat = np.repeat(self.parameters, points_per_sample, axis=0)

        print(f"总点数: {len(self.coords_flat)}")

        # ===== Step1：采样 Data 点（监督）=====
        self.sample_data_points()

        # ===== Step2：计算归一化（用全局数据）=====
        self.compute_normalization_stats()

        # ===== Step3：归一化 Data 点=====
        self.prepare_data_tensors()

        # ===== Step4：初始化 PDE 点（动态）=====
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.resample_pde()

    # =========================================================
    #  1. Data点采样（X轴定温边界强锚定）
    # =========================================================
    def sample_data_points(self):
        print(f"执行 X 轴定温边界强化采样，总 Data 比例: {self.data_ratio}")

        num_samples = len(self.ptr) - 1
        selected_indices = []

        for i in range(num_samples):
            start = self.ptr[i]
            end = self.ptr[i + 1]
            local_coords = self.coords_flat[start:end]

            # 1. 自动定位该样本 X 轴的上下边界 (定温面)
            x_coords = local_coords[:, 0]  # ★ 改为提取 X 轴坐标
            x_max, x_min = x_coords.max(), x_coords.min()

            # 设定 1% 的跨度作为识别边界节点的容差
            tol = (x_max - x_min) * 0.01

            # 划分边界点和内部点的索引
            mask_boundary = (x_coords <= x_min + tol) | (x_coords >= x_max - tol)
            boundary_idx = np.where(mask_boundary)[0]
            internal_idx = np.where(~mask_boundary)[0]

            # 2. 分配资源：70% 的 Data 约束给 X 轴上下表面，30% 给内部防崩溃
            target_total = max(1, int(len(local_coords) * self.data_ratio))
            n_boundary = int(target_total * 0.7)
            n_internal = target_total - n_boundary

            # 安全检查：防止要求的点数大于实际存在的点数
            n_boundary = min(n_boundary, len(boundary_idx))
            n_internal = min(n_internal, len(internal_idx))

            # 3. 独立抽样并转换为全局索引
            if n_boundary > 0:
                sampled_bound = np.random.choice(boundary_idx, n_boundary, replace=False)
                selected_indices.extend(sampled_bound + start)

            if n_internal > 0:
                sampled_inter = np.random.choice(internal_idx, n_internal, replace=False)
                selected_indices.extend(sampled_inter + start)

        self.data_indices = np.array(selected_indices)
        print(f"Data点采样完成: 共 {len(self.data_indices)} 个监督数据点 (已死死钉住 X 轴的定温表面)。")

    # =========================================================
    #  2. 归一化（用全局统计）
    # =========================================================
    def compute_normalization_stats(self):

        inputs = np.column_stack([
            self.coords_flat,
            self.region_flat.reshape(-1, 1),
            self.params_flat
        ])

        self.input_mean = inputs.mean(axis=0)
        self.input_std = inputs.std(axis=0)
        self.input_std[self.input_std == 0] = 1.0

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
    #  3. Data tensor
    # =========================================================
    def prepare_data_tensors(self):

        data_inputs = np.column_stack([
            self.coords_flat[self.data_indices],
            self.region_flat[self.data_indices].reshape(-1, 1),
            self.params_flat[self.data_indices]
        ])

        data_outputs = self.fields_flat[self.data_indices]

        data_inputs = (data_inputs - self.input_mean) / self.input_std
        data_outputs = (data_outputs - self.output_mean) / self.output_std

        self.data_inputs_tensor = torch.tensor(data_inputs, dtype=torch.float32)
        self.data_outputs_tensor = torch.tensor(data_outputs, dtype=torch.float32)

        self.num_data = len(self.data_indices)

    # =========================================================
    #  4. PDE点动态采样（核心）
    # =========================================================
    def resample_pde(self, pde_ratio=0.05):
        """按样本、按材料区域分层抽取 PDE 配点，确保涵盖所有几何和界面"""
        print(f"动态重采样 PDE 配点，抽取比例: {pde_ratio * 100}%")

        num_samples = len(self.ptr) - 1
        pde_indices = []

        # 遍历 100 个样本
        for i in range(num_samples):
            start_idx = self.ptr[i]
            end_idx = self.ptr[i + 1]
            curr_region = self.region_flat[start_idx:end_idx]

            # 在每个样本内部，保证基体、经纱、纬纱都有足够的 PDE 点
            for label in [0, 1, 2]:
                local_idx = np.where(curr_region == label)[0]
                if len(local_idx) == 0:
                    continue

                # 按照 pde_ratio 抽取
                num_pde = max(1, int(len(local_idx) * pde_ratio))
                curr_pde = np.random.choice(local_idx, size=num_pde, replace=False)
                pde_indices.extend(curr_pde + start_idx)

        pde_indices = np.array(pde_indices)
        np.random.shuffle(pde_indices)  # 打乱顺序，利于 batch 训练

        # 提取数据并归一化
        pde_coords = self.coords_flat[pde_indices]
        pde_region = self.region_flat[pde_indices]
        pde_params = self.params_flat[pde_indices]

        inputs = np.column_stack([pde_coords, pde_region.reshape(-1, 1), pde_params])
        inputs = (inputs - self.input_mean) / self.input_std

        self.pde_inputs_tensor = torch.tensor(inputs, dtype=torch.float32)

        # 生成掩码
        self.pde_mask_matrix = torch.tensor(pde_region == 0, dtype=torch.float32)
        self.pde_mask_warp = torch.tensor(pde_region == 1, dtype=torch.float32)
        self.pde_mask_weft = torch.tensor(pde_region == 2, dtype=torch.float32)

        self.num_pde = len(self.pde_inputs_tensor)
        print(f"本次 Epoch 共抽取了 {self.num_pde} 个 PDE 物理约束点")

    # =========================================================
    #  5. Dataset接口（双数据流输出）
    # =========================================================
    def __len__(self):
        return max(self.num_data, self.num_pde)

    def __getitem__(self, idx):
        # 使用取模实现循环复用
        data_idx = idx % self.num_data
        pde_idx = idx % self.num_pde

        return {
            # 监督数据流
            "data_inputs": self.data_inputs_tensor[data_idx],
            "data_outputs": self.data_outputs_tensor[data_idx],

            # 物理约束流 (包含 inputs 和 masks)
            "pde_inputs": self.pde_inputs_tensor[pde_idx],
            "pde_mask_matrix": self.pde_mask_matrix[pde_idx],
            "pde_mask_warp": self.pde_mask_warp[pde_idx],
            "pde_mask_weft": self.pde_mask_weft[pde_idx]
        }

    def get_normalization_stats(self):
        """获取归一化统计量"""
        return self.norm_stats


# =========================================================
#  DataLoader
# =========================================================
def create_pinn_dataloader(npz_file,
                           batch_size=4096,
                           data_ratio=0.01,
                           pde_ratio=0.05,
                           ):

    dataset = MultiVariableThermalDatasetPINN(
        npz_file,
        data_ratio=data_ratio,
        pde_ratio=pde_ratio,
    )

    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    return data_loader, dataset
