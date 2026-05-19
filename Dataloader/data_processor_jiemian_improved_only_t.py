import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import os
from scipy.spatial import cKDTree


class MultiVariableThermalDatasetPINN(Dataset):
    """
    PINN/DEM 通用数据集：
    - Data点（监督）
    - PDE点（物理约束，动态采样）

    主方案改进版：
    - Data点：保留原始 X 轴定温边界强化采样
    - PDE点：界面增强 + 区域分层
    - 界面识别：最近异标签距离 + 局部尺度阈值
    """

    def __init__(self,
                 npz_file,
                 data_ratio=0.01,
                 pde_ratio=0.05,
                 random_state=42,
                 same_region_k_for_scale=1.0,
                 interface_band_scale=0.0000000001,
                 interface_sample_ratio=0.40,
                 region_sample_ratios=None):

        self.npz_file = npz_file
        self.data_ratio = data_ratio
        self.pde_ratio = pde_ratio
        self.random_state = random_state

        self.same_region_k_for_scale = same_region_k_for_scale
        self.interface_band_scale = interface_band_scale
        self.interface_sample_ratio = interface_sample_ratio

        # 其余比例给内部区域
        if region_sample_ratios is None:
            self.region_sample_ratios = {
                0: 0.20,   # matrix interior
                1: 0.20,   # warp interior
                2: 0.20    # weft interior
            }
        else:
            self.region_sample_ratios = region_sample_ratios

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
        self.interface_global_mask = None
        self.last_pde_interface_ratio = None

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

        # ===== Step4：预计算界面掩码 =====
        self.build_interface_masks()

        # ===== Step5：初始化 PDE 点（动态）=====
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.resample_pde(self.pde_ratio)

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

            x_coords = local_coords[:, 0]
            x_max, x_min = x_coords.max(), x_coords.min()

            tol = (x_max - x_min) * 0.01

            mask_boundary = (x_coords <= x_min + tol) | (x_coords >= x_max - tol)
            boundary_idx = np.where(mask_boundary)[0]
            internal_idx = np.where(~mask_boundary)[0]

            target_total = max(1, int(len(local_coords) * self.data_ratio))
            n_boundary = int(target_total * 0.7)
            n_internal = target_total - n_boundary

            n_boundary = min(n_boundary, len(boundary_idx))
            n_internal = min(n_internal, len(internal_idx))

            if n_boundary > 0:
                sampled_bound = np.random.choice(boundary_idx, n_boundary, replace=False)
                selected_indices.extend(sampled_bound + start)

            if n_internal > 0:
                sampled_inter = np.random.choice(internal_idx, n_internal, replace=False)
                selected_indices.extend(sampled_inter + start)

        self.data_indices = np.array(selected_indices)
        print(f"Data点采样完成: 共 {len(self.data_indices)} 个监督数据点")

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
    #  4. 计算同标签局部尺度 h_local
    # =========================================================
    def _estimate_local_scale_same_region(self, local_coords, local_region):
        """
        对每个点估计局部尺度 h_p：
        在同标签区域中寻找最近的若干个邻居，
        用这些距离的均值作为局部点间距尺度。
        """
        n_local = len(local_coords)
        local_scale = np.zeros(n_local, dtype=np.float64)

        for label in [0, 1, 2]:
            idx = np.where(local_region == label)[0]
            if len(idx) == 0:
                continue

            coords_label = local_coords[idx]

            # 区域点过少时的退化处理
            if len(coords_label) == 1:
                local_scale[idx] = 1.0
                continue

            k_use = min(self.same_region_k_for_scale + 1, len(coords_label))
            tree_label = cKDTree(coords_label)
            dists, _ = tree_label.query(coords_label, k=k_use)

            if dists.ndim == 1:
                dists = dists[:, None]

            if dists.shape[1] > 1:
                # 去掉自身距离 0
                neighbor_dists = dists[:, 1:]
                h = np.median(neighbor_dists, axis=1)
            else:
                h = np.ones(len(coords_label), dtype=np.float64)

            # 防止出现 0 或异常小值
            positive_mask = h > 1e-12
            if np.any(positive_mask):
                fill_value = np.median(h[positive_mask])
            else:
                fill_value = 1.0

            h[~positive_mask] = fill_value

            # 新增：防止局部尺度过大
            h_cap = np.percentile(h, 80)
            h = np.minimum(h, h_cap)

        return local_scale

    # =========================================================
    #  5. 计算最近异标签距离 d_cross
    # =========================================================
    def _compute_cross_region_distance(self, local_coords, local_region):
        """
        对每个点计算最近异标签点距离 d_cross。
        """
        n_local = len(local_coords)
        d_cross = np.full(n_local, np.inf, dtype=np.float64)

        for label in [0, 1, 2]:
            idx_self = np.where(local_region == label)[0]
            idx_other = np.where(local_region != label)[0]

            if len(idx_self) == 0:
                continue
            if len(idx_other) == 0:
                continue

            coords_self = local_coords[idx_self]
            coords_other = local_coords[idx_other]

            tree_other = cKDTree(coords_other)
            dists, _ = tree_other.query(coords_self, k=1)

            d_cross[idx_self] = dists

        return d_cross

    # =========================================================
    #  6. 预计算界面掩码（最近异标签距离 + 局部尺度阈值）
    # =========================================================
    def build_interface_masks(self):
        """
        基于“最近异标签距离 + 局部尺度阈值”的界面识别：

        对每个点 p：
            若 d_cross(p) <= alpha * h_local(p)
            则定义为界面点

        其中：
            d_cross(p): 最近异标签点距离
            h_local(p): 同标签局部平均点距
            alpha = self.interface_band_scale
        """
        print("开始构建界面掩码（最近异标签距离 + 局部尺度阈值）...")
        num_samples = len(self.ptr) - 1
        interface_global_mask = np.zeros(len(self.coords_flat), dtype=bool)

        sample_interface_ratios = []

        for i in range(num_samples):
            start_idx = self.ptr[i]
            end_idx = self.ptr[i + 1]

            local_coords = self.coords_flat[start_idx:end_idx]
            local_region = self.region_flat[start_idx:end_idx]
            n_local = len(local_coords)

            if n_local <= 1:
                continue

            # 1) 局部尺度
            h_local = self._estimate_local_scale_same_region(local_coords, local_region)

            # 2) 最近异标签距离
            d_cross = self._compute_cross_region_distance(local_coords, local_region)

            # 3) 判定界面点
            local_interface_mask = d_cross <= (self.interface_band_scale * h_local)

            interface_global_mask[start_idx:end_idx] = local_interface_mask
            sample_interface_ratios.append(local_interface_mask.mean())

        self.interface_global_mask = interface_global_mask

        global_ratio = self.interface_global_mask.mean()
        print(f"界面掩码构建完成，界面点总数: {self.interface_global_mask.sum()}")
        print(f"全局界面点占比: {global_ratio * 100:.2f}%")

        if len(sample_interface_ratios) > 0:
            print(f"样本界面占比: 均值={np.mean(sample_interface_ratios) * 100:.2f}% | "
                  f"最小={np.min(sample_interface_ratios) * 100:.2f}% | "
                  f"最大={np.max(sample_interface_ratios) * 100:.2f}%")

    # =========================================================
    #  7. 安全抽样工具函数
    # =========================================================
    @staticmethod
    def safe_choice(indices, n):
        if len(indices) == 0 or n <= 0:
            return np.array([], dtype=int)
        n = min(n, len(indices))
        return np.random.choice(indices, size=n, replace=False)

    # =========================================================
    #  8. PDE点动态采样（界面增强 + 区域分层）
    # =========================================================
    def resample_pde(self, pde_ratio=None):
        """
        每个样本内：
        1) 使用已识别的界面邻域点
        2) PDE总量固定
        3) 优先给界面点分配一定比例
        4) 剩余点在三个区域内部继续分层抽样
        """
        if pde_ratio is None:
            pde_ratio = self.pde_ratio

        print(f"动态重采样 PDE 配点（界面增强 + 区域分层），抽取比例: {pde_ratio * 100:.2f}%")
        num_samples = len(self.ptr) - 1
        pde_indices = []

        for i in range(num_samples):
            start_idx = self.ptr[i]
            end_idx = self.ptr[i + 1]

            local_region = self.region_flat[start_idx:end_idx]
            local_interface = self.interface_global_mask[start_idx:end_idx]
            n_local = end_idx - start_idx

            # 当前样本总 PDE 点数
            total_pde = max(1, int(n_local * pde_ratio))

            # A. 界面点池
            interface_idx = np.where(local_interface)[0]

            # B. 各区域内部点池（剔除界面）
            matrix_interior_idx = np.where((local_region == 0) & (~local_interface))[0]
            warp_interior_idx   = np.where((local_region == 1) & (~local_interface))[0]
            weft_interior_idx   = np.where((local_region == 2) & (~local_interface))[0]

            # C. 先按比例分配目标点数
            n_interface = int(total_pde * self.interface_sample_ratio)
            n_matrix    = int(total_pde * self.region_sample_ratios[0])
            n_warp      = int(total_pde * self.region_sample_ratios[1])
            n_weft      = int(total_pde * self.region_sample_ratios[2])

            assigned = n_interface + n_matrix + n_warp + n_weft
            remain = total_pde - assigned

            # 剩余点优先给界面
            n_interface += remain

            # D. 实际抽样
            sampled_interface = self.safe_choice(interface_idx, n_interface)
            sampled_matrix    = self.safe_choice(matrix_interior_idx, n_matrix)
            sampled_warp      = self.safe_choice(warp_interior_idx, n_warp)
            sampled_weft      = self.safe_choice(weft_interior_idx, n_weft)

            sampled_local = np.concatenate([
                sampled_interface,
                sampled_matrix,
                sampled_warp,
                sampled_weft
            ])

            # E. 若池太小导致不足，则从剩余点池中补齐
            if len(sampled_local) < total_pde:
                already = np.zeros(n_local, dtype=bool)
                already[sampled_local] = True

                remain_pool = np.where(~already)[0]
                deficit = total_pde - len(sampled_local)
                sampled_extra = self.safe_choice(remain_pool, deficit)

                sampled_local = np.concatenate([sampled_local, sampled_extra])

            pde_indices.extend(sampled_local + start_idx)

        pde_indices = np.array(pde_indices, dtype=int)
        np.random.shuffle(pde_indices)

        # ===== 提取数据并归一化 =====
        pde_coords = self.coords_flat[pde_indices]
        pde_region = self.region_flat[pde_indices]
        pde_params = self.params_flat[pde_indices]

        inputs = np.column_stack([
            pde_coords,
            pde_region.reshape(-1, 1),
            pde_params
        ])
        inputs = (inputs - self.input_mean) / self.input_std

        self.pde_inputs_tensor = torch.tensor(inputs, dtype=torch.float32)

        self.pde_mask_matrix = torch.tensor(pde_region == 0, dtype=torch.float32)
        self.pde_mask_warp   = torch.tensor(pde_region == 1, dtype=torch.float32)
        self.pde_mask_weft   = torch.tensor(pde_region == 2, dtype=torch.float32)

        self.num_pde = len(self.pde_inputs_tensor)
        print(f"本次 Epoch 共抽取了 {self.num_pde} 个 PDE 物理约束点")

        sampled_interface_global = self.interface_global_mask[pde_indices]
        self.last_pde_interface_ratio = float(sampled_interface_global.mean())

        print(f"其中界面点数量: {sampled_interface_global.sum()} / {self.num_pde} "
              f"= {sampled_interface_global.mean() * 100:.2f}%")

    # =========================================================
    #  9. Dataset接口（双数据流输出）
    # =========================================================
    def __len__(self):
        return max(self.num_data, self.num_pde)

    def __getitem__(self, idx):
        data_idx = idx % self.num_data
        pde_idx = idx % self.num_pde

        return {
            "data_inputs": self.data_inputs_tensor[data_idx],
            "data_outputs": self.data_outputs_tensor[data_idx],

            "pde_inputs": self.pde_inputs_tensor[pde_idx],
            "pde_mask_matrix": self.pde_mask_matrix[pde_idx],
            "pde_mask_warp": self.pde_mask_warp[pde_idx],
            "pde_mask_weft": self.pde_mask_weft[pde_idx]
        }

    def get_normalization_stats(self):
        return self.norm_stats


# =========================================================
#  DataLoader
# =========================================================
def create_pinn_dataloader(npz_file,
                           batch_size=4096,
                           data_ratio=0.01,
                           pde_ratio=0.05,
                           same_region_k_for_scale=1.0,
                           interface_band_scale=0.0000000001,
                           interface_sample_ratio=0.40,
                           region_sample_ratios=None):

    dataset = MultiVariableThermalDatasetPINN(
        npz_file=npz_file,
        data_ratio=data_ratio,
        pde_ratio=pde_ratio,
        same_region_k_for_scale=same_region_k_for_scale,
        interface_band_scale=interface_band_scale,
        interface_sample_ratio=interface_sample_ratio,
        region_sample_ratios=region_sample_ratios
    )

    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    return data_loader, dataset
