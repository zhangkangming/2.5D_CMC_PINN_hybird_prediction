import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import os


class MultiVariableThermalDatasetOnlyT(Dataset):
    """多变量热传导数据集类 - 处理npz格式数据，只输出温度场"""

    def __init__(self, npz_file, transform=None, target_transform=None, sampling_ratio=1.0, random_state=42):
        """
        初始化多变量热传导数据集（单输出温度场）

        Args:
            npz_file: npz数据文件路径
            transform: 输入数据转换
            target_transform: 目标数据转换
            sampling_ratio: 抽样比例
            random_state: 随机种子
        """
        self.npz_file = npz_file
        self.transform = transform
        self.target_transform = target_transform
        self.sampling_ratio = sampling_ratio
        self.random_state = random_state

        # 设置随机种子
        np.random.seed(random_state)

        # 归一化统计量
        self.output_std = None
        self.output_mean = None
        self.input_std = None
        self.input_mean = None

        # 初始化实例变量
        self.mask_matrix = None
        self.mask_warp = None
        self.mask_weft = None
        self.normalized_inputs = None
        self.normalized_outputs = None  # 只包含1个输出：温度
        self.norm_stats = None

        # 检查文件是否存在
        if not os.path.exists(npz_file):
            raise FileNotFoundError(f"NPZ文件不存在: {npz_file}")

        # 加载npz数据
        print(f"加载NPZ数据文件: {npz_file}")
        data = np.load(npz_file)

        # 提取数据 (注意现在的形状是变长平铺格式)
        self.coords = data["coords"]  # (Total_Points, 3)
        self.region = data["region"]  # (Total_Points,)
        self.parameters = data["parameters"]  # (Num_Samples, 4)
        self.fields = data["fields"]  # (Total_Points, 1)
        self.ptr = data["ptr"]  # (Num_Samples + 1,)

        print(f"原始数据形状:")
        print(f"  坐标数据: {self.coords.shape}")
        print(f"  区域数据: {self.region.shape}")
        print(f"  参数数据: {self.parameters.shape}")
        print(f"  场数据: {self.fields.shape}")
        print(f"  指针数据: {self.ptr.shape}")

        # 将数据展平 (现在本来就是展平的，为了防止异常加个reshape)
        self.coords_flat = self.coords.reshape(-1, 3)
        self.region_flat = self.region.reshape(-1)
        self.fields_flat = self.fields.reshape(-1, 1)

        # np.diff(ptr) 会得到每个样本的点数
        points_per_sample = np.diff(self.ptr)
        # 这样按数组去 repeat，就能精准对齐变长的 coords
        self.params_flat = np.repeat(self.parameters, points_per_sample, axis=0)

        print(f"展平后数据形状:")
        print(f"  坐标数据: {self.coords_flat.shape}")
        print(f"  区域数据: {self.region_flat.shape}")
        print(f"  参数数据: {self.params_flat.shape}")  # 这里应该和 coords_flat 一样长了
        print(f"  场数据: {self.fields_flat.shape}")

        # 区域分布统计
        print(f"区域分布 - 基体: {np.sum(self.region_flat == 0)}, "
              f"经纱: {np.sum(self.region_flat == 1)}, "
              f"纬纱: {np.sum(self.region_flat == 2)}")

        # 场数据统计（第一个PINN网络只关注温度场）
        print(f"温度场数据范围:")
        print(f"  温度: [{self.fields_flat[:, 0].min():.4f}, {self.fields_flat[:, 0].max():.4f}]")

        # 均匀分层抽样
        if sampling_ratio < 1.0:
            self.sample_wise_stratified_sampling()
        else:
            # 使用全部数据
            self.coords_flat = self.coords.reshape(-1, 3)
            self.region_flat = self.region.reshape(-1)
            self.fields_flat = self.fields.reshape(-1, 1)
            self.params_flat = self.params_flat

            self.create_region_masks()
            self.compute_normalization_stats()
            self.normalize_data()

    def sample_wise_stratified_sampling(self):
        """修复：按样本（Sample-wise）独立的均匀分层抽样"""
        print(f"执行按样本独立的均匀分层抽样，抽样比例: {self.sampling_ratio}")

        num_samples = len(self.ptr) - 1
        all_selected_indices = []

        # 遍历每一个样本的独立空间
        for i in range(num_samples):
            start_idx = self.ptr[i]
            end_idx = self.ptr[i + 1]

            # 提取当前样本的区域标签
            curr_region = self.region[start_idx:end_idx].reshape(-1)

            # 获取当前样本内各区域的局部相对索引
            local_matrix_indices = np.where(curr_region == 0)[0]
            local_warp_indices = np.where(curr_region == 1)[0]
            local_weft_indices = np.where(curr_region == 2)[0]

            # 计算抽样数量
            m_samples = max(1, int(len(local_matrix_indices) * self.sampling_ratio)) if len(
                local_matrix_indices) > 0 else 0
            wa_samples = max(1, int(len(local_warp_indices) * self.sampling_ratio)) if len(
                local_warp_indices) > 0 else 0
            we_samples = max(1, int(len(local_weft_indices) * self.sampling_ratio)) if len(
                local_weft_indices) > 0 else 0

            curr_selected = []

            if m_samples > 0:
                curr_selected.extend(np.random.choice(local_matrix_indices, size=m_samples, replace=False))
            if wa_samples > 0:
                curr_selected.extend(np.random.choice(local_warp_indices, size=wa_samples, replace=False))
            if we_samples > 0:
                curr_selected.extend(np.random.choice(local_weft_indices, size=we_samples, replace=False))

            # 将局部索引转换为全局索引，并加入总列表
            global_selected = np.array(curr_selected) + start_idx
            all_selected_indices.extend(global_selected)

        all_selected_indices = np.array(all_selected_indices)

        # 使用收集到的全局索引一次性完成所有数组的切片
        self.coords_flat = self.coords.reshape(-1, 3)[all_selected_indices]
        self.region_flat = self.region.reshape(-1)[all_selected_indices]
        self.fields_flat = self.fields.reshape(-1, 1)[all_selected_indices]
        self.params_flat = self.params_flat[all_selected_indices]

        print(f"抽样后总数据点数量: {len(self.coords_flat)}")
        print(
            f"抽样后区域分布 - 基体: {np.sum(self.region_flat == 0)}, "
            f"经纱: {np.sum(self.region_flat == 1)}, 纬纱: {np.sum(self.region_flat == 2)}")

        self.create_region_masks()
        self.compute_normalization_stats()
        self.normalize_data()

    def create_region_masks(self):
        """创建区域掩码"""
        # 基体区域掩码 (region_label = 0)
        mask_matrix_bool = (self.region_flat == 0)
        self.mask_matrix = mask_matrix_bool.astype(np.float32)

        # 经纱区域掩码 (region_label = 1)
        mask_warp_bool = (self.region_flat == 1)
        self.mask_warp = mask_warp_bool.astype(np.float32)

        # 纬纱区域掩码 (region_label = 2)
        mask_weft_bool = (self.region_flat == 2)
        self.mask_weft = mask_weft_bool.astype(np.float32)

        print(f"掩码统计 - 基体: {np.sum(self.mask_matrix)}, "
              f"经纱: {np.sum(self.mask_warp)}, "
              f"纬纱: {np.sum(self.mask_weft)}")

    def compute_normalization_stats(self):
        """计算归一化统计量"""
        # 输入特征：坐标点 + 区域标签 + 编织参数 (3 + 1 + 4 = 8个特征)
        input_features = np.column_stack([
            self.coords_flat,
            self.region_flat.reshape(-1, 1),
            self.params_flat
        ])

        self.input_mean = np.mean(input_features, axis=0)
        self.input_std = np.std(input_features, axis=0)

        # 避免除零
        self.input_std[self.input_std == 0] = 1.0

        # 输出特征：只保留温度场 (1个输出)
        output_features = self.fields_flat[:, 0:1]  # 只取温度场
        self.output_mean = np.mean(output_features, axis=0)
        self.output_std = np.std(output_features, axis=0)

        # 避免除零
        self.output_std[self.output_std == 0] = 1.0

        print(f"输入特征维度: {input_features.shape[1]}")
        print(f"输入均值: {self.input_mean}")
        print(f"输入标准差: {self.input_std}")
        print(f"输出均值（温度）: {self.output_mean}")
        print(f"输出标准差（温度）: {self.output_std}")

        # 保存归一化统计量
        self.norm_stats = {
            'input_mean': self.input_mean,
            'input_std': self.input_std,
            'output_mean': self.output_mean,
            'output_std': self.output_std
        }

    def normalize_data(self):
        """归一化数据"""
        # 归一化输入特征
        input_features = np.column_stack([
            self.coords_flat,
            self.region_flat.reshape(-1, 1),
            self.params_flat
        ])
        self.normalized_inputs = (input_features - self.input_mean) / self.input_std

        # 归一化输出特征（只保留温度场）
        self.normalized_outputs = (self.fields_flat[:, 0:1] - self.output_mean) / self.output_std

        # 直接把全量数据放入 GPU
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.inputs_tensor = torch.tensor(self.normalized_inputs, dtype=torch.float32, device=self.device)
        self.outputs_tensor = torch.tensor(self.normalized_outputs, dtype=torch.float32, device=self.device)
        self.mask_matrix_tensor = torch.tensor(self.mask_matrix, dtype=torch.bool, device=self.device)
        self.mask_warp_tensor = torch.tensor(self.mask_warp, dtype=torch.bool, device=self.device)
        self.mask_weft_tensor = torch.tensor(self.mask_weft, dtype=torch.bool, device=self.device)
        self.region_label_tensor = torch.tensor(self.region_flat, dtype=torch.long, device=self.device)
        print("数据已全部加载至 GPU 显存！")

        print("多变量热传导数据归一化完成（单输出温度场）")

    def __len__(self):
        """返回数据集大小"""
        return len(self.normalized_inputs)

    def __getitem__(self, idx):
        """获取单个样本"""
        # 直接从 GPU 上的 Tensor 切片返回
        sample = {
            'inputs': self.inputs_tensor[idx],
            'outputs': self.outputs_tensor[idx],
            'mask_matrix': self.mask_matrix_tensor[idx],
            'mask_warp': self.mask_warp_tensor[idx],
            'mask_weft': self.mask_weft_tensor[idx],
            'region_label': self.region_label_tensor[idx]
        }
        return sample

    def get_normalization_stats(self):
        """获取归一化统计量"""
        return self.norm_stats

    def get_region_masks(self):
        """获取所有区域掩码"""
        return {
            'mask_matrix': torch.tensor(self.mask_matrix, dtype=torch.float32),
            'mask_warp': torch.tensor(self.mask_warp, dtype=torch.float32),
            'mask_weft': torch.tensor(self.mask_weft, dtype=torch.float32)
        }

    def get_feature_dimensions(self):
        """获取输入输出特征维度"""
        return {
            'input_dim': self.normalized_inputs.shape[1],
            'output_dim': self.normalized_outputs.shape[1]
        }


def create_multi_variable_data_loader_only_t(npz_file, batch_size=5000, shuffle=True, num_workers=0, sampling_ratio=0.3):
    """
    创建多变量数据加载器（单输出温度场）

    Args:
        npz_file: npz数据文件路径
        batch_size: 批次大小
        shuffle: 是否打乱数据
        num_workers: 数据加载工作进程数
        sampling_ratio: 抽样比例

    Returns:
        data_loader: 数据加载器
        dataset: 数据集对象（用于获取归一化统计量）
    """
    dataset = MultiVariableThermalDatasetOnlyT(npz_file, sampling_ratio=sampling_ratio)

    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False
    )

    return data_loader, dataset
