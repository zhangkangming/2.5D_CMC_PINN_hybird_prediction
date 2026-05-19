import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import os


class MultiVariableThermalDataset(Dataset):
    """多变量热力耦合数据集类 - 处理npz格式数据，输出4维场数据（温度+位移）"""
    def __init__(self, npz_file, transform=None, target_transform=None, sampling_ratio=1.0, random_state=42):
        """
                    初始化多变量热传导数据集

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
        self.normalized_outputs = None  # 包含4个输出：温度 + 三个方向位移
        self.norm_stats = None

        # 检查文件是否存在
        if not os.path.exists(npz_file):
            raise FileNotFoundError(f"NPZ文件不存在: {npz_file}")

        # 加载npz数据
        print(f"加载NPZ数据文件: {npz_file}")
        data = np.load(npz_file)

        # 提取数据 (使用变长样本结构)
        self.coords = data["coords"]  # (Total_Points, 3)
        self.region = data["region"]  # (Total_Points,)
        self.parameters = data["parameters"]  # (Num_Samples, 4)
        self.fields = data["fields"]  # (Total_Points, 4)
        self.ptr = data["ptr"]  # (Num_Samples + 1,)

        print(f"原始数据形状:")
        print(f"  坐标数据: {self.coords.shape}")
        print(f"  区域数据: {self.region.shape}")
        print(f"  参数数据: {self.parameters.shape}")
        print(f"  场数据: {self.fields.shape}")
        print(f"  指针数据: {self.ptr.shape}")

        # 展平数据（虽然变长结构已是展平状态，reshape作为双重保险）
        self.coords_flat = self.coords.reshape(-1, 3)
        self.region_flat = self.region.reshape(-1)
        self.fields_flat = self.fields.reshape(-1, 4)

        # 利用 ptr 获取每个样本点数，并扩展编织参数
        points_per_sample = np.diff(self.ptr)
        self.params_flat = np.repeat(self.parameters, points_per_sample, axis=0)

        print(f"展平后数据形状:")
        print(f"  坐标数据: {self.coords_flat.shape}")
        print(f"  区域数据: {self.region_flat.shape}")
        print(f"  参数数据: {self.params_flat.shape}")
        print(f"  场数据: {self.fields_flat.shape}")

        # 区域分布统计
        print(f"区域分布 - 基体: {np.sum(self.region_flat == 0)}, "
              f"经纱: {np.sum(self.region_flat == 1)}, "
              f"纬纱: {np.sum(self.region_flat == 2)}")

        # 场数据统计
        print(f"场数据范围 (4D):")
        print(f"  温度: [{self.fields_flat[:, 0].min():.4f}, {self.fields_flat[:, 0].max():.4f}]")
        print(f"  X位移: [{self.fields_flat[:, 1].min():.4f}, {self.fields_flat[:, 1].max():.4f}]")
        print(f"  Y位移: [{self.fields_flat[:, 2].min():.4f}, {self.fields_flat[:, 2].max():.4f}]")
        print(f"  Z位移: [{self.fields_flat[:, 3].min():.4f}, {self.fields_flat[:, 3].max():.4f}]")

        # 均匀分层抽样
        if sampling_ratio < 1.0:
            self.sample_wise_stratified_sampling()
        else:
            # 不抽样，直接使用全部数据展平
            self.coords_flat = self.coords.reshape(-1, 3)
            self.region_flat = self.region.reshape(-1)
            self.fields_flat = self.fields.reshape(-1, 4)
            # params_flat 已经在上面展开好了，保持不变

            self.create_region_masks()
            self.compute_normalization_stats()
            self.normalize_data()

    def sample_wise_stratified_sampling(self):
        """按样本（Sample-wise）独立的均匀分层抽样"""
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

        self.coords_flat = self.coords.reshape(-1, 3)[all_selected_indices]
        self.region_flat = self.region.reshape(-1)[all_selected_indices]
        self.fields_flat = self.fields.reshape(-1, 4)[all_selected_indices]
        self.params_flat = self.params_flat[all_selected_indices]

        print(f"抽样后总数据点数量: {len(self.coords_flat)}")
        print(
            f"抽样后区域分布 - 基体: {np.sum(self.region_flat == 0)}, 经纱: {np.sum(self.region_flat == 1)}, 纬纱: {np.sum(self.region_flat == 2)}")

        self.create_region_masks()
        self.compute_normalization_stats()
        self.normalize_data()

    def create_region_masks(self):
        """创建区域掩码"""
        self.mask_matrix = (self.region_flat == 0).astype(np.float32)
        self.mask_warp = (self.region_flat == 1).astype(np.float32)
        self.mask_weft = (self.region_flat == 2).astype(np.float32)

    def compute_normalization_stats(self):
        """计算归一化统计量"""
        input_features = np.column_stack([
            self.coords_flat,
            self.region_flat.reshape(-1, 1),
            self.params_flat
        ])

        self.input_mean = np.mean(input_features, axis=0)
        self.input_std = np.std(input_features, axis=0)
        self.input_std[self.input_std == 0] = 1.0

        # 计算全场(温度+位移，4D)的均值和方差
        output_features = self.fields_flat
        self.output_mean = np.mean(output_features, axis=0)
        self.output_std = np.std(output_features, axis=0)
        self.output_std[self.output_std == 0] = 1.0

        print(f"输入特征维度: {input_features.shape[1]}")
        print(f"输出特征维度 (4D): {output_features.shape[1]}")

        self.norm_stats = {
            'input_mean': self.input_mean,
            'input_std': self.input_std,
            'output_mean': self.output_mean,
            'output_std': self.output_std
        }

    def normalize_data(self):
        """归一化数据并存储在 CPU 内存中"""
        input_features = np.column_stack([
            self.coords_flat,
            self.region_flat.reshape(-1, 1),
            self.params_flat
        ])

        self.normalized_inputs = (input_features - self.input_mean) / self.input_std
        self.normalized_outputs = (self.fields_flat - self.output_mean) / self.output_std

        # 作为 CPU Tensor 存储在系统内存中，以便 DataLoader 配合多进程提取
        self.inputs_tensor = torch.tensor(self.normalized_inputs, dtype=torch.float32)
        self.outputs_tensor = torch.tensor(self.normalized_outputs, dtype=torch.float32)
        self.mask_matrix_tensor = torch.tensor(self.mask_matrix, dtype=torch.float32)
        self.mask_warp_tensor = torch.tensor(self.mask_warp, dtype=torch.float32)
        self.mask_weft_tensor = torch.tensor(self.mask_weft, dtype=torch.float32)
        self.region_label_tensor = torch.tensor(self.region_flat, dtype=torch.long)

        print("✅ 数据已归一化并全量存储在 CPU 系统内存中！")

    def __len__(self):
        return len(self.inputs_tensor)

    def __getitem__(self, idx):
        """获取单个样本"""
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
        return self.norm_stats


def create_multi_variable_data_loader(npz_file, batch_size=1000, shuffle=True, sampling_ratio=0.03):
    """
    创建多变量数据加载器
    """
    dataset = MultiVariableThermalDataset(npz_file, sampling_ratio=sampling_ratio)

    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=12,
        pin_memory=True
    )

    return data_loader, dataset