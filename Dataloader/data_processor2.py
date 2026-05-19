import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import os
import glob
from scipy.stats import qmc
from sklearn.neighbors import NearestNeighbors


class ThermalMechanicalDataset(Dataset):
    def __init__(self, data_dir, transform=None, target_transform=None, sampling_ratio=0.01, random_state=42):
        """
        初始化热力耦合数据集

        Args:
            data_dir: 数据目录路径
            transform: 输入数据转换
            target_transform: 目标数据转换
            sampling_ratio: 抽样比例
            random_state: 随机种子
        """
        self.data_dir = data_dir
        self.transform = transform
        self.target_transform = target_transform
        self.sampling_ratio = sampling_ratio
        self.random_state = random_state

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
        self.normalized_outputs = None  # 现在包含温度和位移
        self.norm_stats = None

        # 读取所有Excel文件
        self.data_files = glob.glob(os.path.join(data_dir, "t_material*.xlsx"))
        # 排除临时文件
        self.data_files = [f for f in self.data_files if not f.endswith('~$t_material1.xlsx')]
        self.data_files.sort()  # 确保文件顺序一致

        if len(self.data_files) == 0:
            raise ValueError(f"在目录 {data_dir} 中未找到任何t_material*.xlsx文件")

        print(f"找到 {len(self.data_files)} 个数据文件")

        # 读取所有数据
        self.all_data = []
        for file_path in self.data_files:
            df = pd.read_excel(file_path, header=None)
            self.all_data.append(df.values)

        # 合并所有数据
        self.combined_data = np.vstack(self.all_data)

        # 检查数据列数是否足够
        if self.combined_data.shape[1] < 9:
            raise ValueError(f"数据文件列数不足，需要至少9列，当前只有{self.combined_data.shape[1]}列")

        # 提取各列数据
        # 第1、2、3列：坐标点 (x, y, z)
        self.coordinates = np.array(self.combined_data[:, :3], dtype=np.float32)

        # 第4列：区域编号 (0:基体, 1:经纱, 2:纬纱)
        self.region_labels = np.array(self.combined_data[:, 3], dtype=np.int32)

        # 第5列：温度值
        self.temperatures = np.array(self.combined_data[:, 4], dtype=np.float32)

        # 第6列：纬纱长度
        self.weft_lengths = np.array(self.combined_data[:, 5], dtype=np.float32)

        # 第7、8、9列：三个方向的位移 (u, v, w)
        self.displacements = np.array(self.combined_data[:, 6:9], dtype=np.float32)

        print(f"数据集大小: {len(self.coordinates)} 个样本")
        print(f"区域分布 - 基体: {np.sum(self.region_labels == 0)}, "
              f"经纱: {np.sum(self.region_labels == 1)}, "
              f"纬纱: {np.sum(self.region_labels == 2)}")
        print(f"位移数据范围 - u: [{self.displacements[:, 0].min():.6f}, {self.displacements[:, 0].max():.6f}], "
              f"v: [{self.displacements[:, 1].min():.6f}, {self.displacements[:, 1].max():.6f}], "
              f"w: [{self.displacements[:, 2].min():.6f}, {self.displacements[:, 2].max():.6f}]")

        # 拉丁超立方分层抽样
        if sampling_ratio < 1.0:
            self.latin_hypercube_sampling()
        else:
            # 使用全部数据
            self.create_region_masks()
            self.compute_normalization_stats()
            self.normalize_data()

    def latin_hypercube_sampling(self):
        """拉丁超立方分层抽样"""
        print(f"执行拉丁超立方分层抽样，抽样比例: {self.sampling_ratio}")

        # 获取各区域的数据索引
        matrix_indices = np.where(self.region_labels == 0)[0]
        warp_indices = np.where(self.region_labels == 1)[0]
        weft_indices = np.where(self.region_labels == 2)[0]

        print(f"各区域原始数据点数量:")
        print(f"  基体区域: {len(matrix_indices)}")
        print(f"  经纱区域: {len(warp_indices)}")
        print(f"  纬纱区域: {len(weft_indices)}")

        # 计算各区域抽样数量（保持比例）
        matrix_samples = max(1, int(len(matrix_indices) * self.sampling_ratio))
        warp_samples = max(1, int(len(warp_indices) * self.sampling_ratio))
        weft_samples = max(1, int(len(weft_indices) * self.sampling_ratio))

        print(f"各区域抽样数量:")
        print(f"  基体区域: {matrix_samples}")
        print(f"  经纱区域: {warp_samples}")
        print(f"  纬纱区域: {weft_samples}")

        selected_indices = []

        # 基体区域抽样
        if len(matrix_indices) > 0 and matrix_samples > 0:
            matrix_coords = self.coordinates[matrix_indices]
            matrix_temps = self.temperatures[matrix_indices]
            matrix_wefts = self.weft_lengths[matrix_indices]
            matrix_disps = self.displacements[matrix_indices]

            # 创建7维特征空间（坐标+纬纱长度+位移）
            matrix_features = np.column_stack([matrix_coords, matrix_wefts, matrix_disps])

            # 拉丁超立方抽样
            sampler = qmc.LatinHypercube(d=7, seed=self.random_state)
            sample = sampler.random(n=matrix_samples)

            # 将样本映射到实际特征空间
            l_bounds = matrix_features.min(axis=0)
            u_bounds = matrix_features.max(axis=0)
            sample_scaled = qmc.scale(sample, l_bounds, u_bounds)

            # 找到最近的邻居
            nbrs = NearestNeighbors(n_neighbors=1).fit(matrix_features)
            _, matrix_selected = nbrs.kneighbors(sample_scaled)
            selected_indices.extend(matrix_indices[matrix_selected.flatten()])

        # 经纱区域抽样
        if len(warp_indices) > 0 and warp_samples > 0:
            warp_coords = self.coordinates[warp_indices]
            warp_temps = self.temperatures[warp_indices]
            warp_wefts = self.weft_lengths[warp_indices]
            warp_disps = self.displacements[warp_indices]

            # 创建7维特征空间
            warp_features = np.column_stack([warp_coords, warp_wefts, warp_disps])

            # 拉丁超立方抽样
            sampler = qmc.LatinHypercube(d=7, seed=self.random_state + 1)
            sample = sampler.random(n=warp_samples)

            # 将样本映射到实际特征空间
            l_bounds = warp_features.min(axis=0)
            u_bounds = warp_features.max(axis=0)
            sample_scaled = qmc.scale(sample, l_bounds, u_bounds)

            # 找到最近的邻居
            nbrs = NearestNeighbors(n_neighbors=1).fit(warp_features)
            _, warp_selected = nbrs.kneighbors(sample_scaled)
            selected_indices.extend(warp_indices[warp_selected.flatten()])

        # 纬纱区域抽样
        if len(weft_indices) > 0 and weft_samples > 0:
            weft_coords = self.coordinates[weft_indices]
            weft_temps = self.temperatures[weft_indices]
            weft_wefts = self.weft_lengths[weft_indices]
            weft_disps = self.displacements[weft_indices]

            # 创建7维特征空间
            weft_features = np.column_stack([weft_coords, weft_wefts, weft_disps])

            # 拉丁超立方抽样
            sampler = qmc.LatinHypercube(d=7, seed=self.random_state + 2)
            sample = sampler.random(n=weft_samples)

            # 将样本映射到实际特征空间
            l_bounds = weft_features.min(axis=0)
            u_bounds = weft_features.max(axis=0)
            sample_scaled = qmc.scale(sample, l_bounds, u_bounds)

            # 找到最近的邻居
            nbrs = NearestNeighbors(n_neighbors=1).fit(weft_features)
            _, weft_selected = nbrs.kneighbors(sample_scaled)
            selected_indices.extend(weft_indices[weft_selected.flatten()])

        # 更新数据
        selected_indices = np.array(selected_indices)
        self.coordinates = self.coordinates[selected_indices]
        self.region_labels = self.region_labels[selected_indices]
        self.temperatures = self.temperatures[selected_indices]
        self.weft_lengths = self.weft_lengths[selected_indices]
        self.displacements = self.displacements[selected_indices]

        print(f"抽样后数据点数量: {len(self.coordinates)}")
        print(f"抽样后区域分布 - 基体: {np.sum(self.region_labels == 0)}, "
              f"经纱: {np.sum(self.region_labels == 1)}, "
              f"纬纱: {np.sum(self.region_labels == 2)}")

        # 继续后续处理
        self.create_region_masks()
        self.compute_normalization_stats()
        self.normalize_data()

    def create_region_masks(self):
        """创建区域掩码"""
        # 基体区域掩码 (region_label = 0)
        mask_matrix_bool = (self.region_labels == 0)
        self.mask_matrix = mask_matrix_bool.astype(np.float32)

        # 经纱区域掩码 (region_label = 1)
        mask_warp_bool = (self.region_labels == 1)
        self.mask_warp = mask_warp_bool.astype(np.float32)

        # 纬纱区域掩码 (region_label = 2)
        mask_weft_bool = (self.region_labels == 2)
        self.mask_weft = mask_weft_bool.astype(np.float32)

        print(f"掩码统计 - 基体: {np.sum(self.mask_matrix)}, "
              f"经纱: {np.sum(self.mask_warp)}, "
              f"纬纱: {np.sum(self.mask_weft)}")

    def compute_normalization_stats(self):
        """计算归一化统计量"""
        # 输入特征：坐标点 + 纬纱长度
        input_features = np.column_stack([self.coordinates, self.weft_lengths])

        self.input_mean = np.mean(input_features, axis=0)
        self.input_std = np.std(input_features, axis=0)

        # 避免除零
        self.input_std[self.input_std == 0] = 1.0

        # 输出特征：温度 + 三个方向的位移
        output_features = np.column_stack([self.temperatures, self.displacements])
        self.output_mean = np.mean(output_features, axis=0)
        self.output_std = np.std(output_features, axis=0)

        # 避免除零
        self.output_std[self.output_std == 0] = 1.0

        print(f"输入均值: {self.input_mean}")
        print(f"输入标准差: {self.input_std}")
        print(f"输出均值 - T: {self.output_mean[0]:.4f}, u: {self.output_mean[1]:.6f}, "
              f"v: {self.output_mean[2]:.6f}, w: {self.output_mean[3]:.6f}")
        print(f"输出标准差 - T: {self.output_std[0]:.4f}, u: {self.output_std[1]:.6f}, "
              f"v: {self.output_std[2]:.6f}, w: {self.output_std[3]:.6f}")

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
        input_features = np.column_stack([self.coordinates, self.weft_lengths])
        self.normalized_inputs = (input_features - self.input_mean) / self.input_std

        # 归一化输出特征（温度 + 位移）
        output_features = np.column_stack([self.temperatures, self.displacements])
        self.normalized_outputs = (output_features - self.output_mean) / self.output_std

        print("热力耦合数据归一化完成")

    def __len__(self):
        """返回数据集大小"""
        return len(self.normalized_inputs)

    def __getitem__(self, idx):
        """获取单个样本"""
        # 输入：归一化后的坐标和纬纱长度
        inputs = torch.tensor(self.normalized_inputs[idx], dtype=torch.float32)

        # 输出：归一化后的温度和位移 [T, u, v, w]
        outputs = torch.tensor(self.normalized_outputs[idx], dtype=torch.float32)

        # 区域掩码
        mask_matrix = torch.tensor(self.mask_matrix[idx], dtype=torch.float32)
        mask_warp = torch.tensor(self.mask_warp[idx], dtype=torch.float32)
        mask_weft = torch.tensor(self.mask_weft[idx], dtype=torch.float32)

        # 区域标签
        region_label = torch.tensor(self.region_labels[idx], dtype=torch.long)

        sample = {
            'inputs': inputs,
            'outputs': outputs,  # 现在包含4个输出：T, u, v, w
            'mask_matrix': mask_matrix,
            'mask_warp': mask_warp,
            'mask_weft': mask_weft,
            'region_label': region_label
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

    def get_displacement_stats(self):
        """获取位移统计信息"""
        return {
            'displacement_mean': np.mean(self.displacements, axis=0),
            'displacement_std': np.std(self.displacements, axis=0),
            'displacement_min': np.min(self.displacements, axis=0),
            'displacement_max': np.max(self.displacements, axis=0)
        }


def create_data_loader(data_dir, batch_size=30000, shuffle=True, num_workers=12):
    """
    创建数据加载器

    Args:
        data_dir: 数据目录路径
        batch_size: 批次大小
        shuffle: 是否打乱数据
        num_workers: 数据加载工作进程数

    Returns:
        data_loader: 数据加载器
        dataset: 数据集对象（用于获取归一化统计量）
    """
    dataset = ThermalMechanicalDataset(data_dir)

    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,  # 增加工作进程数CPU核心数
        pin_memory=True
        )

    return data_loader, dataset
