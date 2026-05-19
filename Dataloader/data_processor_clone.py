import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import os
import glob


class ThermalMechanicalDataset(Dataset):
    def __init__(self, data_dir, transform=None, target_transform=None,
                 sampling_ratio=0.01, random_state=42,
                 thermal_residual_ratio=0.1, mechanical_residual_ratio=0.01):
        """
        初始化热力耦合数据集

        Args:
            data_dir: 数据目录路径
            transform: 输入数据转换
            target_transform: 目标数据转换
            sampling_ratio: 数据点抽样比例
            random_state: 随机种子
            thermal_residual_ratio: 温度场残差点抽样比例
            mechanical_residual_ratio: 力学场残差点抽样比例
        """
        self.data_dir = data_dir
        self.transform = transform
        self.target_transform = target_transform
        self.sampling_ratio = sampling_ratio
        self.random_state = random_state
        self.thermal_residual_ratio = thermal_residual_ratio
        self.mechanical_residual_ratio = mechanical_residual_ratio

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

        # 残差点数据
        self.thermal_residual_coordinates = None
        self.thermal_residual_region_labels = None
        self.thermal_residual_weft_lengths = None
        self.thermal_residual_mask_matrix = None
        self.thermal_residual_mask_warp = None
        self.thermal_residual_mask_weft = None

        self.mechanical_residual_coordinates = None
        self.mechanical_residual_region_labels = None
        self.mechanical_residual_weft_lengths = None
        self.mechanical_residual_mask_matrix = None
        self.mechanical_residual_mask_warp = None
        self.mechanical_residual_mask_weft = None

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

        # 均匀抽样（替代拉丁超立方抽样）
        if sampling_ratio < 1.0:
            self.uniform_sampling()
        else:
            # 使用全部数据
            self.create_region_masks()
            self.compute_normalization_stats()
            self.normalize_data()

        # 生成两套残差点
        if thermal_residual_ratio > 0:
            self.generate_thermal_residual_points()
        if mechanical_residual_ratio > 0:
            self.generate_mechanical_residual_points()

    def uniform_sampling(self):
        """均匀抽样（替代拉丁超立方抽样，提升运行速度）"""
        print(f"执行均匀抽样，抽样比例: {self.sampling_ratio}")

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

        # 基体区域均匀抽样
        if len(matrix_indices) > 0 and matrix_samples > 0:
            # 使用numpy的随机选择，替代复杂的拉丁超立方抽样
            np.random.seed(self.random_state)
            matrix_selected = np.random.choice(matrix_indices, size=matrix_samples, replace=False)
            selected_indices.extend(matrix_selected)

        # 经纱区域均匀抽样
        if len(warp_indices) > 0 and warp_samples > 0:
            np.random.seed(self.random_state + 1)
            warp_selected = np.random.choice(warp_indices, size=warp_samples, replace=False)
            selected_indices.extend(warp_selected)

        # 纬纱区域均匀抽样
        if len(weft_indices) > 0 and weft_samples > 0:
            np.random.seed(self.random_state + 2)
            weft_selected = np.random.choice(weft_indices, size=weft_samples, replace=False)
            selected_indices.extend(weft_selected)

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

    def generate_thermal_residual_points(self):
        """生成温度场残差点（高密度采样，用于热传导方程）"""
        print(f"生成温度场残差点，比例: {self.thermal_residual_ratio}")

        # 保存原始数据用于残差点生成
        original_coordinates = self.combined_data[:, :3].astype(np.float32)
        original_region_labels = self.combined_data[:, 3].astype(np.int32)
        original_weft_lengths = self.combined_data[:, 5].astype(np.float32)

        # 计算残差点数量（基于原始数据总量）
        num_residual_points = int(len(original_coordinates) * self.thermal_residual_ratio)
        num_residual_points = max(1000, num_residual_points)  # 最少1000个残差点

        print(f"温度场残差点数量: {num_residual_points}")

        # 获取各区域的原始数据索引
        matrix_indices = np.where(original_region_labels == 0)[0]
        warp_indices = np.where(original_region_labels == 1)[0]
        weft_indices = np.where(original_region_labels == 2)[0]

        # 计算各区域残差点数量（保持比例）
        matrix_residual = max(1, int(len(matrix_indices) * self.thermal_residual_ratio))
        warp_residual = max(1, int(len(warp_indices) * self.thermal_residual_ratio))
        weft_residual = max(1, int(len(weft_indices) * self.thermal_residual_ratio))

        print(f"各区域温度场残差点数量:")
        print(f"  基体区域: {matrix_residual}")
        print(f"  经纱区域: {warp_residual}")
        print(f"  纬纱区域: {weft_residual}")

        residual_coordinates_list = []
        residual_region_labels_list = []
        residual_weft_lengths_list = []

        # 基体区域残差点生成
        if len(matrix_indices) > 0 and matrix_residual > 0:
            np.random.seed(self.random_state + 1000)
            matrix_selected = np.random.choice(matrix_indices, size=matrix_residual, replace=False)

            residual_coordinates_list.append(original_coordinates[matrix_selected])
            residual_region_labels_list.extend([0] * matrix_residual)
            residual_weft_lengths_list.append(original_weft_lengths[matrix_selected])

        # 经纱区域残差点生成
        if len(warp_indices) > 0 and warp_residual > 0:
            np.random.seed(self.random_state + 2000)
            warp_selected = np.random.choice(warp_indices, size=warp_residual, replace=False)

            residual_coordinates_list.append(original_coordinates[warp_selected])
            residual_region_labels_list.extend([1] * warp_residual)
            residual_weft_lengths_list.append(original_weft_lengths[warp_selected])

        # 纬纱区域残差点生成
        if len(weft_indices) > 0 and weft_residual > 0:
            np.random.seed(self.random_state + 3000)
            weft_selected = np.random.choice(weft_indices, size=weft_residual, replace=False)

            residual_coordinates_list.append(original_coordinates[weft_selected])
            residual_region_labels_list.extend([2] * weft_residual)
            residual_weft_lengths_list.append(original_weft_lengths[weft_selected])

        # 合并所有残差点
        if residual_coordinates_list:
            self.thermal_residual_coordinates = np.vstack(residual_coordinates_list)
            self.thermal_residual_region_labels = np.array(residual_region_labels_list, dtype=np.int32)
            self.thermal_residual_weft_lengths = np.concatenate(residual_weft_lengths_list)

            # 创建残差点掩码
            self.thermal_residual_mask_matrix = (self.thermal_residual_region_labels == 0).astype(np.float32)
            self.thermal_residual_mask_warp = (self.thermal_residual_region_labels == 1).astype(np.float32)
            self.thermal_residual_mask_weft = (self.thermal_residual_region_labels == 2).astype(np.float32)

            print(f"温度场残差点区域分布 - 基体: {np.sum(self.thermal_residual_region_labels == 0)}, "
                  f"经纱: {np.sum(self.thermal_residual_region_labels == 1)}, "
                  f"纬纱: {np.sum(self.thermal_residual_region_labels == 2)}")
        else:
            print("警告：未能生成任何温度场残差点")

    def generate_mechanical_residual_points(self):
        """生成力学场残差点（低密度采样，用于平衡方程）"""
        print(f"生成力学场残差点，比例: {self.mechanical_residual_ratio}")

        # 保存原始数据用于残差点生成
        original_coordinates = self.combined_data[:, :3].astype(np.float32)
        original_region_labels = self.combined_data[:, 3].astype(np.int32)
        original_weft_lengths = self.combined_data[:, 5].astype(np.float32)

        # 计算残差点数量（基于原始数据总量）
        num_residual_points = int(len(original_coordinates) * self.mechanical_residual_ratio)
        num_residual_points = max(500, num_residual_points)  # 最少500个残差点

        print(f"力学场残差点数量: {num_residual_points}")

        # 获取各区域的原始数据索引
        matrix_indices = np.where(original_region_labels == 0)[0]
        warp_indices = np.where(original_region_labels == 1)[0]
        weft_indices = np.where(original_region_labels == 2)[0]

        # 计算各区域残差点数量（保持比例）
        matrix_residual = max(1, int(len(matrix_indices) * self.mechanical_residual_ratio))
        warp_residual = max(1, int(len(warp_indices) * self.mechanical_residual_ratio))
        weft_residual = max(1, int(len(weft_indices) * self.mechanical_residual_ratio))

        print(f"各区域力学场残差点数量:")
        print(f"  基体区域: {matrix_residual}")
        print(f"  经纱区域: {warp_residual}")
        print(f"  纬纱区域: {weft_residual}")

        residual_coordinates_list = []
        residual_region_labels_list = []
        residual_weft_lengths_list = []

        # 基体区域残差点生成
        if len(matrix_indices) > 0 and matrix_residual > 0:
            np.random.seed(self.random_state + 4000)
            matrix_selected = np.random.choice(matrix_indices, size=matrix_residual, replace=False)

            residual_coordinates_list.append(original_coordinates[matrix_selected])
            residual_region_labels_list.extend([0] * matrix_residual)
            residual_weft_lengths_list.append(original_weft_lengths[matrix_selected])

        # 经纱区域残差点生成
        if len(warp_indices) > 0 and warp_residual > 0:
            np.random.seed(self.random_state + 5000)
            warp_selected = np.random.choice(warp_indices, size=warp_residual, replace=False)

            residual_coordinates_list.append(original_coordinates[warp_selected])
            residual_region_labels_list.extend([1] * warp_residual)
            residual_weft_lengths_list.append(original_weft_lengths[warp_selected])

        # 纬纱区域残差点生成
        if len(weft_indices) > 0 and weft_residual > 0:
            np.random.seed(self.random_state + 6000)
            weft_selected = np.random.choice(weft_indices, size=weft_residual, replace=False)

            residual_coordinates_list.append(original_coordinates[weft_selected])
            residual_region_labels_list.extend([2] * weft_residual)
            residual_weft_lengths_list.append(original_weft_lengths[weft_selected])

        # 合并所有残差点
        if residual_coordinates_list:
            self.mechanical_residual_coordinates = np.vstack(residual_coordinates_list)
            self.mechanical_residual_region_labels = np.array(residual_region_labels_list, dtype=np.int32)
            self.mechanical_residual_weft_lengths = np.concatenate(residual_weft_lengths_list)

            # 创建残差点掩码
            self.mechanical_residual_mask_matrix = (self.mechanical_residual_region_labels == 0).astype(np.float32)
            self.mechanical_residual_mask_warp = (self.mechanical_residual_region_labels == 1).astype(np.float32)
            self.mechanical_residual_mask_weft = (self.mechanical_residual_region_labels == 2).astype(np.float32)

            print(f"力学场残差点区域分布 - 基体: {np.sum(self.mechanical_residual_region_labels == 0)}, "
                  f"经纱: {np.sum(self.mechanical_residual_region_labels == 1)}, "
                  f"纬纱: {np.sum(self.mechanical_residual_region_labels == 2)}")
        else:
            print("警告：未能生成任何力学场残差点")

    def create_region_masks(self):
        """创建区域掩码"""
        # ... existing code ...
        mask_matrix_bool = (self.region_labels == 0)
        self.mask_matrix = mask_matrix_bool.astype(np.float32)

        mask_warp_bool = (self.region_labels == 1)
        self.mask_warp = mask_warp_bool.astype(np.float32)

        mask_weft_bool = (self.region_labels == 2)
        self.mask_weft = mask_weft_bool.astype(np.float32)

        print(f"掩码统计 - 基体: {np.sum(self.mask_matrix)}, "
              f"经纱: {np.sum(self.mask_warp)}, "
              f"纬纱: {np.sum(self.mask_weft)}")

    def compute_normalization_stats(self):
        """计算归一化统计量"""
        # ... existing code ...
        input_features = np.column_stack([self.coordinates, self.weft_lengths])

        self.input_mean = np.mean(input_features, axis=0)
        self.input_std = np.std(input_features, axis=0)
        self.input_std[self.input_std == 0] = 1.0

        output_features = np.column_stack([self.temperatures, self.displacements])
        self.output_mean = np.mean(output_features, axis=0)
        self.output_std = np.std(output_features, axis=0)
        self.output_std[self.output_std == 0] = 1.0

        print(f"输入均值: {self.input_mean}")
        print(f"输入标准差: {self.input_std}")
        print(f"输出均值 - T: {self.output_mean[0]:.4f}, u: {self.output_mean[1]:.6f}, "
              f"v: {self.output_mean[2]:.6f}, w: {self.output_mean[3]:.6f}")
        print(f"输出标准差 - T: {self.output_std[0]:.4f}, u: {self.output_std[1]:.6f}, "
              f"v: {self.output_std[2]:.6f}, w: {self.output_std[3]:.6f}")

        self.norm_stats = {
            'input_mean': self.input_mean,
            'input_std': self.input_std,
            'output_mean': self.output_mean,
            'output_std': self.output_std
        }

    def normalize_data(self):
        """归一化数据"""
        # ... existing code ...
        input_features = np.column_stack([self.coordinates, self.weft_lengths])
        self.normalized_inputs = (input_features - self.input_mean) / self.input_std

        output_features = np.column_stack([self.temperatures, self.displacements])
        self.normalized_outputs = (output_features - self.output_mean) / self.output_std

        print("热力耦合数据归一化完成")

    def __len__(self):
        """返回数据集大小"""
        return len(self.normalized_inputs)

    def __getitem__(self, idx):
        """获取单个样本"""
        # ... existing code ...
        inputs = torch.tensor(self.normalized_inputs[idx], dtype=torch.float32)
        outputs = torch.tensor(self.normalized_outputs[idx], dtype=torch.float32)
        mask_matrix = torch.tensor(self.mask_matrix[idx], dtype=torch.float32)
        mask_warp = torch.tensor(self.mask_warp[idx], dtype=torch.float32)
        mask_weft = torch.tensor(self.mask_weft[idx], dtype=torch.float32)
        region_label = torch.tensor(self.region_labels[idx], dtype=torch.long)

        sample = {
            'inputs': inputs,
            'outputs': outputs,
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

    def get_thermal_residual_points(self):
        """获取温度场残差点数据（用于热传导方程计算）"""
        if self.thermal_residual_coordinates is None:
            if self.thermal_residual_ratio > 0:
                self.generate_thermal_residual_points()
            else:
                return None

        # 归一化残差点输入
        residual_inputs = np.column_stack([self.thermal_residual_coordinates, self.thermal_residual_weft_lengths])
        normalized_residual_inputs = (residual_inputs - self.input_mean) / self.input_std

        return {
            'residual_inputs': torch.tensor(normalized_residual_inputs, dtype=torch.float32),
            'residual_region_labels': torch.tensor(self.thermal_residual_region_labels, dtype=torch.long),
            'residual_mask_matrix': torch.tensor(self.thermal_residual_mask_matrix, dtype=torch.float32),
            'residual_mask_warp': torch.tensor(self.thermal_residual_mask_warp, dtype=torch.float32),
            'residual_mask_weft': torch.tensor(self.thermal_residual_mask_weft, dtype=torch.float32)
        }

    def get_mechanical_residual_points(self):
        """获取力学场残差点数据（用于平衡方程计算）"""
        if self.mechanical_residual_coordinates is None:
            if self.mechanical_residual_ratio > 0:
                self.generate_mechanical_residual_points()
            else:
                return None

        # 归一化残差点输入
        residual_inputs = np.column_stack([self.mechanical_residual_coordinates, self.mechanical_residual_weft_lengths])
        normalized_residual_inputs = (residual_inputs - self.input_mean) / self.input_std

        return {
            'residual_inputs': torch.tensor(normalized_residual_inputs, dtype=torch.float32),
            'residual_region_labels': torch.tensor(self.mechanical_residual_region_labels, dtype=torch.long),
            'residual_mask_matrix': torch.tensor(self.mechanical_residual_mask_matrix, dtype=torch.float32),
            'residual_mask_warp': torch.tensor(self.mechanical_residual_mask_warp, dtype=torch.float32),
            'residual_mask_weft': torch.tensor(self.mechanical_residual_mask_weft, dtype=torch.float32)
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
        num_workers=num_workers,
        pin_memory=True
    )

    return data_loader, dataset