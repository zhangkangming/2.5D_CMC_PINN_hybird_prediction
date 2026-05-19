import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import os


class ThermoMechanicalDatasetDNN(Dataset):
    """纯数据驱动 DNN 数据集 (仅保留 Data 流)"""

    def __init__(self, npz_file, data_ratio=0.01, random_state=42):

        self.npz_file = npz_file
        self.data_ratio = data_ratio
        self.random_state = random_state

        self.data_indices = None
        self.input_std = None
        self.input_mean = None
        self.output_std = None
        self.output_mean = None

        self.num_data = None
        self.data_inputs_tensor = None
        self.data_outputs_tensor = None

        self.norm_stats = {}
        np.random.seed(random_state)

        if not os.path.exists(npz_file):
            raise FileNotFoundError(f"NPZ文件不存在: {npz_file}")

        data = np.load(npz_file)
        self.coords_flat = data["coords"].reshape(-1, 3)
        self.region_flat = data["region"].reshape(-1)
        self.fields_flat = data["fields"].reshape(-1, 4)  # [T, u, v, w]

        self.ptr = data["ptr"]
        points_per_sample = np.diff(self.ptr)
        self.params_flat = np.repeat(data["parameters"], points_per_sample, axis=0)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 执行核心步骤
        self.sample_data_points()
        self.compute_normalization_stats()
        self.prepare_data_tensors()

    def sample_data_points(self):
        print(f"执行 Data 点均匀分层采样，比例: {self.data_ratio}")
        num_samples = len(self.ptr) - 1
        selected_indices = []

        for i in range(num_samples):
            start = self.ptr[i]
            end = self.ptr[i + 1]
            curr_region = self.region_flat[start:end]

            # 分别在基体(0), 经纱(1), 纬纱(2)中按比例抽取数据点
            for label in [0, 1, 2]:
                local_idx = np.where(curr_region == label)[0]
                if len(local_idx) == 0: continue
                n_samples = max(1, int(len(local_idx) * self.data_ratio))
                sampled = np.random.choice(local_idx, n_samples, replace=False)
                selected_indices.extend(sampled + start)

        self.data_indices = np.array(selected_indices)

    def compute_normalization_stats(self):
        inputs = np.column_stack([self.coords_flat, self.region_flat.reshape(-1, 1), self.params_flat])
        self.input_mean, self.input_std = inputs.mean(axis=0), inputs.std(axis=0)
        self.input_std[self.input_std == 0] = 1.0

        outputs = self.fields_flat
        self.output_mean, self.output_std = outputs.mean(axis=0), outputs.std(axis=0)
        self.output_std[self.output_std == 0] = 1.0

        self.norm_stats = {
            'input_mean': self.input_mean, 'input_std': self.input_std,
            'output_mean': self.output_mean, 'output_std': self.output_std
        }

    def prepare_data_tensors(self):
        data_inputs = np.column_stack([
            self.coords_flat[self.data_indices],
            self.region_flat[self.data_indices].reshape(-1, 1),
            self.params_flat[self.data_indices]
        ])
        data_outputs = self.fields_flat[self.data_indices]

        data_inputs = (data_inputs - self.input_mean) / self.input_std
        data_outputs = (data_outputs - self.output_mean) / self.output_std

        self.data_inputs_tensor = torch.tensor(data_inputs, dtype=torch.float32, device=self.device)
        self.data_outputs_tensor = torch.tensor(data_outputs, dtype=torch.float32, device=self.device)
        self.num_data = len(self.data_indices)

    def __len__(self):
        return self.num_data

    def __getitem__(self, idx):
        # 纯数据驱动，仅返回 inputs 和 outputs
        return {
            "inputs": self.data_inputs_tensor[idx],
            "outputs": self.data_outputs_tensor[idx]
        }

    def get_normalization_stats(self):
        return self.norm_stats


# =========================================================
#  DataLoader 构建器
# =========================================================
def create_thermo_mech_dataloader(npz_file,
                                  batch_size=4096,
                                  data_ratio=0.01,
                                  random_state=42):
    dataset = ThermoMechanicalDatasetDNN(
        npz_file,
        data_ratio=data_ratio,
        random_state=random_state
    )

    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )

    return data_loader, dataset
