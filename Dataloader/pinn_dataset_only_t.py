import numpy as np
import torch
from torch.utils.data import Dataset

# ==============================
# 用户参数
# ==============================

TXT_FILE = "D:/zkm/0303/dataset0326_test_waitui_04.txt"
OUTPUT_FILE = "F:/code/dataset0314/dataset0324_test/dataset_test_waitui_04_only_t.npz"

# ------------------------------
# dom mapping
# ------------------------------

DOM_WARP = np.array([
    2, 3, 4, 5,
    11, 12, 13, 14,
    20, 21, 22, 23, 24, 25, 26,
    32, 33, 34,
    40, 41, 42
])

DOM_WEFT = np.array([
    6, 7, 8, 9, 10,
    15, 16, 17, 18, 19,
    27, 28, 29, 30, 31,
    35, 36, 37, 38, 39
])


# ==============================
# 1 读取 TXT
# ==============================

def load_txt(file):
    print("Reading TXT file...")
    data = np.loadtxt(
        file,
        delimiter=",",
        dtype=np.float32
    )
    print("Raw data shape:", data.shape)
    return data


# ==============================
# 2 dom → region
# ==============================

def convert_dom_to_region(dom):
    material_id = np.zeros_like(dom, dtype=np.int32)
    material_id[np.isin(dom, DOM_WARP)] = 1
    material_id[np.isin(dom, DOM_WEFT)] = 2
    return material_id


# ==============================
# 3 数据切分与重组 (变长处理核心)
# ==============================

def build_dataset(data):
    coords = data[:, 0:3]
    params = data[:, 3:7]
    dom = np.round(data[:, 7]).astype(np.int32)
    fields = data[:, 8:12]

    region = convert_dom_to_region(dom)

    # 通过检测 params 的变化来寻找样本边界
    # 考虑到浮点精度问题，使用差值的绝对值 > 1e-5 来判定参数是否发生了变化
    param_diff = np.abs(np.diff(params, axis=0))
    is_new_sample = np.any(param_diff > 1e-5, axis=1)

    # 找到发生变化的行索引，加 1 是因为 diff 的结果比原数组少一行
    split_indices = np.where(is_new_sample)[0] + 1

    # 构建 ptr (指针) 数组，记录每个样本的 start 和 end
    # 例如：[0, 62000, 125000, ..., total_points]
    ptr = np.concatenate(([0], split_indices, [len(data)]))
    num_samples = len(ptr) - 1

    print(f"Detected samples: {num_samples}")
    if num_samples != 100:
        print(f"⚠️ Warning: Expected 100 samples, but found {num_samples} based on parameters!")

    # 提取每个样本对应的唯一编织参数
    parameters = params[ptr[:-1]]

    print("Total coords shape:", coords.shape)
    print("Total region shape:", region.shape)
    print("Unique parameters shape:", parameters.shape)
    print("Pointers (ptr) shape:", ptr.shape)

    return coords, region, parameters, fields, ptr


# ==============================
# 4 材料比例统计
# ==============================

def material_statistics(region):
    total = region.size
    matrix_count = np.sum(region == 0)
    warp_count = np.sum(region == 1)
    weft_count = np.sum(region == 2)

    print("\nMaterial statistics (Overall):")
    print("---------------------")
    print(f"Matrix : {matrix_count / total:.4f}")
    print(f"Warp   : {warp_count / total:.4f}")
    print(f"Weft   : {weft_count / total:.4f}")


# ==============================
# 5 保存 NPZ
# ==============================

def save_dataset(coords, region, parameters, fields, ptr):
    print("\nSaving dataset...")
    # 把 ptr 也一起存入 npz 文件中
    np.savez_compressed(
        OUTPUT_FILE,
        coords=coords,
        region=region,
        parameters=parameters,
        fields=fields,
        ptr=ptr
    )
    print("Dataset saved:", OUTPUT_FILE)


# ==============================
# 6 PyTorch Dataset
# ==============================

class PINNDataset(Dataset):
    def __init__(self, npz_file):
        data = np.load(npz_file)

        self.coords = data["coords"]
        self.region = data["region"]
        self.params = data["parameters"]
        self.fields = data["fields"]
        self.ptr = data["ptr"]

        self.num_samples = len(self.ptr) - 1

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # 利用 ptr 提取当前样本的起始点和结束点
        start_idx = self.ptr[idx]
        end_idx = self.ptr[idx + 1]

        # 动态切片，获取当前样本的变长数据
        coords = self.coords[start_idx:end_idx]
        region = self.region[start_idx:end_idx]
        fields = self.fields[start_idx:end_idx]
        params = self.params[idx]

        N = coords.shape[0]

        # 将当前样本的参数扩展，匹配数据点数量 N
        param_expand = np.repeat(params.reshape(1, -1), N, axis=0)

        # 拼接作为模型输入
        inputs = np.concatenate([
            coords,
            region.reshape(-1, 1),
            param_expand
        ], axis=1)

        return (
            torch.tensor(inputs, dtype=torch.float32),
            torch.tensor(fields, dtype=torch.float32)
        )


# ==============================
# 主程序
# ==============================

def main():
    data = load_txt(TXT_FILE)

    coords, region, parameters, fields, ptr = build_dataset(data)

    material_statistics(region)

    save_dataset(coords, region, parameters, fields, ptr)

    print("\nDataset pipeline finished")


if __name__ == "__main__":
    main()