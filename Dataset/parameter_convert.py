import numpy as np
import pandas as pd

# 读取刚刚保存的 NPZ 文件
npz_file = "F:/code/dataset0314/dataset0321/pinn_dataset.npz"
data = np.load(npz_file)
parameters = data["parameters"]  # 形状应为 (100, 4)

# 假设这4个参数分别是 p1, p2, p3, p4
columns = ['P1', 'P2', 'P3', 'P4']
df = pd.DataFrame(parameters, columns=columns)

# 导出为 CSV 文件
csv_path = "F:/code/dataset0314/dataset0321/parameters.csv"
df.to_csv(csv_path, index=False)
