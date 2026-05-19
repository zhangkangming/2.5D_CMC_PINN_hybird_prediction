import numpy as np
import os
from torch.utils.data import DataLoader


# ==============================
# npz数据集检查工具
# ==============================

def check_npz_dataset(npz_path, sample_index=0):
    """
    检查npz数据集的结构、维度和数值范围 (支持变长样本)
    """
    print("=" * 70)
    print("🔍 NPZ数据集前处理可靠性检查")
    print("=" * 70)

    if not os.path.exists(npz_path):
        print(f"❌ 错误: 文件 {npz_path} 不存在")
        print("请检查文件路径或先运行生成数据集的脚本")
        return False

    try:
        data = np.load(npz_path)
        print(f"✅ 成功加载文件: {npz_path}")
        print(f"📊 文件大小: {os.path.getsize(npz_path) / (1024 * 1024):.2f} MB")

        # 1. 基本结构检查
        print("\n📋 1. 基本键值检查:")
        print("-" * 40)

        required_keys = ['coords', 'region', 'parameters', 'fields', 'ptr']
        missing_keys = [key for key in required_keys if key not in data]

        if missing_keys:
            print(f"❌ 缺少必要的键: {missing_keys}")
            return False
        print("✅ 所有必要的键 (包含 ptr) 都存在")

        # 2. 全局数据维度与范围检查
        print("\n📊 2. 全局数组详细信息 (维度与数值范围):")
        print("-" * 40)

        for key in required_keys:
            array_data = data[key]
            print(f"\n📁 {key}:")
            print(f"   形状 (Shape): {array_data.shape}")
            print(f"   数据类型 (Dtype): {array_data.dtype}")
            print(f"   值范围 (Min~Max): [{array_data.min():.6f}, {array_data.max():.6f}]")

            # 异常值预警
            nan_count = np.sum(np.isnan(array_data))
            inf_count = np.sum(np.isinf(array_data))
            if nan_count > 0:
                print(f"   ⚠️ 警告: 发现 NaN 值数量: {nan_count}")
            if inf_count > 0:
                print(f"   ⚠️ 警告: 发现 Inf 值数量: {inf_count}")

        # 3. 样本数量与形状一致性检查
        ptr = data['ptr']
        num_samples = len(ptr) - 1
        total_points = data['coords'].shape[0]

        print(f"\n🔢 3. 全局形状一致性核对:")
        print("-" * 40)
        print(f"   推断样本总数 (基于ptr): {num_samples}")
        print(f"   所有样本总数据点数: {total_points}")

        shapes_consistent = True
        if data['region'].shape[0] != total_points:
            print(f"❌ region点数 ({data['region'].shape[0]}) 与 coords ({total_points}) 不一致")
            shapes_consistent = False
        if data['fields'].shape[0] != total_points:
            print(f"❌ fields点数 ({data['fields'].shape[0]}) 与 coords ({total_points}) 不一致")
            shapes_consistent = False
        if data['parameters'].shape[0] != num_samples:
            print(f"❌ parameters样本数 ({data['parameters'].shape[0]}) 与 ptr推断样本数 ({num_samples}) 不一致")
            shapes_consistent = False

        if shapes_consistent:
            print("✅ 所有数组点级与样本级维度完全匹配")

        # 4. 抽样检查单个样本
        print(f"\n🔍 4. 抽样检查 (样本索引: {sample_index}):")
        print("-" * 40)

        if sample_index >= num_samples:
            print(f"⚠️ 样本索引 {sample_index} 超出范围 (最大 {num_samples - 1})，将强制使用样本 0")
            sample_index = 0

        # 提取当前样本的变长切片
        start_idx = ptr[sample_index]
        end_idx = ptr[sample_index + 1]
        current_points = end_idx - start_idx

        print(f"✨ 当前样本数据点数量: {current_points} (全局索引区间: {start_idx} -> {end_idx})")

        region_sample = data['region'][start_idx:end_idx]
        unique_regions, region_counts = np.unique(region_sample, return_counts=True)

        print(f"\n   [区域分布 (Region)]:")
        region_names = {0: "Matrix", 1: "Warp", 2: "Weft"}
        for region_id, count in zip(unique_regions, region_counts):
            percentage = count / current_points * 100
            name = region_names.get(region_id, f"未知区域{region_id}")
            print(f"     {name} (ID={region_id}): {count} 点 ({percentage:.1f}%)")

        params_sample = data['parameters'][sample_index]
        print(f"\n   [编织参数 (Parameters)]:\n     {params_sample}")

        coords_sample = data['coords'][start_idx:end_idx]
        print(f"\n   [坐标范围 (Coords)]:")
        print(f"     X: [{coords_sample[:, 0].min():.6f}, {coords_sample[:, 0].max():.6f}]")
        print(f"     Y: [{coords_sample[:, 1].min():.6f}, {coords_sample[:, 1].max():.6f}]")
        print(f"     Z: [{coords_sample[:, 2].min():.6f}, {coords_sample[:, 2].max():.6f}]")

        fields_sample = data['fields'][start_idx:end_idx]
        print(f"\n   [场数据范围 (Fields)]:")
        for i in range(4):
            print(f"     Field {i + 1}: [{fields_sample[:, i].min():.6f}, {fields_sample[:, i].max():.6f}]")

        # 5. PyTorch Dataset 测试
        print("\n🧪 5. PyTorch Dataset 接口测试:")
        print("-" * 40)

        try:
            from pinn_dataset import PINNDataset

            dataset = PINNDataset(npz_path)
            print(f"✅ PINNDataset初始化成功 (长度: {len(dataset)})")

            inputs, targets = dataset[sample_index]
            print(f"✅ 样本 {sample_index} 张量获取成功")
            print(f"   输入张量 (Inputs) 形状: {inputs.shape}  (应为 N x 8: 3个坐标 + 1个区域 + 4个扩展参数)")
            print(f"   目标张量 (Targets) 形状: {targets.shape} (应为 N x 4)")

            # 变长样本DataLoader测试
            dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
            batch_inputs, batch_targets = next(iter(dataloader))
            print(f"✅ DataLoader (batch_size=1) 获取成功")
            print(f"   批次输入形状: {batch_inputs.shape}")
            print(f"   批次目标形状: {batch_targets.shape}")

        except ImportError:
            print("⚠️ 未找到 pinn_dataset.py 文件，跳过 Dataset 接口测试。")
        except Exception as e:
            print(f"❌ PyTorch Dataset测试失败: {e}")

        data.close()

        print("\n" + "=" * 70)
        print("✅ 数据集前处理可靠性检查完成")
        print("=" * 70)
        return True

    except Exception as e:
        print(f"❌ 检查过程中出现错误: {e}")
        return False


def quick_check(npz_path):
    """快速检查npz文件 (仅打印形状)"""
    if not os.path.exists(npz_path):
        print(f"❌ 文件不存在: {npz_path}")
        return

    data = np.load(npz_path)
    print("🔍 快速检查结果 (仅形状):")
    print("-" * 30)

    for key in data.keys():
        print(f"{key}: {data[key].shape}")

    if 'ptr' in data.keys():
        print(f"\n✅ 检测到变长样本结构，包含样本数: {len(data['ptr']) - 1}")

    data.close()


def main():
    # 设置npz文件路径
    npz_path = r"F:/code/dataset0314/dataset0324_test/dataset_test_waitui_04_only_t_grad_t.npz"

    print("选择检查模式:")
    print("1. 快速检查 (仅查看维度)")
    print("2. 完整检查 (维度、极值范围、NaN/Inf检测、接口测试)")

    choice = input("请输入选择 (1 或 2): ").strip()

    if choice == "1":
        quick_check(npz_path)
    else:
        sample_idx = int(input("请输入要抽样检查的样本索引 (默认 0): ") or "0")
        check_npz_dataset(npz_path, sample_index=sample_idx)


if __name__ == "__main__":
    main()