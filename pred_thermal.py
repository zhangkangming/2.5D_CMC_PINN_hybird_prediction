import torch
import numpy as np
import pandas as pd
import os
from Net.network_module import ThermoMechanicalNet


class ThermalPredictor:
    """热传导模型预测器（单样本预测 )"""

    def __init__(self, model_path, device=None):
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path
        self.norm_stats = None

        self.model = self._load_model()
        print(f"热传导预测器初始化完成，使用设备: {self.device}")

    def _load_model(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")

        checkpoint = torch.load(self.model_path, map_location=self.device)

        if 'norm_stats' in checkpoint:
            self.norm_stats = checkpoint['norm_stats']
            print("已加载归一化参数")
        else:
            print("警告: 模型文件中未找到归一化参数，将使用原始预测值")
            self.norm_stats = None

        # 8维输入 (坐标x3 + 区域x1 + 参数x4)，1维输出 (温度)
        input_dim = 8
        output_dim = 1
        model = ThermoMechanicalNet(input_dim=input_dim, output_dim=output_dim)

        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

        model.to(self.device)
        model.eval()

        return model

    def _denormalize_output(self, normalized_output):
        if self.norm_stats is None:
            return normalized_output
        output_mean = self.norm_stats['output_mean']
        output_std = self.norm_stats['output_std']
        return normalized_output * output_std + output_mean

    def _normalize_input(self, input_data):
        if self.norm_stats is None:
            return input_data
        input_mean = self.norm_stats['input_mean']
        input_std = self.norm_stats['input_std']
        return (input_data - input_mean) / input_std

    def predict_single_npz(self, npz_file, output_dir="prediction_results_thermal"):
        """
        从单个样本的 NPZ 文件进行极速预测 (无须切片循环)
        """
        os.makedirs(output_dir, exist_ok=True)
        print(f"\n正在读取单样本 NPZ 文件: {npz_file}")

        try:
            data = np.load(npz_file)
        except Exception as e:
            raise ValueError(f"读取 NPZ 文件失败: {e}")

        # 解析坐标、区域和真实场数据
        coords = data["coords"].reshape(-1, 3)
        region_labels = data["region"].reshape(-1)

        # 处理场数据（提取温度真实值）
        fields = data["fields"].reshape(-1, 4) if data["fields"].shape[-1] == 4 else data["fields"].reshape(-1, 1)
        true_values = fields[:, 0]

        # ★ 简化参数扩展：由于是单样本，直接获取参数并根据总点数 repeat
        # 无论 npz 里存的 params 是 (1, 4) 还是 (4,)，都将其统一重塑为 (1, 4)
        params = data["parameters"].reshape(1, 4)
        num_points = coords.shape[0]
        params_flat = np.repeat(params, num_points, axis=0)

        # 顺序拼接：坐标(3) + 区域(1) + 参数(4)
        input_data = np.column_stack([
            coords,
            region_labels.reshape(-1, 1),
            params_flat
        ]).astype(np.float32)

        print(f"读取到 {num_points} 个数据点")
        print(f"输入数据形状: {input_data.shape}")

        # 归一化输入
        if self.norm_stats is not None:
            input_data_norm = self._normalize_input(input_data)
        else:
            input_data_norm = input_data

        #  极速推理：无须循环，直接一次性全部送入 GPU
        print("正在进行 GPU 全量加速预测...")
        inputs_tensor = torch.FloatTensor(input_data_norm).to(self.device)

        with torch.no_grad():
            predictions_tensor = self.model(inputs_tensor)

        predictions_np = predictions_tensor.cpu().numpy()

        # 反归一化
        if self.norm_stats is not None:
            predictions_np = self._denormalize_output(predictions_np)

        pred_temperature = predictions_np[:, 0]

        # 创建结果 DataFrame
        results_df = pd.DataFrame({
            'x': coords[:, 0],
            'y': coords[:, 1],
            'z': coords[:, 2],
            'param_1': params_flat[:, 0],
            'param_2': params_flat[:, 1],
            'param_3': params_flat[:, 2],
            'param_4': params_flat[:, 3],
            'region_label': region_labels,
            'pred_temperature': pred_temperature,
            'true_temperature': true_values,
        })

        results_df['error_temperature'] = np.abs(results_df['pred_temperature'] - results_df['true_temperature'])

        # 计算统计信息
        self._calculate_statistics(results_df)

        # 保存完整结果
        complete_results_path = os.path.join(output_dir, "thermal_prediction_results.csv")
        results_df.to_csv(complete_results_path, index=False, encoding='utf-8-sig')
        print(f"完整预测结果已保存到: {complete_results_path}")

        # 按区域保存结果
        self._save_results_by_region(results_df, output_dir)

        return results_df

    def _calculate_statistics(self, results_df):
        print("\n=== 热传导预测统计信息 ===")
        print("-" * 50)
        mae = results_df['error_temperature'].mean()
        rmse = np.sqrt((results_df['error_temperature'] ** 2).mean())
        max_error = results_df['error_temperature'].max()
        relative_error = mae / (np.abs(results_df['true_temperature']).mean() + 1e-8)

        print(f"全场温度预测:")
        print(f"  平均绝对误差 (MAE): {mae:.6f}")
        print(f"  均方根误差 (RMSE): {rmse:.6f}")
        print(f"  最大误差: {max_error:.6f}")
        print(f"  相对误差: {relative_error:.4f}")

        regions = {0: '基体', 1: '经纱', 2: '纬纱'}
        print("\n=== 按区域统计 ===")
        for region_id, region_name in regions.items():
            region_df = results_df[results_df['region_label'] == region_id]
            if len(region_df) > 0:
                print(
                    f"{region_name}区域: MAE={region_df['error_temperature'].mean():.6f}, RMSE={np.sqrt((region_df['error_temperature'] ** 2).mean()):.6f}")

    def _save_results_by_region(self, results_df, output_dir):
        regions = {0: 'matrix', 1: 'warp', 2: 'weft'}
        for region_id, region_name in regions.items():
            region_df = results_df[results_df['region_label'] == region_id]
            if len(region_df) > 0:
                region_file = os.path.join(output_dir, f"{region_name}_region_prediction.csv")
                region_df.to_csv(region_file, index=False, encoding='utf-8-sig')


def main():
    model_path = "F:/code/model_improved/models_thermal_decoupled_0328_0.01_0.05_hidden_8/best_external_model.pth"
    single_sample_npz = "F:/code/dataset0314/dataset0324_test/dataset_test_waitui_02_only_t.npz"
    output_dir = "F:/code/pred_test_improved/prediction_results_thermal_waitui_02_PINN_1_5_h_8"

    try:
        predictor = ThermalPredictor(model_path)
        results = predictor.predict_single_npz(single_sample_npz, output_dir)
        print("\n=== 预测完成 ===")
    except Exception as e:
        print(f"预测过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
