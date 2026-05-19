import torch
import numpy as np
import pandas as pd
import os
from Net.network_module import ThermoMechanicalNet


class ThermoMechanicalPredictor:
    """热力耦合模型预测器"""

    def __init__(self, model_path, device=None):
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path
        self.norm_stats = None

        self.model = self._load_model()
        print(f"热力耦合预测器初始化完成，使用设备: {self.device}")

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

        # 8维输入 (坐标x3 + 区域x1 + 参数x4)，4维输出 (温度T, 位移u, v, w)
        input_dim = 8
        output_dim = 4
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

    def predict_single_npz(self, npz_file, output_dir="prediction_results_thermo_mechanical"):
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

        # 热力耦合模型 NPZ 中包含 4 个真实场数据 [T, u, v, w]
        fields = data["fields"].reshape(-1, 4)
        true_T = fields[:, 0]
        true_u = fields[:, 1]
        true_v = fields[:, 2]
        true_w = fields[:, 3]

        # 获取并扩展编织参数
        params = data["parameters"].reshape(1, 4)
        num_points = coords.shape[0]
        params_flat = np.repeat(params, num_points, axis=0)

        # 严格按照训练集的顺序拼接：坐标(3) + 区域(1) + 参数(4)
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

        # ★ 极速推理：全量送入 GPU
        print("正在进行 GPU 全量加速预测...")
        inputs_tensor = torch.FloatTensor(input_data_norm).to(self.device)

        with torch.no_grad():
            predictions_tensor = self.model(inputs_tensor)

        predictions_np = predictions_tensor.cpu().numpy()

        # 反归一化
        if self.norm_stats is not None:
            predictions_np = self._denormalize_output(predictions_np)

        # 解析预测结果
        pred_T = predictions_np[:, 0]
        pred_u = predictions_np[:, 1]
        pred_v = predictions_np[:, 2]
        pred_w = predictions_np[:, 3]

        # 创建结果 DataFrame(data, index, columns, dtype, copy)
        results_df = pd.DataFrame({
            'x': coords[:, 0],
            'y': coords[:, 1],
            'z': coords[:, 2],
            'param_1': params_flat[:, 0],
            'param_2': params_flat[:, 1],
            'param_3': params_flat[:, 2],
            'param_4': params_flat[:, 3],
            'region_label': region_labels,
            # 温度场
            'pred_T': pred_T,
            'true_T': true_T,
            'error_T': np.abs(pred_T - true_T),
            # X向位移场
            'pred_u': pred_u,
            'true_u': true_u,
            'error_u': np.abs(pred_u - true_u),
            # Y向位移场
            'pred_v': pred_v,
            'true_v': true_v,
            'error_v': np.abs(pred_v - true_v),
            # Z向位移场
            'pred_w': pred_w,
            'true_w': true_w,
            'error_w': np.abs(pred_w - true_w),
        })

        # 计算统计信息
        self._calculate_statistics(results_df)

        # 保存完整结果
        complete_results_path = os.path.join(output_dir, "thermo_mechanical_prediction_results.csv")
        results_df.to_csv(complete_results_path, index=False, encoding='utf-8-sig')
        print(f"完整预测结果已保存到: {complete_results_path}")

        # 按区域保存结果
        self._save_results_by_region(results_df, output_dir)

        return results_df

    def _calculate_statistics(self, results_df):
        print("\n=== 热力耦合预测统计信息 (全场) ===")
        print("-" * 50)

        fields_to_eval = [
            ('T (温度)', 'T'),
            ('u (X向位移)', 'u'),
            ('v (Y向位移)', 'v'),
            ('w (Z向位移)', 'w')
        ]

        # 全场统计
        for field_name, field_key in fields_to_eval:
            mae = results_df[f'error_{field_key}'].mean()
            rmse = np.sqrt((results_df[f'error_{field_key}'] ** 2).mean())
            max_error = results_df[f'error_{field_key}'].max()
            mean_true_val = np.abs(results_df[f'true_{field_key}']).mean()
            relative_error = mae / (mean_true_val + 1e-8)

            print(f"[{field_name}]:")
            print(f"  MAE: {mae:.6f} | RMSE: {rmse:.6f} | 最大误差: {max_error:.6f} | 相对误差: {relative_error:.4f}")

        # 按区域统计
        regions = {0: '基体', 1: '经纱', 2: '纬纱'}
        print("\n=== 按区域统计 (MAE / RMSE) ===")
        for region_id, region_name in regions.items():
            region_df = results_df[results_df['region_label'] == region_id]
            if len(region_df) > 0:
                print(f"--- {region_name}区域 ---")
                for field_name, field_key in fields_to_eval:
                    r_mae = region_df[f'error_{field_key}'].mean()
                    r_rmse = np.sqrt((region_df[f'error_{field_key}'] ** 2).mean())
                    print(f"  {field_name:10s}: MAE={r_mae:.6f}, RMSE={r_rmse:.6f}")

    def _save_results_by_region(self, results_df, output_dir):
        regions = {0: 'matrix', 1: 'warp', 2: 'weft'}
        for region_id, region_name in regions.items():
            region_df = results_df[results_df['region_label'] == region_id]
            if len(region_df) > 0:
                region_file = os.path.join(output_dir, f"{region_name}_region_prediction.csv")
                region_df.to_csv(region_file, index=False, encoding='utf-8-sig')


def main():
    model_path = "F:/code/model_joint/models_t_m_joint_0409_0.01_dem/model_epoch_23.pth"
    single_sample_npz = "F:/code/dataset0314/dataset0324_test/dataset_test_waitui_02.npz"
    output_dir = "F:/code/pred_test_planc/prediction_results_thermo_mechanical_waitui_02_PINN_joint_dem_epoch23"

    try:
        predictor = ThermoMechanicalPredictor(model_path)
        results = predictor.predict_single_npz(single_sample_npz, output_dir)
        print("\n=== 位移场预测完成 ===")
    except Exception as e:
        print(f"预测过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()