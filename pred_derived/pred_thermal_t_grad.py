import torch
import numpy as np
import pandas as pd
import os
from Net.network_module import ThermoMechanicalNet


class ThermalPredictor:
    """热传导模型预测器（支持单样本温度及温度梯度预测）"""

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
            # 提前将归一化参数转换为 Tensor 并放到 GPU 上，方便后续保留计算图
            self.norm_stats = {
                'input_mean': torch.FloatTensor(checkpoint['norm_stats']['input_mean']).to(self.device),
                'input_std': torch.FloatTensor(checkpoint['norm_stats']['input_std']).to(self.device),
                'output_mean': torch.FloatTensor(checkpoint['norm_stats']['output_mean']).to(self.device),
                'output_std': torch.FloatTensor(checkpoint['norm_stats']['output_std']).to(self.device)
            }
            print("已加载并转换归一化参数为 Tensor")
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
        model.eval()  # 保持评估模式 (Dropout/BatchNorm 行为)，但不影响 autograd

        return model

    def predict_single_npz(self, npz_file, output_dir="prediction_results_thermal"):
        """
        从单个样本的 NPZ 文件进行极速预测，包含温度及自动微分求解的温度梯度
        """
        os.makedirs(output_dir, exist_ok=True)
        print(f"\n正在读取单样本 NPZ 文件: {npz_file}")

        try:
            data = np.load(npz_file)
        except Exception as e:
            raise ValueError(f"读取 NPZ 文件失败: {e}")

        # 解析坐标、区域
        coords = data["coords"].reshape(-1, 3)
        region_labels = data["region"].reshape(-1)

        # 修改1：读取真实场数据（包含温度和温度梯度）
        # 假设 fields 第0列是温度，第1, 2, 3列分别是 x, y, z 方向的温度梯度
        fields = data["fields"]
        if fields.shape[-1] < 4:
            raise ValueError("fields 的维度不足以包含温度和3个方向的梯度，请检查数据集！")

        true_temperature = fields[:, 0]
        true_grad_x = fields[:, 1]
        true_grad_y = fields[:, 2]
        true_grad_z = fields[:, 3]

        params = data["parameters"].reshape(1, 4)
        num_points = coords.shape[0]
        params_flat = np.repeat(params, num_points, axis=0)

        print(f"读取到 {num_points} 个数据点")

        # 修改2：利用 PyTorch 构建张量，并为坐标启用 requires_grad=True
        coords_tensor = torch.tensor(coords, dtype=torch.float32, device=self.device, requires_grad=True)
        region_tensor = torch.tensor(region_labels.reshape(-1, 1), dtype=torch.float32, device=self.device)
        params_tensor = torch.tensor(params_flat, dtype=torch.float32, device=self.device)

        # 拼接原始输入张量
        raw_inputs_tensor = torch.cat([coords_tensor, region_tensor, params_tensor], dim=1)

        # 在 Tensor 层面进行归一化，这样计算图能够记录归一化操作
        # dT/dX = dT/dX_norm * dX_norm/dX (框架会自动应用链式法则)
        if self.norm_stats is not None:
            inputs_tensor = (raw_inputs_tensor - self.norm_stats['input_mean']) / self.norm_stats['input_std']
        else:
            inputs_tensor = raw_inputs_tensor

        print("正在进行 GPU 全量加速预测及自动微分计算梯度...")

        # 修改3：移除 torch.no_grad()，因为我们需要计算关于输入的梯度
        predictions_norm_tensor = self.model(inputs_tensor)

        # 在 Tensor 层面进行反归一化
        if self.norm_stats is not None:
            predictions_tensor = predictions_norm_tensor * self.norm_stats['output_std'] + self.norm_stats[
                'output_mean']
        else:
            predictions_tensor = predictions_norm_tensor

        # 修改4：使用自动微分计算温度关于空间坐标的梯度
        # grad_outputs 用于指定反向传播时的权重，对于逐点独立的标量输出，设为全 1 即可
        grad_outputs = torch.ones_like(predictions_tensor)

        # torch.autograd.grad 会返回一个 tuple，包含每个输入的梯度
        # 这里我们求 predictions_tensor 对 coords_tensor 的偏导数
        gradients_tensor = torch.autograd.grad(
            outputs=predictions_tensor,
            inputs=coords_tensor,
            grad_outputs=grad_outputs,
            create_graph=False,  # 如果不需要求二阶导，设为 False 以节省内存
            retain_graph=False
        )[0]  # 提取 tuple 中的第一个元素，即形状为 [N, 3] 的梯度张量

        # 将张量转换回 Numpy 用于保存和评估
        # detach() 是必须的，因为张量此时带有梯度信息
        pred_temperature = predictions_tensor.detach().cpu().numpy()[:, 0]
        pred_gradients = gradients_tensor.detach().cpu().numpy()

        pred_grad_x = pred_gradients[:, 0]
        pred_grad_y = pred_gradients[:, 1]
        pred_grad_z = pred_gradients[:, 2]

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
            'true_temperature': true_temperature,
            'pred_grad_x': pred_grad_x,
            'true_grad_x': true_grad_x,
            'pred_grad_y': pred_grad_y,
            'true_grad_y': true_grad_y,
            'pred_grad_z': pred_grad_z,
            'true_grad_z': true_grad_z,
        })

        results_df['error_temperature'] = np.abs(results_df['pred_temperature'] - results_df['true_temperature'])
        results_df['error_grad_x'] = np.abs(results_df['pred_grad_x'] - results_df['true_grad_x'])
        results_df['error_grad_y'] = np.abs(results_df['pred_grad_y'] - results_df['true_grad_y'])
        results_df['error_grad_z'] = np.abs(results_df['pred_grad_z'] - results_df['true_grad_z'])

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

        # 计算温度的统计信息
        mae_t = results_df['error_temperature'].mean()
        rmse_t = np.sqrt((results_df['error_temperature'] ** 2).mean())

        # 计算梯度的统计信息
        mae_gx = results_df['error_grad_x'].mean()
        rmse_gx = np.sqrt((results_df['error_grad_x'] ** 2).mean())

        mae_gy = results_df['error_grad_y'].mean()
        rmse_gy = np.sqrt((results_df['error_grad_y'] ** 2).mean())

        mae_gz = results_df['error_grad_z'].mean()
        rmse_gz = np.sqrt((results_df['error_grad_z'] ** 2).mean())

        print(f"【全场温度 T 预测】 MAE: {mae_t:.6f} | RMSE: {rmse_t:.6f}")
        print(f"【X向梯度 dT/dx】  MAE: {mae_gx:.6f} | RMSE: {rmse_gx:.6f}")
        print(f"【Y向梯度 dT/dy】  MAE: {mae_gy:.6f} | RMSE: {rmse_gy:.6f}")
        print(f"【Z向梯度 dT/dz】  MAE: {mae_gz:.6f} | RMSE: {rmse_gz:.6f}")

        regions = {0: '基体', 1: '经纱', 2: '纬纱'}
        print("\n=== 按区域统计 (MAE) ===")
        for region_id, region_name in regions.items():
            region_df = results_df[results_df['region_label'] == region_id]
            if len(region_df) > 0:
                print(f"{region_name}区域: T={region_df['error_temperature'].mean():.6f}, "
                      f"dT/dx={region_df['error_grad_x'].mean():.6f}, "
                      f"dT/dy={region_df['error_grad_y'].mean():.6f}, "
                      f"dT/dz={region_df['error_grad_z'].mean():.6f}")

    def _save_results_by_region(self, results_df, output_dir):
        regions = {0: 'matrix', 1: 'warp', 2: 'weft'}
        for region_id, region_name in regions.items():
            region_df = results_df[results_df['region_label'] == region_id]
            if len(region_df) > 0:
                region_file = os.path.join(output_dir, f"{region_name}_region_prediction.csv")
                region_df.to_csv(region_file, index=False, encoding='utf-8-sig')


def main():
    model_path = "F:/code/model/models_thermal_decoupled_0328_dem_0.01/best_model.pth"
    single_sample_npz = "F:/code/dataset0314/dataset0324_test/dataset_test_waitui_04_only_t_grad_t.npz"
    output_dir = "F:/code/pred_test_planb/prediction_results_thermal_waitui_04_PINN_dem_1_t_grad_t"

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