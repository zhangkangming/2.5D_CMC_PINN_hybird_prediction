import torch
import numpy as np
import pandas as pd
import os
from Net.network_module import ThermoMechanicalNet


class ThermoMechanicalPredictor:
    """热力耦合模型预测器"""

    def __init__(self, model_path, device=None):
        """
        初始化预测器

        参数:
            model_path: 模型文件路径
            device: 设备 (cpu/cuda)
        """
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path

        self.norm_stats = None

        # 加载模型
        self.model = self._load_model()
        print(f"热力耦合预测器初始化完成，使用设备: {self.device}")

    def _load_model(self):
        """加载训练好的模型"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")

        # 加载检查点
        checkpoint = torch.load(self.model_path, map_location=self.device)

        # 从检查点获取归一化参数
        if 'norm_stats' in checkpoint:
            self.norm_stats = checkpoint['norm_stats']
            print("已加载归一化参数")
            if self.norm_stats is not None:
                print(f"输入均值: {self.norm_stats['input_mean']}")
                print(f"输入标准差: {self.norm_stats['input_std']}")
                print(f"输出均值: {self.norm_stats['output_mean']}")
                print(f"输出标准差: {self.norm_stats['output_std']}")
        else:
            print("警告: 模型文件中未找到归一化参数，将使用原始预测值")
            self.norm_stats = None

        # 创建模型并加载权重
        input_dim = 4  # 坐标x,y,z + 纬纱宽度
        output_dim = 4  # 温度 + 三个方向位移
        model = ThermoMechanicalNet(input_dim=input_dim, output_dim=output_dim)

        # 加载模型状态
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            # 如果检查点格式不同，尝试直接加载
            model.load_state_dict(checkpoint)

        model.to(self.device)
        model.eval()

        print(f"模型已从 {self.model_path} 加载")
        return model

    def _denormalize_output(self, normalized_output):
        """对模型输出进行反归一化"""
        if self.norm_stats is None:
            return normalized_output

        output_mean = self.norm_stats['output_mean']
        output_std = self.norm_stats['output_std']

        # 反归一化: output = normalized_output * output_std + output_mean
        denormalized_output = normalized_output * output_std + output_mean
        return denormalized_output

    def _normalize_input(self, input_data):
        """对输入数据进行归一化"""
        if self.norm_stats is None:
            return input_data

        input_mean = self.norm_stats['input_mean']
        input_std = self.norm_stats['input_std']

        # 归一化: normalized_input = (input - input_mean) / input_std
        normalized_input = (input_data - input_mean) / input_std
        return normalized_input

    def predict_from_excel(self, excel_file, output_dir="prediction_results"):
        """
        从Excel文件进行热力耦合预测

        参数:
            excel_file: Excel文件路径
            output_dir: 输出目录

        返回:
            results_df: 包含预测结果的DataFrame
        """
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)

        # 读取Excel文件
        print(f"正在读取Excel文件: {excel_file}")
        try:
            df = pd.read_excel(excel_file, header=None)  # 无表头读取
        except Exception as e:
            raise ValueError(f"读取Excel文件失败: {e}")

        # 检查列数
        if df.shape[1] < 9:
            raise ValueError(f"Excel文件需要至少9列，当前有{df.shape[1]}列")

        # 提取输入数据 (前4列: 坐标x,y,z + 纬纱宽度)
        input_data = df.iloc[:, :4].values.astype(np.float32)
        print(f"读取到 {len(input_data)} 个数据点")
        print(f"输入数据形状: {input_data.shape}")

        # 提取真实值 (第6-9列: 温度 + 位移u,v,w)
        true_values = df.iloc[:, 5:9].values.astype(np.float32)
        print(f"真实值数据形状: {true_values.shape}")

        # 提取区域标识 (第5列)
        region_labels = df.iloc[:, 4].values.astype(np.int32)
        print(
            f"区域标识分布: 基体={np.sum(region_labels == 0)}, 经纱={np.sum(region_labels == 1)}, 纬纱={np.sum(region_labels == 2)}")

        # 对输入数据进行归一化
        if self.norm_stats is not None:
            print("对输入数据进行归一化...")
            input_data = self._normalize_input(input_data)

        # 转换为Tensor
        inputs = torch.FloatTensor(input_data).to(self.device)

        # 进行预测
        print("正在进行热力耦合预测...")
        with torch.no_grad():
            predictions = self.model(inputs)

        # 转换为numpy数组
        predictions_np = predictions.cpu().numpy()

        # 对预测结果进行反归一化
        if self.norm_stats is not None:
            print("对预测结果进行反归一化...")
            predictions_np = self._denormalize_output(predictions_np)

        # 创建结果DataFrame
        results_df = pd.DataFrame({
            'x': df.iloc[:, 0],  # 坐标x
            'y': df.iloc[:, 1],  # 坐标y
            'z': df.iloc[:, 2],  # 坐标z
            'weft_width': df.iloc[:, 3],  # 纬纱宽度
            'region_label': region_labels,  # 区域标识
        })

        # 添加预测结果
        results_df['pred_temperature'] = predictions_np[:, 0]  # 预测温度
        results_df['pred_displacement_u'] = predictions_np[:, 1]  # 预测位移u
        results_df['pred_displacement_v'] = predictions_np[:, 2]  # 预测位移v
        results_df['pred_displacement_w'] = predictions_np[:, 3]  # 预测位移w

        # 添加真实值
        results_df['true_temperature'] = true_values[:, 0]  # 真实温度
        results_df['true_displacement_u'] = true_values[:, 1]  # 真实位移u
        results_df['true_displacement_v'] = true_values[:, 2]  # 真实位移v
        results_df['true_displacement_w'] = true_values[:, 3]  # 真实位移w

        # 计算误差
        results_df['error_temperature'] = np.abs(results_df['pred_temperature'] - results_df['true_temperature'])
        results_df['error_displacement_u'] = np.abs(
            results_df['pred_displacement_u'] - results_df['true_displacement_u'])
        results_df['error_displacement_v'] = np.abs(
            results_df['pred_displacement_v'] - results_df['true_displacement_v'])
        results_df['error_displacement_w'] = np.abs(
            results_df['pred_displacement_w'] - results_df['true_displacement_w'])

        # 计算统计信息
        self._calculate_statistics(results_df)

        # 保存完整结果
        complete_results_path = os.path.join(output_dir, "thermo_mechanical_prediction_results.csv")
        results_df.to_csv(complete_results_path, index=False, encoding='utf-8-sig')
        print(f"完整预测结果已保存到: {complete_results_path}")

        # 分别保存每个物理量的预测结果
        self._save_individual_results(results_df, output_dir)

        # 按区域保存结果
        self._save_results_by_region(results_df, output_dir)

        return results_df

    def _calculate_statistics(self, results_df):
        """计算预测统计信息"""
        print("\n=== 热力耦合预测统计信息 ===")
        print("-" * 60)

        variables = {
            'temperature': '温度',
            'displacement_u': 'X方向位移',
            'displacement_v': 'Y方向位移',
            'displacement_w': 'Z方向位移'
        }

        for var_key, var_name in variables.items():
            pred_col = f'pred_{var_key}'
            true_col = f'true_{var_key}'
            error_col = f'error_{var_key}'

            # 计算统计指标
            mae = results_df[error_col].mean()
            rmse = np.sqrt((results_df[error_col] ** 2).mean())
            max_error = results_df[error_col].max()
            relative_error = mae / (np.abs(results_df[true_col]).mean() + 1e-8)

            print(f"{var_name}预测:")
            print(f"  平均绝对误差 (MAE): {mae:.6f}")
            print(f"  均方根误差 (RMSE): {rmse:.6f}")
            print(f"  最大误差: {max_error:.6f}")
            print(f"  相对误差: {relative_error:.4f}")
            print()

        # 总体统计
        total_mae = np.mean([
            results_df['error_temperature'].mean(),
            results_df['error_displacement_u'].mean(),
            results_df['error_displacement_v'].mean(),
            results_df['error_displacement_w'].mean()
        ])
        print(f"总体平均绝对误差: {total_mae:.6f}")

    def _save_individual_results(self, results_df, output_dir):
        """分别保存每个物理量的预测结果"""
        # 保存温度预测结果
        t_df = results_df[['x', 'y', 'z', 'weft_width', 'region_label',
                           'pred_temperature', 'true_temperature', 'error_temperature']]
        t_df.to_csv(os.path.join(output_dir, "temperature_prediction.csv"), index=False, encoding='utf-8-sig')

        # 保存位移预测结果
        displacement_df = results_df[['x', 'y', 'z', 'weft_width', 'region_label',
                                      'pred_displacement_u', 'true_displacement_u', 'error_displacement_u',
                                      'pred_displacement_v', 'true_displacement_v', 'error_displacement_v',
                                      'pred_displacement_w', 'true_displacement_w', 'error_displacement_w',]]
        displacement_df.to_csv(os.path.join(output_dir, "displacement_prediction.csv"), index=False,
                               encoding='utf-8-sig')

        print("各物理量预测结果已分别保存:")
        print(f"  温度预测: {os.path.join(output_dir, 'temperature_prediction.csv')}")
        print(f"  位移预测: {os.path.join(output_dir, 'displacement_prediction.csv')}")

    def _save_results_by_region(self, results_df, output_dir):
        """按区域保存预测结果"""
        regions = {
            0: 'matrix',
            1: 'warp',
            2: 'weft'
        }

        for region_id, region_name in regions.items():
            region_df = results_df[results_df['region_label'] == region_id]
            if len(region_df) > 0:
                region_file = os.path.join(output_dir, f"{region_name}_region_prediction.csv")
                region_df.to_csv(region_file, index=False, encoding='utf-8-sig')
                print(f"  {region_name}区域预测: {region_file}")


def main():
    """主函数"""
    # 设置模型路径和Excel文件路径
    model_path = "models_thermal_mechanical_0.1/0.1_01/model_epoch_240.pth"
    excel_file = "D:/zkm/test0121/t_test_1.2588.xlsx"
    output_dir = "prediction_results"

    try:
        # 创建预测器
        predictor = ThermoMechanicalPredictor(model_path)

        # 进行预测
        results = predictor.predict_from_excel(excel_file, output_dir)

        print("\n=== 热力耦合预测完成 ===")
        print(f"结果保存在: {output_dir} 目录")
        print("包含以下文件:")
        print("  - thermo_mechanical_prediction_results.csv (完整结果)")
        print("  - temperature_prediction.csv (温度预测)")
        print("  - displacement_prediction.csv (位移预测)")
        print("  - 按区域划分的预测结果文件")

    except Exception as e:
        print(f"预测过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
