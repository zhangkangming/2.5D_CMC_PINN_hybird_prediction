import torch
import numpy as np
import pandas as pd
import os
from Net.network_module_attention import ThermoMechanicalNetWithPhysicsAttention


class ThermalAttentionPredictor:
    """热传导模型预测器（使用多头自注意力机制）"""

    def __init__(self, model_path, device=None, use_physics_attention=True, attention_position=3, num_heads=4):
        """
        初始化预测器

        参数:
            model_path: 模型文件路径
            device: 设备 (cpu/cuda)
            use_physics_attention: 是否使用物理感知注意力机制
            attention_position: 注意力层插入位置
            num_heads: 注意力头数
        """
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path
        self.use_physics_attention = use_physics_attention
        self.attention_position = attention_position
        self.num_heads = num_heads

        self.norm_stats = None

        # 加载模型
        self.model = self._load_model()
        print(f"热传导注意力预测器初始化完成，使用设备: {self.device}")
        print(f"注意力机制: {use_physics_attention}, 位置: {attention_position}, 头数: {num_heads}")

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
        output_dim = 1  # 只保留温度场
        model = ThermoMechanicalNetWithPhysicsAttention(
            input_dim=input_dim,
            output_dim=output_dim,
            use_physics_attention=self.use_physics_attention,
            attention_position=self.attention_position,
            num_heads=self.num_heads
        )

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

    def predict_from_excel(self, excel_file, output_dir="prediction_results_thermal_attention"):
        """
        从Excel文件进行热传导预测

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
        if df.shape[1] < 6:
            raise ValueError(f"热传导Excel文件需要至少6列，当前有{df.shape[1]}列")

        # 提取输入数据 (前4列: 坐标x,y,z + 纬纱宽度)
        input_data = df.iloc[:, :4].values.astype(np.float32)
        print(f"读取到 {len(input_data)} 个数据点")
        print(f"输入数据形状: {input_data.shape}")

        # 提取真实值 (第6列: 温度)
        true_values = df.iloc[:, 5].values.astype(np.float32)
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
        print("正在进行热传导预测（使用注意力机制）...")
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

        # 添加预测结果（只包含温度）
        results_df['pred_temperature'] = predictions_np[:, 0]  # 预测温度

        # 添加真实值（只包含温度）
        results_df['true_temperature'] = true_values  # 真实温度

        # 计算误差（只包含温度）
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
        """计算预测统计信息"""
        print("\n=== 热传导预测统计信息（注意力机制）===")
        print("-" * 50)

        # 温度预测统计
        mae = results_df['error_temperature'].mean()
        rmse = np.sqrt((results_df['error_temperature'] ** 2).mean())
        max_error = results_df['error_temperature'].max()
        relative_error = mae / (np.abs(results_df['true_temperature']).mean() + 1e-8)

        print(f"温度预测:")
        print(f"  平均绝对误差 (MAE): {mae:.6f}")
        print(f"  均方根误差 (RMSE): {rmse:.6f}")
        print(f"  最大误差: {max_error:.6f}")
        print(f"  相对误差: {relative_error:.4f}")

        # 按区域统计
        regions = {
            0: '基体',
            1: '经纱',
            2: '纬纱'
        }

        print("\n=== 按区域统计 ===")
        for region_id, region_name in regions.items():
            region_df = results_df[results_df['region_label'] == region_id]
            if len(region_df) > 0:
                region_mae = region_df['error_temperature'].mean()
                region_rmse = np.sqrt((region_df['error_temperature'] ** 2).mean())
                region_max_error = region_df['error_temperature'].max()
                print(f"{region_name}区域:")
                print(f"  平均绝对误差 (MAE): {region_mae:.6f}")
                print(f"  均方根误差 (RMSE): {region_rmse:.6f}")
                print(f"  最大误差: {region_max_error:.6f}")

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
    model_path = "models_thermal_attention/best_model.pth"  # 热传导注意力模型路径
    excel_file = "E:/code/t_test_1.2588.xlsx"  # 测试数据文件
    output_dir = "prediction_results_thermal_attention"  # 输出目录

    # 注意力机制参数
    use_physics_attention = True  # 使用物理感知注意力机制
    attention_position = 3  # 在第3-4层之间插入注意力层
    num_heads = 4  # 4个注意力头

    try:
        # 创建预测器
        predictor = ThermalAttentionPredictor(
            model_path,
            use_physics_attention=use_physics_attention,
            attention_position=attention_position,
            num_heads=num_heads
        )

        # 进行预测
        results = predictor.predict_from_excel(excel_file, output_dir)

        print("\n=== 热传导预测完成（使用注意力机制）===")
        print(f"结果保存在: {output_dir} 目录")
        print("包含以下文件:")
        print("  - thermal_prediction_results.csv (完整结果)")
        print("  - 按区域划分的预测结果文件")

    except Exception as e:
        print(f"预测过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
