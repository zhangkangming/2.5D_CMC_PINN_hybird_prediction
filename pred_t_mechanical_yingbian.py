import torch
import numpy as np
import pandas as pd
import os
from Net.network_module import ThermoMechanicalNet


class ThermoMechanicalPredictor:
    """热力耦合模型预测器（支持自动微分提取应变场）"""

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

        # 8维输入, 4维输出 (T, u, v, w)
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

    def predict_and_compute_strain(self, npz_file, output_dir="prediction_results_thermo_mechanical"):
        """
        极速预测并利用 Autograd 计算全场应变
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

        fields = data["fields"].reshape(-1, 4)
        true_T = fields[:, 0]
        true_u = fields[:, 1]
        true_v = fields[:, 2]
        true_w = fields[:, 3]

        params = data["parameters"].reshape(1, 4)
        num_points = coords.shape[0]
        params_flat = np.repeat(params, num_points, axis=0)

        input_data = np.column_stack([
            coords,
            region_labels.reshape(-1, 1),
            params_flat
        ]).astype(np.float32)

        print(f"读取到 {num_points} 个数据点")

        # 归一化输入
        if self.norm_stats is not None:
            input_data_norm = self._normalize_input(input_data)
        else:
            input_data_norm = input_data

        # ---------------------------------------------------------
        # ★ 开启分批次计算位移与应变 (防止 Autograd 计算图把显存撑爆)
        # ---------------------------------------------------------
        print("正在进行 GPU 全量加速预测并计算物理应变场...")
        batch_size = 5000  # 根据你的显存大小可适当调大或调小

        pred_T_list, pred_u_list, pred_v_list, pred_w_list = [], [], [], []
        eps_xx_list, eps_yy_list, eps_zz_list = [], [], []
        gamma_yz_list, gamma_xz_list, gamma_xy_list = [], [], []

        # 获取反归一化所需的统计量并转为 Tensor
        std_out = torch.tensor(self.norm_stats['output_std'], dtype=torch.float32, device=self.device)
        mean_out = torch.tensor(self.norm_stats['output_mean'], dtype=torch.float32, device=self.device)
        std_in_x = self.norm_stats['input_std'][0]
        std_in_y = self.norm_stats['input_std'][1]
        std_in_z = self.norm_stats['input_std'][2]

        for i in range(0, num_points, batch_size):
            batch_inputs_norm = torch.FloatTensor(input_data_norm[i:i + batch_size]).to(self.device)
            # ★ 必须要求输入数据的梯度，这是求导的关键！
            batch_inputs_norm.requires_grad_(True)

            # 前向传播 (输出为归一化状态)
            batch_outputs_norm = self.model(batch_inputs_norm)

            # 还原为物理尺度的预测值 (为了求得物理尺度的导数)
            batch_outputs_phys = batch_outputs_norm * std_out + mean_out

            T_phys = batch_outputs_phys[:, 0]
            u_phys = batch_outputs_phys[:, 1]
            v_phys = batch_outputs_phys[:, 2]
            w_phys = batch_outputs_phys[:, 3]

            # 保存预测位移和温度 (分离计算图并放到CPU)
            pred_T_list.append(T_phys.detach().cpu().numpy())
            pred_u_list.append(u_phys.detach().cpu().numpy())
            pred_v_list.append(v_phys.detach().cpu().numpy())
            pred_w_list.append(w_phys.detach().cpu().numpy())

            # ---------------------------------------------------------
            # ---------------------------------------------------------
            # 利用 Autograd 求解一阶偏导数
            # ---------------------------------------------------------
            # ★ 修复：前两次求导必须加上 retain_graph=True，防止计算图被提前释放！
            grad_u = \
            torch.autograd.grad(u_phys, batch_inputs_norm, grad_outputs=torch.ones_like(u_phys), retain_graph=True)[0]
            grad_v = \
            torch.autograd.grad(v_phys, batch_inputs_norm, grad_outputs=torch.ones_like(v_phys), retain_graph=True)[0]
            # 最后一次求 w 的导数时，不需要保留了，让 PyTorch 自动释放显存
            grad_w = torch.autograd.grad(w_phys, batch_inputs_norm, grad_outputs=torch.ones_like(w_phys))[0]

            # 链式法则：将对归一化坐标的偏导，转换为对物理坐标的偏导
            # d(u_phys)/d(x_phys) = d(u_phys)/d(x_norm) * d(x_norm)/d(x_phys) = grad_u[:, 0] / std_in_x
            du_dx = grad_u[:, 0] / std_in_x
            du_dy = grad_u[:, 1] / std_in_y
            du_dz = grad_u[:, 2] / std_in_z

            dv_dx = grad_v[:, 0] / std_in_x
            dv_dy = grad_v[:, 1] / std_in_y
            dv_dz = grad_v[:, 2] / std_in_z

            dw_dx = grad_w[:, 0] / std_in_x
            dw_dy = grad_w[:, 1] / std_in_y
            dw_dz = grad_w[:, 2] / std_in_z

            # 计算工程应变
            eps_xx = du_dx
            eps_yy = dv_dy
            eps_zz = dw_dz
            gamma_yz = dv_dz + dw_dy
            gamma_xz = du_dz + dw_dx
            gamma_xy = du_dy + dv_dx

            # 保存应变 (分离计算图并放到CPU)
            eps_xx_list.append(eps_xx.detach().cpu().numpy())
            eps_yy_list.append(eps_yy.detach().cpu().numpy())
            eps_zz_list.append(eps_zz.detach().cpu().numpy())
            gamma_yz_list.append(gamma_yz.detach().cpu().numpy())
            gamma_xz_list.append(gamma_xz.detach().cpu().numpy())
            gamma_xy_list.append(gamma_xy.detach().cpu().numpy())

        # 拼接所有批次的数据
        pred_T = np.concatenate(pred_T_list)
        pred_u = np.concatenate(pred_u_list)
        pred_v = np.concatenate(pred_v_list)
        pred_w = np.concatenate(pred_w_list)

        eps_xx = np.concatenate(eps_xx_list)
        eps_yy = np.concatenate(eps_yy_list)
        eps_zz = np.concatenate(eps_zz_list)
        gamma_yz = np.concatenate(gamma_yz_list)
        gamma_xz = np.concatenate(gamma_xz_list)
        gamma_xy = np.concatenate(gamma_xy_list)

        # 创建结果 DataFrame
        results_df = pd.DataFrame({
            'x': coords[:, 0], 'y': coords[:, 1], 'z': coords[:, 2],
            'param_1': params_flat[:, 0], 'param_2': params_flat[:, 1],
            'param_3': params_flat[:, 2], 'param_4': params_flat[:, 3],
            'region_label': region_labels,

            # 原有的温度和位移场
            'pred_T': pred_T, 'true_T': true_T, 'error_T': np.abs(pred_T - true_T),
            'pred_u': pred_u, 'true_u': true_u, 'error_u': np.abs(pred_u - true_u),
            'pred_v': pred_v, 'true_v': true_v, 'error_v': np.abs(pred_v - true_v),
            'pred_w': pred_w, 'true_w': true_w, 'error_w': np.abs(pred_w - true_w),

            # ★ 新增：模型预测出的物理应变场
            'eps_xx': eps_xx,
            'eps_yy': eps_yy,
            'eps_zz': eps_zz,
            'gamma_yz': gamma_yz,
            'gamma_xz': gamma_xz,
            'gamma_xy': gamma_xy
        })

        # 保存完整结果
        complete_results_path = os.path.join(output_dir, "thermo_mechanical_prediction_results_with_strain.csv")
        results_df.to_csv(complete_results_path, index=False, encoding='utf-8-sig')
        print(f"完整预测结果（含应变场）已保存到: {complete_results_path}")

        return results_df


def main():
    model_path = "F:/code/model/models_thermal_mechanical_dd_0325/best_model_dd.pth"
    single_sample_npz = "F:/code/dataset0314/dataset0324_test/dataset_test_waitui_02.npz"
    output_dir = "F:/code/pred_test/prediction_results_thermo_mechanical_dd_waitui_strain_02"

    try:
        predictor = ThermoMechanicalPredictor(model_path)
        # 调用新方法
        results = predictor.predict_and_compute_strain(single_sample_npz, output_dir)
        print("\n=== 位移与应变场预测完成 ===")
    except Exception as e:
        print(f"预测过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()