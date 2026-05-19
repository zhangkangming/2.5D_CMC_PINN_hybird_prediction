# physics_constraints.py
import torch

class WarpPhysicsConstraint:
    """经纱区域固体力学物理约束（移除热传导方程，仅作热力单向耦合）"""

    def __init__(self, model, device=None, norm_stats=None):
        self.debug = True
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device

        self.model = model
        self.norm_stats = norm_stats

        # 经纱材料参数（正交各向异性）
        self.warp_properties = {
            # 密度 (kg/m³) - 仅保留力学相关及热膨胀参数
            'density': torch.tensor(2500, dtype=torch.float32),
            # 弹性模量 (MPa) - 三个主方向
            'youngs_modulus': torch.tensor([130e3, 130e3, 260e3], dtype=torch.float32),
            # 热膨胀系数 (1/K)
            'thermal_expansion': torch.tensor([4.5e-6, 4.5e-6, 3.2e-6], dtype=torch.float32),
            # 泊松比
            'poissons_ratio': torch.tensor([0.25, 0.18, 0.18], dtype=torch.float32),
            # 剪切模量 (MPa)
            'shear_modulus': torch.tensor([50e3, 80e3, 80e3], dtype=torch.float32)
        }

        # 参考温度
        self.reference_temperature = torch.tensor(293.15, dtype=torch.float32)

        self._transfer_properties_to_device()

    def _transfer_properties_to_device(self):
        """将材料参数转移到设备"""
        for key, value in self.warp_properties.items():
            if isinstance(value, torch.Tensor):
                self.warp_properties[key] = value.to(self.device)
        if isinstance(self.reference_temperature, torch.Tensor):
            self.reference_temperature = self.reference_temperature.to(self.device)

    def _get_norm_stats_tensors(self, norm_stats):
        """获取归一化统计量的tensor形式"""
        if norm_stats is None:
            raise ValueError("归一化统计量未提供")
        input_mean = torch.tensor(norm_stats['input_mean'], dtype=torch.float32, device=self.device)
        input_std = torch.tensor(norm_stats['input_std'], dtype=torch.float32, device=self.device)
        output_mean = torch.tensor(norm_stats['output_mean'], dtype=torch.float32, device=self.device)
        output_std = torch.tensor(norm_stats['output_std'], dtype=torch.float32, device=self.device)
        return input_mean, input_std, output_mean, output_std

    def compute_orthotropic_elasticity_matrix(self, batch_size):
        """计算正交各向异性弹性矩阵"""
        E = self.warp_properties['youngs_modulus']
        v = self.warp_properties['poissons_ratio']
        G = self.warp_properties['shear_modulus']

        C_tensor = torch.zeros(batch_size, 6, 6, dtype=torch.float32, device=self.device)

        for i in range(batch_size):
            S = torch.zeros(6, 6, device=self.device)
            S[0, 0] = 1 / E[0]
            S[0, 1] = -v[0] / E[1]
            S[0, 2] = -v[1] / E[2]
            S[1, 0] = -v[0] / E[0]
            S[1, 1] = 1 / E[1]
            S[1, 2] = -v[2] / E[2]
            S[2, 0] = -v[1] / E[0]
            S[2, 1] = -v[2] / E[1]
            S[2, 2] = 1 / E[2]
            S[3, 3] = 1 / G[0]
            S[4, 4] = 1 / G[1]
            S[5, 5] = 1 / G[2]

            C_tensor[i, :3, :3] = torch.inverse(S[:3, :3])
            C_tensor[i, 3, 3] = 1 / S[3, 3]
            C_tensor[i, 4, 4] = 1 / S[4, 4]
            C_tensor[i, 5, 5] = 1 / S[5, 5]

        return C_tensor

    def compute_stress(self, strain, temperature, batch_size):
        """计算正交各向异性材料的应力 (包含热应变)"""
        thermal_strain_vector = torch.zeros(batch_size, 6, dtype=torch.float32, device=self.device)
        deltaT = temperature - self.reference_temperature
        alpha = self.warp_properties['thermal_expansion']
        thermal_strain_vector[:, :3] = alpha.unsqueeze(0) * deltaT.unsqueeze(1)

        strain_vector = torch.zeros(batch_size, 6, dtype=torch.float32, device=self.device)
        strain_vector[:, 0] = strain[:, 0, 0]
        strain_vector[:, 1] = strain[:, 1, 1]
        strain_vector[:, 2] = strain[:, 2, 2]
        strain_vector[:, 3] = 2 * strain[:, 1, 2]
        strain_vector[:, 4] = 2 * strain[:, 0, 2]
        strain_vector[:, 5] = 2 * strain[:, 0, 1]

        mechanical_strain_vector = strain_vector - thermal_strain_vector
        C_tensor = self.compute_orthotropic_elasticity_matrix(batch_size)
        stress_vector = torch.bmm(C_tensor, mechanical_strain_vector.unsqueeze(2)).squeeze(2)

        return stress_vector

    def compute_physics_loss(self, inputs, outputs, norm_stats=None, iteration=0):
        """计算经纱区域的物理约束损失 (仅力学平衡方程)"""
        if norm_stats is None:
            norm_stats = self.norm_stats

        inputs.requires_grad_(True)
        outputs_recomputed = self.model(inputs)

        input_mean, input_std, output_mean, output_std = self._get_norm_stats_tensors(norm_stats)

        # 提取模型输出 (温度依然需要，用于计算热膨胀)
        T_model = outputs_recomputed[:, 0] * output_std[0] + output_mean[0]
        u_model = outputs_recomputed[:, 1] * output_std[1] + output_mean[1]
        v_model = outputs_recomputed[:, 2] * output_std[2] + output_mean[2]
        w_model = outputs_recomputed[:, 3] * output_std[3] + output_mean[3]

        batch_size = inputs.shape[0]

        # ===== 弹性力学平衡方程 =====
        # 计算位移梯度 (一阶导数)
        u_grad_normalized = torch.autograd.grad(u_model, inputs, grad_outputs=torch.ones_like(u_model), create_graph=True, retain_graph=True)[0]
        v_grad_normalized = torch.autograd.grad(v_model, inputs, grad_outputs=torch.ones_like(v_model), create_graph=True, retain_graph=True)[0]
        w_grad_normalized = torch.autograd.grad(w_model, inputs, grad_outputs=torch.ones_like(w_model), create_graph=True, retain_graph=True)[0]

        u_grad_physical = u_grad_normalized / input_std
        v_grad_physical = v_grad_normalized / input_std
        w_grad_physical = w_grad_normalized / input_std

        strain_physical = torch.zeros(batch_size, 3, 3, dtype=torch.float32, device=self.device)
        strain_physical[:, 0, 0] = u_grad_physical[:, 0]
        strain_physical[:, 1, 1] = v_grad_physical[:, 1]
        strain_physical[:, 2, 2] = w_grad_physical[:, 2]
        strain_physical[:, 0, 1] = 0.5 * (u_grad_physical[:, 1] + v_grad_physical[:, 0])
        strain_physical[:, 1, 0] = strain_physical[:, 0, 1]
        strain_physical[:, 0, 2] = 0.5 * (u_grad_physical[:, 2] + w_grad_physical[:, 0])
        strain_physical[:, 2, 0] = strain_physical[:, 0, 2]
        strain_physical[:, 1, 2] = 0.5 * (v_grad_physical[:, 2] + w_grad_physical[:, 1])
        strain_physical[:, 2, 1] = strain_physical[:, 1, 2]

        # 计算应力 (依赖于 strain 和 T_model)
        stress_vector_physical = self.compute_stress(strain_physical, T_model, batch_size)

        stress_physical = torch.zeros(batch_size, 3, 3, dtype=torch.float32, device=self.device)
        stress_physical[:, 0, 0] = stress_vector_physical[:, 0]
        stress_physical[:, 1, 1] = stress_vector_physical[:, 1]
        stress_physical[:, 2, 2] = stress_vector_physical[:, 2]
        stress_physical[:, 1, 2] = stress_vector_physical[:, 3]
        stress_physical[:, 2, 1] = stress_vector_physical[:, 3]
        stress_physical[:, 0, 2] = stress_vector_physical[:, 4]
        stress_physical[:, 2, 0] = stress_vector_physical[:, 4]
        stress_physical[:, 0, 1] = stress_vector_physical[:, 5]
        stress_physical[:, 1, 0] = stress_vector_physical[:, 5]

        # 计算应力梯度 (求二阶导)
        sigma_xx_grad_normalized = torch.autograd.grad(stress_physical[:, 0, 0], inputs, grad_outputs=torch.ones_like(stress_physical[:, 0, 0]), create_graph=True, retain_graph=True)[0]
        sigma_xx_grad_physical = sigma_xx_grad_normalized / input_std

        sigma_xy_grad_normalized = torch.autograd.grad(stress_physical[:, 0, 1], inputs, grad_outputs=torch.ones_like(stress_physical[:, 0, 1]), create_graph=True, retain_graph=True)[0]
        sigma_xy_grad_physical = sigma_xy_grad_normalized / input_std

        sigma_xz_grad_normalized = torch.autograd.grad(stress_physical[:, 0, 2], inputs, grad_outputs=torch.ones_like(stress_physical[:, 0, 2]), create_graph=True, retain_graph=True)[0]
        sigma_xz_grad_physical = sigma_xz_grad_normalized / input_std

        sigma_yy_grad_normalized = torch.autograd.grad(stress_physical[:, 1, 1], inputs, grad_outputs=torch.ones_like(stress_physical[:, 1, 1]), create_graph=True, retain_graph=True)[0]
        sigma_yy_grad_physical = sigma_yy_grad_normalized / input_std

        sigma_yz_grad_normalized = torch.autograd.grad(stress_physical[:, 1, 2], inputs, grad_outputs=torch.ones_like(stress_physical[:, 1, 2]), create_graph=True, retain_graph=True)[0]
        sigma_yz_grad_physical = sigma_yz_grad_normalized / input_std

        sigma_zz_grad_normalized = torch.autograd.grad(stress_physical[:, 2, 2], inputs, grad_outputs=torch.ones_like(stress_physical[:, 2, 2]), create_graph=True, retain_graph=True)[0]
        sigma_zz_grad_physical = sigma_zz_grad_normalized / input_std

        # 平衡方程残差
        balance_eq_x = sigma_xx_grad_physical[:, 0] + sigma_xy_grad_physical[:, 1] + sigma_xz_grad_physical[:, 2]
        balance_eq_y = sigma_xy_grad_physical[:, 0] + sigma_yy_grad_physical[:, 1] + sigma_yz_grad_physical[:, 2]
        balance_eq_z = sigma_xz_grad_physical[:, 0] + sigma_yz_grad_physical[:, 1] + sigma_zz_grad_physical[:, 2]

        balance_eq_loss = torch.mean(balance_eq_x ** 2) + torch.mean(balance_eq_y ** 2) + torch.mean(balance_eq_z ** 2)
        balance_eq_loss_x = torch.mean(balance_eq_x ** 2)
        balance_eq_loss_y = torch.mean(balance_eq_y ** 2)
        balance_eq_loss_z = torch.mean(balance_eq_z ** 2)

        return balance_eq_loss, balance_eq_loss_x, balance_eq_loss_y, balance_eq_loss_z