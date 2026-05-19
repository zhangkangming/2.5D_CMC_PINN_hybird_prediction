# physics_constraints.py
import torch


class WarpPhysicsConstraint:
    """经纱区域热固耦合物理约束"""

    def __init__(self, model, device=None, norm_stats=None):
        self.debug = True
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device

        # 存储模型引用
        self.model = model

        self.norm_stats = norm_stats

        # 经纱材料参数（正交各向异性）
        self.warp_properties = {
            # 热导率 (W/m·K) - 三个主方向
            'thermal_conductivity': torch.tensor([1.175, 1.175, 8.63], dtype=torch.float32),
            # 密度 (kg/m³)
            'density': torch.tensor(2500, dtype=torch.float32),
            # 比热容 (J/(kg·K))
            'specific_heat': torch.tensor(1500.0, dtype=torch.float32),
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

        self.balance_weight_history = []
        self.heat_eq_loss_history = []
        self.balance_eq_loss_history = []

        # 将参数转移到设备
        self._transfer_properties_to_device()

    def _transfer_properties_to_device(self):
        """将材料参数转移到设备"""
        for key, value in self.warp_properties.items():
            if isinstance(value, torch.Tensor):
                self.warp_properties[key] = value.to(self.device)

        if isinstance(self.reference_temperature, torch.Tensor):
            self.reference_temperature = self.reference_temperature.to(self.device)

    def _get_norm_stats_tensors(self, norm_stats):
        """获取归一化统计量的tensor形式（确保设备一致）"""
        if norm_stats is None:
            raise ValueError("归一化统计量未提供")

        # 确保所有tensor都在正确的设备上
        input_mean = torch.tensor(norm_stats['input_mean'], dtype=torch.float32, device=self.device)
        input_std = torch.tensor(norm_stats['input_std'], dtype=torch.float32, device=self.device)
        output_mean = torch.tensor(norm_stats['output_mean'], dtype=torch.float32, device=self.device)
        output_std = torch.tensor(norm_stats['output_std'], dtype=torch.float32, device=self.device)

        return input_mean, input_std, output_mean, output_std

    def compute_orthotropic_thermal_conductivity(self, batch_size):
        """计算正交各向异性热导率张量"""
        k_warp = self.warp_properties['thermal_conductivity']
        k_tensor = torch.diag(k_warp).unsqueeze(0).repeat(batch_size, 1, 1)
        return k_tensor

    def compute_orthotropic_elasticity_matrix(self, batch_size):
        """计算正交各向异性弹性矩阵"""
        E = self.warp_properties['youngs_modulus']
        v = self.warp_properties['poissons_ratio']
        G = self.warp_properties['shear_modulus']

        C_tensor = torch.zeros(batch_size, 6, 6, dtype=torch.float32, device=self.device)

        for i in range(batch_size):
            # 柔度矩阵
            S = torch.zeros(6, 6, device=self.device)

            S[0, 0] = 1 / E[0]  # 1/E1
            S[0, 1] = -v[0] / E[1]  # -ν12/E2
            S[0, 2] = -v[1] / E[2]  # -ν13/E3
            S[1, 0] = -v[0] / E[0]  # -ν21/E1
            S[1, 1] = 1 / E[1]  # 1/E2
            S[1, 2] = -v[2] / E[2]  # -ν23/E3
            S[2, 0] = -v[1] / E[0]  # -ν31/E1
            S[2, 1] = -v[2] / E[1]  # -ν32/E2
            S[2, 2] = 1 / E[2]  # 1/E3
            S[3, 3] = 1 / G[0]  # 1/G12
            S[4, 4] = 1 / G[1]  # 1/G13
            S[5, 5] = 1 / G[2]  # 1/G23

            # 弹性矩阵 = 柔度矩阵的逆
            C_tensor[i, :3, :3] = torch.inverse(S[:3, :3])
            C_tensor[i, 3, 3] = 1 / S[3, 3]
            C_tensor[i, 4, 4] = 1 / S[4, 4]
            C_tensor[i, 5, 5] = 1 / S[5, 5]

        return C_tensor

    def compute_stress(self, strain, temperature, batch_size):
        """计算正交各向异性材料的应力"""
        # 热应变 (各向同性热膨胀假设)
        thermal_strain_vector = torch.zeros(batch_size, 6, dtype=torch.float32, device=self.device)
        deltaT = temperature - self.reference_temperature

        alpha = self.warp_properties['thermal_expansion']
        thermal_strain_vector[:, :3] = alpha.unsqueeze(0) * deltaT.unsqueeze(1)

        # 将应变张量转换为Voigt记号
        strain_vector = torch.zeros(batch_size, 6, dtype=torch.float32, device=self.device)
        strain_vector[:, 0] = strain[:, 0, 0]  # ε_xx
        strain_vector[:, 1] = strain[:, 1, 1]  # ε_yy
        strain_vector[:, 2] = strain[:, 2, 2]  # ε_zz
        strain_vector[:, 3] = 2 * strain[:, 1, 2]  # γ_yz = 2ε_yz
        strain_vector[:, 4] = 2 * strain[:, 0, 2]  # γ_xz = 2ε_xz
        strain_vector[:, 5] = 2 * strain[:, 0, 1]  # γ_xy = 2ε_xy

        # 机械应变
        mechanical_strain_vector = strain_vector - thermal_strain_vector

        # 获取弹性矩阵
        C_tensor = self.compute_orthotropic_elasticity_matrix(batch_size)

        # 计算应力 (σ = C : ε_mechanical)
        stress_vector = torch.bmm(C_tensor, mechanical_strain_vector.unsqueeze(2)).squeeze(2)

        return stress_vector

    def compute_physics_loss(self, inputs, outputs, norm_stats=None, iteration=0):
        """计算经纱区域的物理约束损失"""

        if norm_stats is None:
            if self.norm_stats is None:
                raise ValueError("归一化统计量未提供")
            norm_stats = self.norm_stats

        # === 添加归一化统计量检查 ===
        # print("\n=== 归一化统计量检查 ===")
        # print(f"输入均值: {norm_stats['input_mean']}")
        # print(f"输入标准差: {norm_stats['input_std']}")
        # print(f"输出均值: {norm_stats['output_mean']}")
        # print(f"输出标准差: {norm_stats['output_std']}")
        #
        # # 检查输入输出范围
        # print(f"模型输入范围: [{inputs.min():.6f}, {inputs.max():.6f}]")
        # print(f"模型输出范围: [{outputs.min():.6f}, {outputs.max():.6f}]")

        # 确保输入需要梯度
        inputs.requires_grad_(True)

        # 重新通过模型计算输出，确保计算图连接
        outputs_recomputed = self.model(inputs)  # 使用模型重新计算

        # 获取归一化统计量
        input_mean, input_std, output_mean, output_std = self._get_norm_stats_tensors(norm_stats)

        # 反归一化坐标（保持计算图）
        # inputs = inputs * input_std + input_mean

        # 使用重新计算的输出进行反归一化
        T_model = outputs_recomputed[:, 0] * output_std[0] + output_mean[0]
        u_model = outputs_recomputed[:, 1] * output_std[1] + output_mean[1]
        v_model = outputs_recomputed[:, 2] * output_std[2] + output_mean[2]
        w_model = outputs_recomputed[:, 3] * output_std[3] + output_mean[3]

        batch_size = inputs.shape[0]

        # ===== 热传导方程（修改为直接拉普拉斯算子计算） =====
        # 计算温度一阶导数（归一化尺度）
        T_grad_normalized = torch.autograd.grad(
            T_model, inputs,
            grad_outputs=torch.ones_like(T_model),
            create_graph=True,
            retain_graph=True
        )[0]

        # 计算温度二阶导数（归一化尺度）
        T_xx_grad_normalized = torch.autograd.grad(
            T_grad_normalized[:, 0], inputs,
            grad_outputs=torch.ones_like(T_grad_normalized[:, 0]),
            create_graph=True,
            retain_graph=True
        )[0]

        T_yy_grad_normalized = torch.autograd.grad(
            T_grad_normalized[:, 1], inputs,
            grad_outputs=torch.ones_like(T_grad_normalized[:, 1]),
            create_graph=True,
            retain_graph=True
        )[0]

        T_zz_grad_normalized = torch.autograd.grad(
            T_grad_normalized[:, 2], inputs,
            grad_outputs=torch.ones_like(T_grad_normalized[:, 2]),
            create_graph=True,
            retain_graph=True
        )[0]

        # 转换到物理尺度：∂²T/∂x²_physical = (∂²T/∂x²_normalized) × (output_std_T / input_std_x²)
        T_xx_physical = T_xx_grad_normalized / (input_std ** 2)
        T_yy_physical = T_yy_grad_normalized / (input_std ** 2)
        T_zz_physical = T_zz_grad_normalized / (input_std ** 2)

        # 获取热导率张量（已经是国际单位制W/m·K）
        k_tensor = self.compute_orthotropic_thermal_conductivity(batch_size)
        k_xx = k_tensor[:, 0, 0]
        k_yy = k_tensor[:, 1, 1]
        k_zz = k_tensor[:, 2, 2]

        # 稳态热传导方程残差: k_xx * ∂²T/∂x² + k_yy * ∂²T/∂y² + k_zz * ∂²T/∂z² = 0
        heat_eq_residual = k_xx * T_xx_physical[:, 0] + k_yy * T_yy_physical[:, 1] + k_zz * T_zz_physical[:, 2]
        heat_eq_loss = torch.mean(heat_eq_residual ** 2)

        total_heat_loss = heat_eq_loss

        # ===== 弹性力学平衡方程 =====
        # 计算位移梯度
        u_grad_normalized = torch.autograd.grad(
            u_model, inputs,
            grad_outputs=torch.ones_like(u_model),
            create_graph=True,
            retain_graph=True
        )[0]

        v_grad_normalized = torch.autograd.grad(
            v_model, inputs,
            grad_outputs=torch.ones_like(v_model),
            create_graph=True,
            retain_graph=True
        )[0]

        w_grad_normalized = torch.autograd.grad(
            w_model, inputs,
            grad_outputs=torch.ones_like(w_model),
            create_graph=True,
            retain_graph=True
        )[0]

        # 转换到物理尺度：∂u/∂x_physical = (∂u/∂x_normalized) × (output_std_u / input_std_x)
        u_grad_physical = u_grad_normalized / input_std
        v_grad_physical = v_grad_normalized / input_std
        w_grad_physical = w_grad_normalized / input_std

        del u_grad_normalized, v_grad_normalized, w_grad_normalized
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 应变计算（物理尺度）
        strain_physical = torch.zeros(batch_size, 3, 3, dtype=torch.float32, device=self.device)
        strain_physical[:, 0, 0] = u_grad_physical[:, 0]  # ε_xx = ∂u/∂x
        strain_physical[:, 1, 1] = v_grad_physical[:, 1]  # ε_yy = ∂v/∂y
        strain_physical[:, 2, 2] = w_grad_physical[:, 2]  # ε_zz = ∂w/∂z
        strain_physical[:, 0, 1] = 0.5 * (u_grad_physical[:, 1] + v_grad_physical[:, 0])  # ε_xy
        strain_physical[:, 1, 0] = strain_physical[:, 0, 1]  # 对称
        strain_physical[:, 0, 2] = 0.5 * (u_grad_physical[:, 2] + w_grad_physical[:, 0])  # ε_xz
        strain_physical[:, 2, 0] = strain_physical[:, 0, 2]  # 对称
        strain_physical[:, 1, 2] = 0.5 * (v_grad_physical[:, 2] + w_grad_physical[:, 1])  # ε_yz
        strain_physical[:, 2, 1] = strain_physical[:, 1, 2]  # 对称

        # 计算应力（使用正交各向异性本构关系，物理尺度）
        stress_vector_physical = self.compute_stress(strain_physical, T_model, batch_size)

        # 将应力向量转换为张量形式
        stress_physical = torch.zeros(batch_size, 3, 3, dtype=torch.float32, device=self.device)
        stress_physical[:, 0, 0] = stress_vector_physical[:, 0]  # σ_xx
        stress_physical[:, 1, 1] = stress_vector_physical[:, 1]  # σ_yy
        stress_physical[:, 2, 2] = stress_vector_physical[:, 2]  # σ_zz
        stress_physical[:, 1, 2] = stress_vector_physical[:, 3]  # σ_yz
        stress_physical[:, 2, 1] = stress_vector_physical[:, 3]  # 对称
        stress_physical[:, 0, 2] = stress_vector_physical[:, 4]  # σ_xz
        stress_physical[:, 2, 0] = stress_vector_physical[:, 4]  # 对称
        stress_physical[:, 0, 1] = stress_vector_physical[:, 5]  # σ_xy
        stress_physical[:, 1, 0] = stress_vector_physical[:, 5]  # 对称

        # 释放中间变量
        del u_grad_physical, v_grad_physical, w_grad_physical, strain_physical
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 计算应力梯度（归一化尺度）
        sigma_xx_grad_normalized = torch.autograd.grad(
            stress_physical[:, 0, 0], inputs,
            grad_outputs=torch.ones_like(stress_physical[:, 0, 0]),
            create_graph=True,
            retain_graph=True
        )[0]

        # 转换到物理尺度：∂σ/∂x_physical = (∂σ/∂x_normalized) × (1 / input_std_x)
        # 注意：应力σ已经是物理尺度，所以只需要转换坐标导数
        sigma_xx_grad_physical = sigma_xx_grad_normalized / input_std

        sigma_xy_grad_normalized = torch.autograd.grad(
            stress_physical[:, 0, 1], inputs,
            grad_outputs=torch.ones_like(stress_physical[:, 0, 1]),
            create_graph=True,
            retain_graph=True
        )[0]

        sigma_xy_grad_physical = sigma_xy_grad_normalized / input_std
        sigma_xz_grad_normalized = torch.autograd.grad(
            stress_physical[:, 0, 2], inputs,
            grad_outputs=torch.ones_like(stress_physical[:, 0, 2]),
            create_graph=True,
            retain_graph=True
        )[0]

        sigma_xz_grad_physical = sigma_xz_grad_normalized / input_std

        sigma_yy_grad_normalized = torch.autograd.grad(
            stress_physical[:, 1, 1], inputs,
            grad_outputs=torch.ones_like(stress_physical[:, 1, 1]),
            create_graph=True,
            retain_graph=True
        )[0]
        sigma_yy_grad_physical = sigma_yy_grad_normalized / input_std

        sigma_yz_grad_normalized = torch.autograd.grad(
            stress_physical[:, 1, 2], inputs,
            grad_outputs=torch.ones_like(stress_physical[:, 1, 2]),
            create_graph=True,
            retain_graph=True
        )[0]

        sigma_yz_grad_physical = sigma_yz_grad_normalized / input_std

        sigma_zz_grad_normalized = torch.autograd.grad(
            stress_physical[:, 2, 2], inputs,
            grad_outputs=torch.ones_like(stress_physical[:, 2, 2]),
            create_graph=True,
            retain_graph=True
        )[0]

        sigma_zz_grad_physical = sigma_zz_grad_normalized / input_std

        # 释放中间变量
        del stress_physical, sigma_xx_grad_normalized, sigma_xy_grad_normalized, sigma_xz_grad_normalized
        del sigma_yy_grad_normalized, sigma_yz_grad_normalized, sigma_zz_grad_normalized
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 平衡方程残差 (无体积力情况)
        balance_eq_x = sigma_xx_grad_physical[:, 0] + sigma_xy_grad_physical[:, 1] + sigma_xz_grad_physical[:, 2]
        # ∂σ_xx/∂x + ∂σ_xy/∂y + ∂σ_xz/∂z = 0
        balance_eq_y = sigma_xy_grad_physical[:, 0] + sigma_yy_grad_physical[:, 1] + sigma_yz_grad_physical[:, 2]
        # ∂σ_xy/∂x + ∂σ_yy/∂y + ∂σ_yz/∂z = 0
        balance_eq_z = sigma_xz_grad_physical[:, 0] + sigma_yz_grad_physical[:, 1] + sigma_zz_grad_physical[:, 2]
        # ∂σ_xz/∂x + ∂σ_yz/∂y + ∂σ_zz/∂z = 0

        balance_eq_loss = torch.mean(balance_eq_x ** 2) + torch.mean(balance_eq_y ** 2) + torch.mean(balance_eq_z ** 2)

        balance_eq_loss_x = torch.mean(balance_eq_x ** 2)
        balance_eq_loss_y = torch.mean(balance_eq_y ** 2)
        balance_eq_loss_z = torch.mean(balance_eq_z ** 2)

        # 释放中间变量
        del sigma_xx_grad_physical, sigma_xy_grad_physical, sigma_xz_grad_physical
        del sigma_yy_grad_physical, sigma_yz_grad_physical, sigma_zz_grad_physical
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return total_heat_loss, balance_eq_loss, balance_eq_loss_x, balance_eq_loss_y, balance_eq_loss_z
