import torch


class MatrixPhysicsConstraint:
    def __init__(self, model, device=None, norm_stats=None):
        self.debug = True
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device

        # 存储模型引用
        self.model = model

        self.norm_stats = norm_stats

        # 基体材料参数（各向同性）
        # 弹性模量 E = 350e3 MPa
        E = 350e3
        # 泊松比 ν = 0.18
        nu = 0.18
        # 剪切模量 G = E / (2*(1+ν))
        G = E / (2 * (1 + nu))

        self.matrix_properties = {
            # 热导率 (W/m·K) - 各向同性，三个方向相同
            'thermal_conductivity': torch.tensor([4.25, 4.25, 4.25], dtype=torch.float32),
            # 密度 (kg/m³) - 假设与经纱相同
            'density': torch.tensor(2500, dtype=torch.float32),
            # 比热容 (J/(kg·K)) - 假设与经纱相同
            'specific_heat': torch.tensor(1500.0, dtype=torch.float32),
            # 弹性模量 (MPa) - 各向同性
            'youngs_modulus': torch.tensor([E, E, E], dtype=torch.float32),
            # 泊松比 - 各向同性
            'poissons_ratio': torch.tensor([nu, nu, nu], dtype=torch.float32),
            # 剪切模量 (MPa) - 各向同性
            'shear_modulus': torch.tensor([G, G, G], dtype=torch.float32),
            # 热膨胀系数 (1/K) - 假设各向同性
            'thermal_expansion': torch.tensor([4.5e-6, 4.5e-6, 4.5e-6], dtype=torch.float32)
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
        for key, value in self.matrix_properties.items():
            if isinstance(value, torch.Tensor):
                self.matrix_properties[key] = value.to(self.device)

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

    def compute_isotropic_thermal_conductivity(self, batch_size):
        """计算各向同性热导率张量"""
        k_matrix = self.matrix_properties['thermal_conductivity']
        k_tensor = torch.diag(k_matrix).unsqueeze(0).repeat(batch_size, 1, 1)
        return k_tensor

    def compute_isotropic_elasticity_matrix(self, batch_size):
        """计算各向同性弹性矩阵"""
        E = self.matrix_properties['youngs_modulus'][0]  # 各向同性，取第一个值
        nu = self.matrix_properties['poissons_ratio'][0]  # 各向同性，取第一个值

        # 拉梅常数
        lamda = (E * nu) / ((1 + nu) * (1 - 2 * nu))
        mu = E / (2 * (1 + nu))

        C_tensor = torch.zeros(batch_size, 6, 6, dtype=torch.float32, device=self.device)

        for i in range(batch_size):
            C = torch.zeros(6, 6, device=self.device)

            # 各向同性弹性矩阵
            C[0, 0] = lamda + 2 * mu  # C11
            C[1, 1] = lamda + 2 * mu  # C22
            C[2, 2] = lamda + 2 * mu  # C33
            C[0, 1] = lamda  # C12
            C[0, 2] = lamda  # C13
            C[1, 2] = lamda  # C23
            C[1, 0] = lamda  # C21
            C[2, 0] = lamda  # C31
            C[2, 1] = lamda  # C32
            C[3, 3] = mu  # C44
            C[4, 4] = mu  # C55
            C[5, 5] = mu  # C66

            C_tensor[i] = C

        return C_tensor

    def compute_stress(self, strain, temperature, batch_size):
        """计算各向同性材料的应力"""
        # 热应变 (各向同性热膨胀)
        thermal_strain_vector = torch.zeros(batch_size, 6, dtype=torch.float32, device=self.device)
        deltaT = temperature - self.reference_temperature

        alpha = self.matrix_properties['thermal_expansion'][0]  # 各向同性，取第一个值
        thermal_strain_vector[:, :3] = alpha * deltaT.unsqueeze(1)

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
        C_tensor = self.compute_isotropic_elasticity_matrix(batch_size)

        # 计算应力 (σ = C : ε_mechanical)
        stress_vector = torch.bmm(C_tensor, mechanical_strain_vector.unsqueeze(2)).squeeze(2)

        return stress_vector

    def compute_physics_loss(self, inputs, outputs, norm_stats=None, iteration=0):

        if norm_stats is None:
            if self.norm_stats is None:
                raise ValueError("归一化统计量未提供")
            norm_stats = self.norm_stats

        # 确保输入需要梯度
        inputs.requires_grad_(True)

        # 重新通过模型计算输出，确保计算图连接
        outputs_recomputed = self.model(inputs)

        # 获取归一化统计量
        input_mean, input_std, output_mean, output_std = self._get_norm_stats_tensors(norm_stats)

        # 反归一化物理量
        T_model = outputs_recomputed[:, 0] * output_std[0] + output_mean[0]
        u_model = outputs_recomputed[:, 1] * output_std[1] + output_mean[1]
        v_model = outputs_recomputed[:, 2] * output_std[2] + output_mean[2]
        w_model = outputs_recomputed[:, 3] * output_std[3] + output_mean[3]

        batch_size = inputs.shape[0]

        T_grad_normalized = torch.autograd.grad(T_model, inputs, grad_outputs=torch.ones_like(T_model), create_graph=True)[0]
        u_grad_normalized = torch.autograd.grad(u_model, inputs, grad_outputs=torch.ones_like(u_model), create_graph=True)[0]
        v_grad_normalized = torch.autograd.grad(v_model, inputs, grad_outputs=torch.ones_like(v_model), create_graph=True)[0]
        w_grad_normalized = torch.autograd.grad(w_model, inputs, grad_outputs=torch.ones_like(w_model), create_graph=True)[0]

        # 转换到物理尺度
        T_grad_physical = T_grad_normalized / input_std
        u_grad_physical = u_grad_normalized / input_std
        v_grad_physical = v_grad_normalized / input_std
        w_grad_physical = w_grad_normalized / input_std

        # ====================================================================
        # 1. 热传导能量泛函 (Thermal Dissipation Functional)
        # ====================================================================
        k_tensor = self.compute_isotropic_thermal_conductivity(batch_size)
        k_xx = k_tensor[:, 0, 0]
        k_yy = k_tensor[:, 1, 1]
        k_zz = k_tensor[:, 2, 2]

        # J_T = 0.5 * (k_x * Tx^2 + k_y * Ty^2 + k_z * Tz^2)
        thermal_energy_density = 0.5 * (
            k_xx * (T_grad_physical[:, 0] ** 2) +
            k_yy * (T_grad_physical[:, 1] ** 2) +
            k_zz * (T_grad_physical[:, 2] ** 2)
        )
        heat_energy_loss = torch.mean(thermal_energy_density)

        # ====================================================================
        # 2. 固体力学最小势能泛函 (Minimum Potential Energy)
        # ====================================================================
        # 组装全应变向量 (Voigt notation)
        strain_vector = torch.zeros(batch_size, 6, dtype=torch.float32, device=self.device)
        strain_vector[:, 0] = u_grad_physical[:, 0]  # ε_xx
        strain_vector[:, 1] = v_grad_physical[:, 1]  # ε_yy
        strain_vector[:, 2] = w_grad_physical[:, 2]  # ε_zz
        strain_vector[:, 3] = v_grad_physical[:, 2] + w_grad_physical[:, 1]  # γ_yz
        strain_vector[:, 4] = u_grad_physical[:, 2] + w_grad_physical[:, 0]  # γ_xz
        strain_vector[:, 5] = u_grad_physical[:, 1] + v_grad_physical[:, 0]  # γ_xy

        # 计算热应变向量
        thermal_strain_vector = torch.zeros(batch_size, 6, dtype=torch.float32, device=self.device)
        deltaT = T_model - self.reference_temperature
        alpha = self.matrix_properties['thermal_expansion']
        thermal_strain_vector[:, :3] = alpha.unsqueeze(0) * deltaT.unsqueeze(1)

        # 计算机械应变 (用于计算应力与弹性应变能)
        mechanical_strain_vector = strain_vector - thermal_strain_vector

        # 获取弹性矩阵并计算应力
        C_tensor = self.compute_isotropic_elasticity_matrix(batch_size)
        stress_vector = torch.bmm(C_tensor, mechanical_strain_vector.unsqueeze(2)).squeeze(2)

        # 计算应变能密度 U = 0.5 * σ^T * ε_mech
        # 等价于 0.5 * sum(stress * mechanical_strain) 在 Voigt 记号下
        strain_energy_density = 0.5 * torch.sum(stress_vector * mechanical_strain_vector, dim=1)
        mech_energy_loss = torch.mean(strain_energy_density)

        # ====================================================================
        # 返回值调整 (为了兼容你 Trainer 之前接收 5 个返回值的解包逻辑，后三个补 0)
        # ====================================================================
        return heat_energy_loss, mech_energy_loss, 0.0, 0.0, 0.0
