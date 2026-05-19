import torch


class MatrixPhysicsConstraints:
    """基体区域热传导物理约束（基于热力耦合代码优化）"""

    def __init__(self, model, device=None, norm_stats=None):
        self.debug = True
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device

        # 存储模型引用
        self.model = model

        self.norm_stats = norm_stats

        # 基体材料参数（各向同性）- 只保留热传导相关参数，使用国际单位制
        self.matrix_properties = {
            # 热导率 (W/m·K) - 各向同性，三个方向相同
            'thermal_conductivity': torch.tensor([4.25, 4.25, 4.25], dtype=torch.float32),
            # 密度 (kg/m³) - 假设与经纱相同
            'density': torch.tensor(2500, dtype=torch.float32),
            # 比热容 (J/(kg·K)) - 假设与经纱相同
            'specific_heat': torch.tensor(1500.0, dtype=torch.float32)
        }

        # 参考温度
        self.reference_temperature = torch.tensor(293.15, dtype=torch.float32)

        self.heat_eq_loss_history = []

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

    def compute_physics_loss(self, inputs, outputs, norm_stats=None, iteration=0):
        """计算基体区域的物理约束损失（只包含热传导方程）"""

        if norm_stats is None:
            if self.norm_stats is None:
                raise ValueError("归一化统计量未提供")
            norm_stats = self.norm_stats

        # 确保输入需要梯度
        inputs.requires_grad_(True)

        # 重新通过模型计算输出，确保计算图连接
        outputs_recomputed = self.model(inputs)  # 使用模型重新计算

        # 获取归一化统计量
        input_mean, input_std, output_mean, output_std = self._get_norm_stats_tensors(norm_stats)

        # 使用重新计算的输出进行反归一化
        T_model = outputs_recomputed[:, 0] * output_std[0] + output_mean[0]
        # 只保留温度场，移除位移场
        batch_size = inputs.shape[0]

        # ===== 热传导方程（使用热流密度散度，避免二阶导数） =====
        # 计算温度梯度（归一化尺度）
        T_grad_normalized = torch.autograd.grad(
            T_model, inputs,
            grad_outputs=torch.ones_like(T_model),
            create_graph=True,
            retain_graph=True
        )[0]

        # 转换到物理尺度：∂T/∂x_physical = (∂T/∂x_normalized) × (output_std_T / input_std_x)
        T_grad_physical = T_grad_normalized * (output_std[0] / input_std)
        T_x_physical, T_y_physical, T_z_physical = T_grad_physical[:, 0], T_grad_physical[:, 1], T_grad_physical[:, 2]

        # 获取热导率张量（各向同性）
        k_tensor = self.compute_isotropic_thermal_conductivity(batch_size)

        # 计算热流密度 q = -k·∇T（物理尺度）
        grad_T_physical = torch.stack([T_x_physical, T_y_physical, T_z_physical], dim=1)
        heat_flux = -torch.bmm(k_tensor, grad_T_physical.unsqueeze(2)).squeeze(2)

        # 释放不再需要的变量
        del T_grad_normalized, T_grad_physical, grad_T_physical
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 计算热流密度的散度（归一化尺度）
        qx_grad_normalized = torch.autograd.grad(
            heat_flux[:, 0], inputs,
            grad_outputs=torch.ones_like(heat_flux[:, 0]),
            create_graph=True,
            retain_graph=True
        )[0]

        qy_grad_normalized = torch.autograd.grad(
            heat_flux[:, 1], inputs,
            grad_outputs=torch.ones_like(heat_flux[:, 1]),
            create_graph=True,
            retain_graph=True
        )[0]

        qz_grad_normalized = torch.autograd.grad(
            heat_flux[:, 2], inputs,
            grad_outputs=torch.ones_like(heat_flux[:, 2]),
            create_graph=True,
            retain_graph=True
        )[0]

        # 散度计算：∇·q = ∂qx/∂x + ∂qy/∂y + ∂qz/∂z
        # 转换到物理尺度：∂q/∂x_physical = (∂q/∂x_normalized) × (1 / input_std_x)
        # 注意：热流密度q已经是物理尺度，所以只需要转换坐标导数
        qx_grad_physical = qx_grad_normalized / input_std
        qy_grad_physical = qy_grad_normalized / input_std
        qz_grad_physical = qz_grad_normalized / input_std

        div_q_physics = qx_grad_physical[:, 0] + qy_grad_physical[:, 1] + qz_grad_physical[:, 2]

        # 释放中间变量
        del qx_grad_normalized, qy_grad_normalized, qz_grad_normalized
        del qx_grad_physical, qy_grad_physical, qz_grad_physical
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 稳态热传导方程残差: ∇·(k∇T) = ∇·q = 0
        heat_eq_residual = div_q_physics
        matrix_heat_eq_loss = torch.mean(heat_eq_residual ** 2)

        return matrix_heat_eq_loss