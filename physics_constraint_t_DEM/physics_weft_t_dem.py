import torch


class WeftPhysicsConstraints:
    """纬纱区域热传导物理约束"""

    def __init__(self, model, device=None, norm_stats=None):
        self.debug = True
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device

        # 存储模型引用
        self.model = model

        self.norm_stats = norm_stats

        # 纬纱材料参数（正交各向异性）- 只保留热传导相关参数
        self.weft_properties = {
            # 热导率 (W/m·K) - 三个主方向（更新为国际单位制）
            'thermal_conductivity': torch.tensor([1.175, 8.63, 1.175], dtype=torch.float32),
            # 密度 (kg/m³)
            'density': torch.tensor(2500, dtype=torch.float32),
            # 比热容 (J/(kg·K))
            'specific_heat': torch.tensor(1500.0, dtype=torch.float32)
        }

        # 参考温度
        self.reference_temperature = torch.tensor(293.15, dtype=torch.float32)

        self.heat_eq_loss_history = []

        # 将参数转移到设备
        self._transfer_properties_to_device()

    def _transfer_properties_to_device(self):
        """将材料参数转移到设备"""
        for key, value in self.weft_properties.items():
            if isinstance(value, torch.Tensor):
                self.weft_properties[key] = value.to(self.device)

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
        k_weft = self.weft_properties['thermal_conductivity']
        k_tensor = torch.diag(k_weft).unsqueeze(0).repeat(batch_size, 1, 1)
        return k_tensor

    def compute_physics_loss(self, inputs, outputs, norm_stats=None, iteration=0):
        """计算经纱区域的物理约束损失（基于热耗散泛函/最小势能原理）"""
        if norm_stats is None:
            if self.norm_stats is None:
                raise ValueError("归一化统计量未提供")
            norm_stats = self.norm_stats

        # 确保输入需要梯度
        inputs.requires_grad_(True)
        outputs_recomputed = self.model(inputs)

        # 获取归一化统计量
        input_mean, input_std, output_mean, output_std = self._get_norm_stats_tensors(norm_stats)

        # 反归一化温度场
        T_model = outputs_recomputed[:, 0] * output_std[0] + output_mean[0]
        batch_size = inputs.shape[0]

        # ===== 1. 计算温度的一阶导数 (温度梯度 ∇T) =====
        # 能量法只需一阶导数，极大地节省显存和计算时间
        T_grad_normalized = torch.autograd.grad(
            T_model, inputs,
            grad_outputs=torch.ones_like(T_model),
            create_graph=True,  # 必须为True，因为要用它计算Loss进行反向传播
            retain_graph=True  # 只有一个导数，不需要保留图，释放显存
        )[0]

        # 转换到物理尺度
        T_grad_physical = T_grad_normalized / input_std

        spatial_grad_T = T_grad_physical[:, :3]  # 提取 [batch_size, 3]
        grad_T_unsqueezed = spatial_grad_T.unsqueeze(2)  # 完美变成 [batch_size, 3, 1]

        # ===== 2. 获取正交各向异性热导率张量 k =====
        # [batch_size, 3, 3]
        k_tensor = self.compute_orthotropic_thermal_conductivity(batch_size)

        # ===== 3. 计算热势能密度 (Thermal Potential Energy Density) =====
        # 计算 k * ∇T
        k_grad_T = torch.bmm(k_tensor, grad_T_unsqueezed)  # [batch_size, 3, 1]

        # 计算 1/2 * (∇T^T * k * ∇T)
        # 这里的矩阵乘法计算出了每个数据点的局部热势能
        thermal_energy_density = 0.5 * torch.bmm(grad_T_unsqueezed.transpose(1, 2), k_grad_T).squeeze(2).squeeze(1)

        # ===== 4. 计算泛函积分（以平均值代替） =====
        # 势能原理：真实的温度场会使总的热势能达到极小值。
        # 注意：这里千万不要加平方！网络会通过反向传播自动寻找使这个能量最低的权重。
        warp_heat_eq_loss = torch.mean(thermal_energy_density)

        return warp_heat_eq_loss