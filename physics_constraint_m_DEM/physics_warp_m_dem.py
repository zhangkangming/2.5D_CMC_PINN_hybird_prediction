# physics_constraints.py
import torch

class WarpPhysicsConstraint:
    """经纱区域固体力学物理约束（修改为深度能量法 DEM，基于最小势能原理）"""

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
            'density': torch.tensor(2500, dtype=torch.float32),
            'youngs_modulus': torch.tensor([130e3, 130e3, 260e3], dtype=torch.float32),
            'thermal_expansion': torch.tensor([4.5e-6, 4.5e-6, 3.2e-6], dtype=torch.float32),
            'poissons_ratio': torch.tensor([0.25, 0.18, 0.18], dtype=torch.float32),
            'shear_modulus': torch.tensor([50e3, 80e3, 80e3], dtype=torch.float32)
        }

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
        if norm_stats is None:
            raise ValueError("归一化统计量未提供")
        input_mean = torch.tensor(norm_stats['input_mean'], dtype=torch.float32, device=self.device)
        input_std = torch.tensor(norm_stats['input_std'], dtype=torch.float32, device=self.device)
        output_mean = torch.tensor(norm_stats['output_mean'], dtype=torch.float32, device=self.device)
        output_std = torch.tensor(norm_stats['output_std'], dtype=torch.float32, device=self.device)
        return input_mean, input_std, output_mean, output_std

    def compute_orthotropic_elasticity_matrix(self, batch_size):
        """计算正交各向异性弹性矩阵 C"""
        E = self.warp_properties['youngs_modulus']
        v = self.warp_properties['poissons_ratio']
        G = self.warp_properties['shear_modulus']

        C_tensor = torch.zeros(batch_size, 6, 6, dtype=torch.float32, device=self.device)

        # 仅计算一次 S 矩阵即可，避免在循环中重复计算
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

        C_base = torch.zeros(6, 6, device=self.device)
        C_base[:3, :3] = torch.inverse(S[:3, :3])
        C_base[3, 3] = 1 / S[3, 3]
        C_base[4, 4] = 1 / S[4, 4]
        C_base[5, 5] = 1 / S[5, 5]

        # 利用广播机制加速，移除 for 循环
        C_tensor = C_base.unsqueeze(0).expand(batch_size, 6, 6)
        return C_tensor

    def compute_stress_and_mechanical_strain(self, strain, temperature, batch_size):
        """同时返回应力向量和纯机械应变向量，用于计算能量"""
        thermal_strain_vector = torch.zeros(batch_size, 6, dtype=torch.float32, device=self.device)
        deltaT = temperature - self.reference_temperature
        alpha = self.warp_properties['thermal_expansion']
        thermal_strain_vector[:, :3] = alpha.unsqueeze(0) * deltaT.unsqueeze(1)

        strain_vector = torch.zeros(batch_size, 6, dtype=torch.float32, device=self.device)
        strain_vector[:, 0] = strain[:, 0, 0]
        strain_vector[:, 1] = strain[:, 1, 1]
        strain_vector[:, 2] = strain[:, 2, 2]
        # 注意：工程剪应变
        strain_vector[:, 3] = 2 * strain[:, 1, 2]
        strain_vector[:, 4] = 2 * strain[:, 0, 2]
        strain_vector[:, 5] = 2 * strain[:, 0, 1]

        mechanical_strain_vector = strain_vector - thermal_strain_vector
        C_tensor = self.compute_orthotropic_elasticity_matrix(batch_size)
        stress_vector = torch.bmm(C_tensor, mechanical_strain_vector.unsqueeze(2)).squeeze(2)

        return stress_vector, mechanical_strain_vector

    def compute_physics_loss(self, inputs, outputs, norm_stats=None, iteration=0):
        """能量法 (DEM)：计算系统的应变能密度，摒弃二阶导数"""
        if norm_stats is None:
            norm_stats = self.norm_stats

        inputs.requires_grad_(True)
        outputs_recomputed = self.model(inputs)

        input_mean, input_std, output_mean, output_std = self._get_norm_stats_tensors(norm_stats)

        # 提取模型输出并反归一化
        T_model = outputs_recomputed[:, 0] * output_std[0] + output_mean[0]
        u_model = outputs_recomputed[:, 1] * output_std[1] + output_mean[1]
        v_model = outputs_recomputed[:, 2] * output_std[2] + output_mean[2]
        w_model = outputs_recomputed[:, 3] * output_std[3] + output_mean[3]

        batch_size = inputs.shape[0]

        # ===== 1. 计算位移的一阶导数 (应变) =====
        # 能量法只需要保留一阶计算图，无需 retain_graph
        u_grad_normalized = torch.autograd.grad(u_model, inputs, grad_outputs=torch.ones_like(u_model), create_graph=True)[0]
        v_grad_normalized = torch.autograd.grad(v_model, inputs, grad_outputs=torch.ones_like(v_model), create_graph=True)[0]
        w_grad_normalized = torch.autograd.grad(w_model, inputs, grad_outputs=torch.ones_like(w_model), create_graph=True)[0]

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

        # ===== 2. 获取物理应力和机械应变 =====
        stress_vector_physical, mech_strain_vector = self.compute_stress_and_mechanical_strain(strain_physical, T_model, batch_size)

        # ===== 3.计算应变能密度 (Strain Energy Density, SED) =====
        # 势能原理：真实的位移场会使系统的总应变能达到极小值
        # SED = 1/2 * (sigma_xx*eps_xx + sigma_yy*eps_yy + ... + tau_xy*gamma_xy)
        # torch.sum(..., dim=1) 实现点积
        strain_energy_density = 0.5 * torch.sum(stress_vector_physical * mech_strain_vector, dim=1)

        energy_density_scaled = strain_energy_density

        return energy_density_scaled
