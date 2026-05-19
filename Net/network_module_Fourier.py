# network_module_Fourier.py
import torch
import torch.nn as nn

class Sin(nn.Module):
    def __init__(self):
        super(Sin, self).__init__()

    def forward(self, x):
        return torch.sin(x)


class MLP(nn.Module):
    def __init__(self, layers, activation=Sin):
        super(MLP, self).__init__()
        self.layers = nn.ModuleList()
        self.activation = activation()

        # Initialize layers with Xavier initialization
        for i in range(len(layers) - 1):
            linear = nn.Linear(layers[i], layers[i + 1])
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)
            self.layers.append(linear)

    def forward(self, x):
        for i, layer in enumerate(self.layers[:-1]):
            x = layer(x)
            x = self.activation(x)
        x = self.layers[-1](x)
        return x


class ModifiedMLP(nn.Module):
    def __init__(self, layers, activation=Sin):
        super(ModifiedMLP, self).__init__()
        self.layers = nn.ModuleList()
        self.activation = activation()

        # Initialize U and V layers for each hidden layer
        self.U_layers = nn.ModuleList()
        self.V_layers = nn.ModuleList()
        self.b_U = nn.ParameterList()
        self.b_V = nn.ParameterList()

        # 残差连接参数
        self.residual_connections = nn.ModuleDict()
        self.residual_indices = []

        # 为每个隐藏层创建独立的U和V，不包括输入层
        for i in range(len(layers) - 2):
            U_layer = nn.Linear(layers[0], layers[i + 1])
            V_layer = nn.Linear(layers[0], layers[i + 1])

            nn.init.xavier_uniform_(U_layer.weight)
            nn.init.xavier_uniform_(V_layer.weight)
            nn.init.zeros_(U_layer.bias)
            nn.init.zeros_(V_layer.bias)

            self.U_layers.append(U_layer)
            self.V_layers.append(V_layer)
            self.b_U.append(nn.Parameter(torch.zeros(layers[i + 1])))
            self.b_V.append(nn.Parameter(torch.zeros(layers[i + 1])))

            # 为需要维度变换的残差连接创建线性层
            if i > 0 and layers[i] != layers[i + 1]:
                residual_key = f"residual_{i}"
                residual_layer = nn.Linear(layers[i], layers[i + 1])
                nn.init.xavier_uniform_(residual_layer.weight)
                nn.init.zeros_(residual_layer.bias)
                self.residual_connections[residual_key] = residual_layer
                self.residual_indices.append(i)

        # Initialize main layers
        for i in range(len(layers) - 1):
            linear = nn.Linear(layers[i], layers[i + 1])
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)
            self.layers.append(linear)

    def forward(self, x):
        x_input = x.clone()
        residual = x

        # Forward through main layers with modified activation
        for i, layer in enumerate(self.layers[:-1]):
            if i > 0:
                residual = x

            # 主网络前向传播
            outputs = layer(x)
            outputs = self.activation(outputs)

            # 应用门控机制
            if i < len(self.U_layers):
                U = self.activation(self.U_layers[i](x_input) + self.b_U[i])
                V = self.activation(self.V_layers[i](x_input) + self.b_V[i])
                x = torch.mul(outputs, U) + torch.mul(1 - outputs, V)
            else:
                x = outputs

            # 应用残差连接（从第二层开始）
            if i > 0:
                if i in self.residual_indices:
                    residual_key = f"residual_{i}"
                    x = x + self.residual_connections[residual_key](residual)
                elif residual.shape[1] == x.shape[1]:
                    x = x + residual

        # Final linear layer
        x = self.layers[-1](x)
        return x


class FourierFeature3D(nn.Module):
    """
    3D Fourier特征映射层
    将3D坐标映射到高维Fourier特征空间，增强高频特征学习能力
    """

    def __init__(self, in_dim=3, mapping_size=64, scale=10.0):
        super().__init__()
        self.in_dim = in_dim
        self.mapping_size = mapping_size
        self.scale = scale

        # 随机初始化频率矩阵B
        B = torch.randn(mapping_size, in_dim) * scale
        self.register_buffer("B", B)

    def forward(self, x):
        # 确保输入维度正确
        if x.shape[-1] != self.in_dim:
            raise ValueError(f"输入维度应为{self.in_dim}，但得到{x.shape[-1]}")

        # 计算Fourier特征映射
        x_proj = 2 * torch.pi * x @ self.B.T
        fourier_features = torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)
        return fourier_features


class ThermoMechanicalNetWithFourier(nn.Module):
    """
    带有Fourier Feature Embedding的热力学网络
    在输入层后添加Fourier特征映射，增强高频特征学习能力
    """

    def __init__(self, input_dim=8, hidden_layers=None, output_dim=1,
                 fourier_mapping_size=32, fourier_scale=1.0,
                 use_modified_mlp=True, activation=Sin):
        super(ThermoMechanicalNetWithFourier, self).__init__()

        if hidden_layers is None:
            hidden_layers = [32, 128, 128, 128, 128, 128, 32]
            # hidden_layers = [64, 128, 256, 128, 64]

        # Fourier特征映射层
        self.fourier_feature = FourierFeature3D(
            in_dim=3,
            mapping_size=fourier_mapping_size,
            scale=fourier_scale
        )

        # 调整MLP的输入维度：原始输入 + Fourier特征维度
        fourier_output_dim = fourier_mapping_size * 2  # sin + cos
        new_input_dim = input_dim + fourier_output_dim

        layers = [new_input_dim] + hidden_layers + [output_dim]

        if use_modified_mlp:
            self.mlp = ModifiedMLP(layers, activation=activation)
        else:
            self.mlp = MLP(layers, activation=activation)

        # 输出层归一化，帮助训练稳定性
        self.output_scale = nn.Parameter(torch.ones(output_dim))
        self.output_bias = nn.Parameter(torch.zeros(output_dim))

        # 保存配置参数
        self.fourier_mapping_size = fourier_mapping_size
        self.fourier_scale = fourier_scale

        print(f"Fourier特征网络初始化完成:")
        print(f"  输入维度: {input_dim}")
        print(f"  Fourier映射维度: {fourier_mapping_size}")
        print(f"  Fourier频率缩放: {fourier_scale}")
        print(f"  增强后输入维度: {new_input_dim}")
        print(f"  输出维度: {output_dim}")

    def forward(self, x):
        # 提取坐标部分完成FFE编码
        coords = x[:, :3]
        # 应用Fourier特征映射
        fourier_features = self.fourier_feature(coords)

        # 拼接原始输入和Fourier特征
        x_enhanced = torch.cat([x, fourier_features], dim=-1)

        # 通过MLP
        output = self.mlp(x_enhanced)

        # 应用可学习的输出缩放和偏置
        output = output * self.output_scale + self.output_bias
        return output


class ModifiedMLPWithFourier(ModifiedMLP):
    """
    在ModifiedMLP基础上集成Fourier特征
    提供更灵活的Fourier特征集成方式
    """

    def __init__(self, layers, activation=Sin, fourier_mapping_size=64, fourier_scale=10.0):
        super(ModifiedMLPWithFourier, self).__init__(layers, activation)

        # Fourier特征映射层
        self.fourier_feature = FourierFeature3D(
            in_dim=layers[0],
            mapping_size=fourier_mapping_size,
            scale=fourier_scale
        )

        # 调整第一层的输入维度
        fourier_output_dim = fourier_mapping_size * 2
        new_input_dim = layers[0] + fourier_output_dim

        # 重新初始化第一层以适应增强的输入维度
        self.layers[0] = nn.Linear(new_input_dim, layers[1])
        nn.init.xavier_uniform_(self.layers[0].weight)
        nn.init.zeros_(self.layers[0].bias)

    def forward(self, x):
        # 应用Fourier特征映射
        fourier_features = self.fourier_feature(x)

        # 拼接原始输入和Fourier特征
        x_enhanced = torch.cat([x, fourier_features], dim=-1)

        # 调用父类的forward方法
        return super().forward(x_enhanced)


class ThermoMechanicalNetFourierEnhanced(ThermoMechanicalNetWithFourier):
    """
    Fourier特征增强的热力学网络（深度集成版本）
    在MLP内部集成Fourier特征，提供更好的特征融合
    """

    def __init__(self, input_dim=3, hidden_layers=None, output_dim=3,
                 fourier_mapping_size=64, fourier_scale=10.0,
                 use_modified_mlp=True, activation=Sin):
        super(ThermoMechanicalNetFourierEnhanced, self).__init__(
            input_dim, hidden_layers, output_dim,
            fourier_mapping_size, fourier_scale,
            use_modified_mlp, activation
        )

        if use_modified_mlp:
            # 使用深度集成的ModifiedMLP
            fourier_output_dim = fourier_mapping_size * 2
            new_input_dim = input_dim + fourier_output_dim
            layers = [new_input_dim] + hidden_layers + [output_dim]

            self.mlp = ModifiedMLPWithFourier(
                layers=layers,
                activation=activation,
                fourier_mapping_size=fourier_mapping_size,
                fourier_scale=fourier_scale
            )
        else:
            # 使用普通的Fourier增强
            pass

        print(f"深度Fourier特征网络初始化完成")

