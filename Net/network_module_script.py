# network_module.py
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
            nn.init.xavier_uniform_(linear.weight)  # Xavier初始化权重
            nn.init.zeros_(linear.bias)  # 初始化偏置为零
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

        # 残差连接参数 - 使用字典存储需要维度变换的残差连接
        self.residual_connections = nn.ModuleDict()
        self.residual_indices = []  # 记录哪些层需要残差连接

        # 为每个隐藏层创建独立的U和V
        for i in range(len(layers) - 2):  # 不包括输入和输出层
            U_layer = nn.Linear(layers[0], layers[i + 1])  # 从输入直接映射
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
        x_input = x.clone()  # 保存原始输入用于门控计算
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


class ThermoMechanicalNet(nn.Module):

    def __init__(self, input_dim=3, hidden_layers=None, output_dim=3,
                 use_modified_mlp=True, activation=Sin):
        super(ThermoMechanicalNet, self).__init__()

        if hidden_layers is None:
            # hidden_layers = [32, 128, 128, 128, 128, 128, 32]
            # hidden_layers = [64, 64, 64, 64, 64, 64]  # t_m使用
            # hidden_layers = [64, 64, 64, 64, 64, 64, 64] # joint_t_m_dem使用
            hidden_layers = [64, 64, 64, 64]  # t使用
            # hidden_layers = [64, 64, 64, 64, 64, 64, 64, 64]  # test使用

        layers = [input_dim] + hidden_layers + [output_dim]

        if use_modified_mlp:
            self.mlp = ModifiedMLP(layers, activation=activation)
        else:
            self.mlp = MLP(layers, activation=activation)

        # 输出层归一化，帮助训练稳定性
        self.output_scale = nn.Parameter(torch.ones(output_dim))
        self.output_bias = nn.Parameter(torch.zeros(output_dim))

    def forward(self, x):
        output = self.mlp(x)
        # 应用可学习的输出缩放和偏置
        output = output * self.output_scale + self.output_bias
        return output
