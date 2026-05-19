import torch
import torch.nn as nn


class Sin(nn.Module):
    def __init__(self):
        super(Sin, self).__init__()

    def forward(self, x):
        return torch.sin(x)

class FeatureAttention(nn.Module):
    """
    针对 1D 隐层特征的通道注意力机制
    """

    def __init__(self, channel, reduction=4):
        super(FeatureAttention, self).__init__()
        # 瓶颈结构：先降维再升维，减少参数量的同时提取通道间的相关性
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()  # 输出 0 到 1 之间的注意力权重
        )

    def forward(self, x):
        # x shape: [batch_size, hidden_dim]
        # 计算每个通道的权重
        attention_weights = self.fc(x)
        # 将权重与原始特征逐元素相乘 (放大重要特征，抑制无用特征)
        return x * attention_weights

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


class AttentionModifiedMLP(nn.Module):
    """
    结合了 U/V 门控机制与通道注意力的增强型 MLP
    """

    def __init__(self, layers, activation=Sin, attention_insert_layer=3):
        super(AttentionModifiedMLP, self).__init__()
        self.layers = nn.ModuleList()
        self.activation = activation()
        self.attention_insert_layer = attention_insert_layer

        # Initialize U and V layers for each hidden layer
        self.U_layers = nn.ModuleList()
        self.V_layers = nn.ModuleList()
        self.b_U = nn.ParameterList()
        self.b_V = nn.ParameterList()

        # 残差连接参数
        self.residual_connections = nn.ModuleDict()
        self.residual_indices = []

        # 为每个隐藏层创建独立的U和V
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

        # 初始化通道注意力机制
        # 确保插入层在合理范围内
        if 0 < attention_insert_layer < len(layers) - 1:
            attention_dim = layers[attention_insert_layer]
            self.feature_attention = FeatureAttention(channel=attention_dim)
            self.layer_norm = nn.LayerNorm(attention_dim)  # 添加归一化稳定训练
        else:
            self.feature_attention = None

    def forward(self, x):
        x_input = x.clone()  # 保存原始输入用于门控计算
        residual = x

        # Forward through main layers with modified activation
        for i, layer in enumerate(self.layers[:-1]):

            if i > 0:
                residual = x

            # 1. 主网络前向传播
            outputs = layer(x)
            outputs = self.activation(outputs)

            # 2. 应用门控机制 (U和V)
            if i < len(self.U_layers):
                U = self.activation(self.U_layers[i](x_input) + self.b_U[i])
                V = self.activation(self.V_layers[i](x_input) + self.b_V[i])
                x = torch.mul(outputs, U) + torch.mul(1 - outputs, V)
            else:
                x = outputs

            # ================= 新增：在指定层应用注意力机制 =================
            if self.feature_attention is not None and i == self.attention_insert_layer - 1:
                attn_residual = x
                x_norm = self.layer_norm(x)
                x_attended = self.feature_attention(x_norm)
                x = x_attended + attn_residual  # 注意力模块内部的残差
            # ================================================================

            # 3. 应用残差连接 (修复了之前的缩进Bug！)
            if i > 0:
                if i in self.residual_indices:
                    # 需要维度变换的残差连接
                    residual_key = f"residual_{i}"
                    x = x + self.residual_connections[residual_key](residual)
                elif residual.shape[1] == x.shape[1]:
                    # 维度相同，直接相加
                    x = x + residual

        # Final linear layer
        x = self.layers[-1](x)
        return x


class ThermoMechanicalNet(nn.Module):
    def __init__(self, input_dim=3, hidden_layers=None, output_dim=3,
                 use_modified_mlp=True, activation=Sin, use_attention=True):
        super(ThermoMechanicalNet, self).__init__()

        if hidden_layers is None:
            hidden_layers = [32, 128, 128, 128, 128, 128, 32]

        layers = [input_dim] + hidden_layers + [output_dim]

        if use_modified_mlp:
            if use_attention:
                # 使用带有通道注意力的 ModifiedMLP
                self.mlp = AttentionModifiedMLP(layers, activation=activation, attention_insert_layer=3)
            else:
                # 回退到你原来的无注意力版本 (但修复了Bug)
                self.mlp = AttentionModifiedMLP(layers, activation=activation, attention_insert_layer=-1)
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