# network_module_transformer.py
import torch
import torch.nn as nn
import math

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

class PositionalEncoding(nn.Module):
    """
    连续空间位置编码，适用于PINN的连续输入坐标
    """

    def __init__(self, d_model, max_len=1000):
        super(PositionalEncoding, self).__init__()
        self.d_model = d_model

        # 创建位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)

        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [batch_size, seq_len, d_model]
        seq_len = x.size(1)
        x = x + self.pe[:seq_len, :]
        return x


class ContinuousPositionalEncoding(nn.Module):
    """
    针对连续物理坐标的自适应位置编码
    """

    def __init__(self, d_model, input_dim=3):
        super(ContinuousPositionalEncoding, self).__init__()
        self.d_model = d_model
        self.input_dim = input_dim

        # 可学习的频率参数
        self.freq_weights = nn.Parameter(torch.randn(input_dim, d_model // 2))
        self.phase_shift = nn.Parameter(torch.randn(d_model // 2))

        # 线性变换层
        self.linear = nn.Linear(input_dim, d_model)

        # 初始化参数
        nn.init.xavier_uniform_(self.freq_weights)
        nn.init.normal_(self.phase_shift, mean=0.0, std=0.02)

    def forward(self, x):
        # x: [batch_size, input_dim]
        batch_size = x.size(0)

        # 方法1: 基于坐标的连续编码
        positions = x.unsqueeze(-1)  # [batch_size, input_dim, 1]
        freq_weights_expanded = self.freq_weights.unsqueeze(0)
        frequencies = positions * freq_weights_expanded  # [batch_size, input_dim, d_model//2]
        frequencies = frequencies.sum(dim=1)  # [batch_size, d_model//2]

        # 正弦余弦编码
        sin_encoding = torch.sin(frequencies + self.phase_shift)
        cos_encoding = torch.cos(frequencies + self.phase_shift)

        # 合并编码
        pos_encoding = torch.cat([sin_encoding, cos_encoding], dim=-1)  # [batch_size, d_model]

        # 方法2: 线性变换
        linear_encoding = self.linear(x)  # [batch_size, d_model]

        # 组合两种编码
        combined_encoding = pos_encoding + linear_encoding

        return combined_encoding.unsqueeze(1)  # [batch_size, 1, d_model]


class LightweightTransformerEncoder(nn.Module):
    """
    轻量级Transformer编码器
    """

    def __init__(self, d_model=128, nhead=8, num_layers=2, dim_feedforward=256,
                 dropout=0.1, activation="relu"):
        super(LightweightTransformerEncoder, self).__init__()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True  # 使用batch_first=True以兼容现有架构
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # 层归一化
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x, src_mask=None, src_key_padding_mask=None):
        # x: [batch_size, seq_len, d_model]
        x = self.transformer_encoder(x, mask=src_mask,
                                     src_key_padding_mask=src_key_padding_mask)
        x = self.layer_norm(x)
        return x


class TransformerEnhancedMLP(nn.Module):
    """
    Transformer增强的MLP，在第三到四层之间插入Transformer编码器
    """

    def __init__(self, layers, activation=Sin, transformer_insert_layer=3,
                 d_model=128, nhead=8, num_transformer_layers=2):
        super(TransformerEnhancedMLP, self).__init__()
        self.layers = nn.ModuleList()
        self.activation = activation()
        self.transformer_insert_layer = transformer_insert_layer

        # 记录网络层信息
        self.layer_dims = layers
        self.num_layers = len(layers) - 1

        # 检查插入位置是否有效
        if transformer_insert_layer < 1 or transformer_insert_layer >= self.num_layers - 1:
            raise ValueError("Transformer插入位置应在网络的中间层(1到倒数第二层之间)")

        # 初始化U和V层（保持与ModifiedMLP相同的门控机制）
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

            if i > 0 and layers[i] != layers[i + 1]:
                residual_key = f"residual_{i}"
                residual_layer = nn.Linear(layers[i], layers[i + 1])
                nn.init.xavier_uniform_(residual_layer.weight)
                nn.init.zeros_(residual_layer.bias)
                self.residual_connections[residual_key] = residual_layer
                self.residual_indices.append(i)

        # 初始化主网络层
        for i in range(len(layers) - 1):
            linear = nn.Linear(layers[i], layers[i + 1])
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)
            self.layers.append(linear)

        # Transformer相关组件
        self.transformer_dim = layers[transformer_insert_layer]

        # 如果Transformer维度与插入层维度不匹配，添加投影层
        if d_model != self.transformer_dim:
            self.input_projection = nn.Linear(self.transformer_dim, d_model)
            self.output_projection = nn.Linear(d_model, self.transformer_dim)
            self.has_projection = True
        else:
            self.has_projection = False
            self.input_projection = nn.Identity()
            self.output_projection = nn.Identity()

        # 位置编码
        self.positional_encoding = ContinuousPositionalEncoding(
            d_model=d_model,
            input_dim=layers[0]  # 使用输入维度
        )

        # Transformer编码器
        self.transformer_encoder = LightweightTransformerEncoder(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_transformer_layers,
            dim_feedforward=d_model * 2
        )

        # Transformer前后的层归一化
        self.pre_transformer_norm = nn.LayerNorm(self.transformer_dim)
        self.post_transformer_norm = nn.LayerNorm(self.transformer_dim)

        print(f"Transformer插入位置: 第{transformer_insert_layer}层后")
        print(f"Transformer输入维度: {self.transformer_dim} -> {d_model}")
        print(f"Transformer配置: {num_transformer_layers}层, {nhead}个头")

    def forward(self, x):
        x_input = x.clone()  # 保存原始输入用于门控计算
        residual = x

        # 前向传播，在指定位置插入Transformer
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

            # 应用残差连接
            if i > 0:
                if i in self.residual_indices:
                    residual_key = f"residual_{i}"
                    x = x + self.residual_connections[residual_key](residual)
                elif residual.shape[1] == x.shape[1]:
                    x = x + residual

            # 在第三层后插入Transformer编码器
            if i == self.transformer_insert_layer - 1:  # 因为i从0开始计数
                # 保存Transformer前的状态用于残差连接
                transformer_residual = x

                # 层归一化
                x_norm = self.pre_transformer_norm(x)

                # 投影到Transformer维度
                if self.has_projection:
                    x_proj = self.input_projection(x_norm)
                else:
                    x_proj = x_norm

                # 添加位置编码
                batch_size = x_proj.size(0)
                x_reshaped = x_proj.unsqueeze(1)  # [batch_size, 1, d_model]

                # 使用连续位置编码
                pos_encoded = self.positional_encoding(x_input)  # [batch_size, 1, d_model]
                x_with_pos = x_reshaped + pos_encoded

                # Transformer编码
                transformer_output = self.transformer_encoder(x_with_pos)

                # 投影回原始维度
                if self.has_projection:
                    x_transformed = self.output_projection(transformer_output.squeeze(1))
                else:
                    x_transformed = transformer_output.squeeze(1)

                # 层归一化和残差连接
                x_transformed = self.post_transformer_norm(x_transformed)
                x = x_transformed + transformer_residual  # 残差连接

        # 最终线性层
        x = self.layers[-1](x)
        return x


class ThermoMechanicalNetTransformer(nn.Module):
    """
    Transformer增强的热力学网络
    """

    def __init__(self, input_dim=3, hidden_layers=None, output_dim=3,
                 use_transformer_mlp=True, activation=Sin,
                 transformer_insert_layer=3, d_model=256, nhead=8,
                 num_transformer_layers=2):
        super(ThermoMechanicalNetTransformer, self).__init__()

        if hidden_layers is None:
            hidden_layers = [32, 128, 128, 128, 128, 128, 32]

        layers = [input_dim] + hidden_layers + [output_dim]

        if use_transformer_mlp:
            self.mlp = TransformerEnhancedMLP(
                layers,
                activation=activation,
                transformer_insert_layer=transformer_insert_layer,
                d_model=d_model,
                nhead=nhead,
                num_transformer_layers=num_transformer_layers
            )
        else:
            # 回退到普通MLP
            self.mlp = MLP(layers, activation=activation)

        # 输出层归一化
        self.output_scale = nn.Parameter(torch.ones(output_dim))
        self.output_bias = nn.Parameter(torch.zeros(output_dim))

    def forward(self, x):
        output = self.mlp(x)
        output = output * self.output_scale + self.output_bias
        return output

