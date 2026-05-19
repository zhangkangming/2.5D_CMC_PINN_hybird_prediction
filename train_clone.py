import torch
import torch.nn as nn
import numpy as np
import os
import time
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from physics_constraint_t_m.physics_constraint_matrix import MatrixPhysicsConstraint
from physics_constraint_t_m.physics_constraint_warp import WarpPhysicsConstraint
from physics_constraint_t_m.physics_constraint_weft import WeftPhysicsConstraint


class ThermoMechanicalTrainer:
    """热力耦合模型训练器(使用三个区域的物理约束 + 残差点分离训练)"""

    def __init__(self, model, train_dataloader, val_dataloader, device=None,
                 log_dir="logs_thermal_mechanical", model_dir="models_thermal_mechanical",
                 norm_stats=None, config=None, dataset=None):
        """
        参数:
            model: 神经网络模型
            train_dataloader: 训练数据加载器
            val_dataloader: 验证数据加载器
            device: 训练设备
            log_dir: 日志目录
            model_dir: 模型保存目录
            norm_stats: 归一化统计量
        """
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.dataset = dataset  # 数据集引用
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.norm_stats = norm_stats

        self.config = config if config else {
            'model_learning_rate': 5e-4,
            'weight_learning_rate': 1e-3,
            'weight_decay': 1e-4,
            'residual_ratio': 0.01,
            'alternate_training': True,
        }

        self.criterion = nn.MSELoss()

        # 初始化三个区域的热力耦合物理约束
        self.matrix_constraints = MatrixPhysicsConstraint(model=self.model, device=self.device, norm_stats=norm_stats)
        self.warp_constraints = WarpPhysicsConstraint(model=self.model, device=self.device, norm_stats=norm_stats)
        self.weft_constraints = WeftPhysicsConstraint(model=self.model, device=self.device, norm_stats=norm_stats)

        # 创建目录
        self.log_dir = log_dir
        self.model_dir = model_dir
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)

        # 训练状态
        self.epoch = 0
        self.best_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        self.physics_losses = []
        self.data_losses = []
        self.physics_weights = []

        # 定义可训练的损失权重（热传导方程 + 平衡方程）
        self.lambda_pde_heat_eq = nn.Parameter(torch.tensor(1.0, device=device))
        self.lambda_pde_balance_eq = nn.Parameter(torch.tensor(1.0, device=device))
        self.lambda_data = nn.Parameter(torch.tensor(1.0, device=device))

        # 分离优化器：模型参数使用梯度下降，权重参数使用梯度上升
        self.model_parameters = list(self.model.parameters())
        self.weight_parameters = [
            self.lambda_pde_heat_eq,
            self.lambda_pde_balance_eq,
            self.lambda_data
        ]

        # 模型参数优化器（梯度下降）
        self.model_optimizer = torch.optim.Adam(
            self.model_parameters,
            lr=self.config['model_learning_rate'],
            weight_decay=self.config['weight_decay']
        )

        # 权重参数优化器（梯度上升）
        self.weight_optimizer = torch.optim.Adam(
            self.weight_parameters,
            lr=self.config['weight_learning_rate'],  # 权重学习率通常更高
            weight_decay=0  # 权重通常不需要权重衰减
        )

        # 学习率调度器（只针对模型参数）
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.model_optimizer, mode='min', patience=10, factor=0.5, verbose=True
        )

        # TensorBoard记录器
        self.writer = SummaryWriter(log_dir)

        # 将模型移动到设备
        self.model.to(self.device)

        print(f"训练器初始化完成，使用设备: {self.device}")
        print(f"模型参数数量: {self._count_parameters():,}")
        print(f"训练批次数/epoch: {len(self.train_dataloader)}")
        print(f"验证批次数: {len(self.val_dataloader)}")
        print(f"物理约束：三个区域热力耦合方程（热传导 + 平衡方程）")
        print(f"训练模式: 批次内交替训练 (奇数批次使用残差点，偶数批次使用数据点)")

    def _count_parameters(self):
        """计算模型参数数量"""
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def _get_positive_weights(self):
        """获取正的权重值确保正数"""
        lambda_pde_heat_eq = torch.nn.functional.softplus(self.lambda_pde_heat_eq)
        lambda_pde_balance_eq = torch.nn.functional.softplus(self.lambda_pde_balance_eq)
        lambda_data = torch.nn.functional.softplus(self.lambda_data)

        return lambda_pde_heat_eq, lambda_pde_balance_eq, lambda_data

    def _compute_physics_loss(self, inputs, outputs, masks):
        """计算三个区域的物理损失（热传导方程 + 平衡方程）"""
        # 获取区域掩码
        mask_matrix = masks['mask_matrix'].to(self.device)
        mask_warp = masks['mask_warp'].to(self.device)
        mask_weft = masks['mask_weft'].to(self.device)

        # 计算各区域的物理损失（返回热传导损失和平衡方程损失）
        heat_eq_loss_matrix, balance_eq_loss_matrix, _, _, _ = self.matrix_constraints.compute_physics_loss(inputs,
                                                                                                            outputs,
                                                                                                            self.norm_stats)
        heat_eq_loss_warp, balance_eq_loss_warp, _, _, _ = self.warp_constraints.compute_physics_loss(inputs, outputs,
                                                                                                      self.norm_stats)
        heat_eq_loss_weft, balance_eq_loss_weft, _, _, _ = self.weft_constraints.compute_physics_loss(inputs, outputs,
                                                                                                      self.norm_stats)

        # 应用区域掩码并合并损失
        heat_eq_loss = (mask_matrix * heat_eq_loss_matrix +
                        mask_warp * heat_eq_loss_warp +
                        mask_weft * heat_eq_loss_weft).mean()

        balance_eq_loss = (mask_matrix * balance_eq_loss_matrix +
                           mask_warp * balance_eq_loss_warp +
                           mask_weft * balance_eq_loss_weft).mean()

        # 返回总物理损失（热传导 + 平衡方程）
        total_physics_loss = heat_eq_loss + balance_eq_loss

        return total_physics_loss, heat_eq_loss, balance_eq_loss

    def _train_step(self, inputs, targets, masks, batch_idx):
        """修复极小极大加权法训练步骤（支持残差点分离）"""
        inputs = inputs.to(self.device)
        targets = targets.to(self.device)

        # 获取残差点数据（如果数据集支持）
        residual_inputs = None
        residual_masks = None
        residual_data = None
        if self.dataset and hasattr(self.dataset, 'get_residual_points'):
            residual_data = self.dataset.get_residual_points()

        # 清空所有梯度
        self.model_optimizer.zero_grad()
        self.weight_optimizer.zero_grad()

        # 决定当前批次使用哪种训练模式（奇数批次使用残差点，偶数批次使用数据点）
        use_residual = (batch_idx % 2 == 1) and self.config.get('alternate_training', True)

        # ===== 数据损失计算（使用训练数据点） =====
        outputs = self.model(inputs)
        data_loss = self.criterion(outputs, targets)

        # ===== 物理损失计算（交替使用残差点或数据点） =====
        if use_residual and self.dataset and hasattr(self.dataset, 'get_residual_points'):
            # 使用残差点计算物理损失（减少内存）
            residual_data = self.dataset.get_residual_points()
            residual_inputs = residual_data['residual_inputs'].to(self.device)
            residual_masks = {
                'mask_matrix': residual_data['residual_mask_matrix'].to(self.device),
                'mask_warp': residual_data['residual_mask_warp'].to(self.device),
                'mask_weft': residual_data['residual_mask_weft'].to(self.device)
            }
            residual_outputs = self.model(residual_inputs)
            total_physics_loss, heat_eq_loss, balance_eq_loss = self._compute_physics_loss(
                residual_inputs, residual_outputs, residual_masks
            )
        else:
            # 使用训练数据点计算物理损失
            total_physics_loss, heat_eq_loss, balance_eq_loss = self._compute_physics_loss(inputs, outputs, masks)

        lambda_pde_heat_eq, lambda_pde_balance_eq, lambda_data = self._get_positive_weights()

        # 极小极大加权法的目标函数
        weighted_data_loss = lambda_data * data_loss
        weighted_heat_eq_loss = lambda_pde_heat_eq * heat_eq_loss
        weighted_balance_eq_loss = lambda_pde_balance_eq * balance_eq_loss

        # 总损失（模型参数最小化，权重参数最大化）
        total_loss_model = weighted_data_loss + weighted_heat_eq_loss + weighted_balance_eq_loss

        # 权重正则化项（防止权重过大）
        weight_regularization = 0.5 * (lambda_data ** 2 + lambda_pde_heat_eq ** 2 + lambda_pde_balance_eq ** 2)

        # 极小极大目标函数
        min_max_objective = total_loss_model - weight_regularization

        # ===== 第一步：更新模型参数（最小化目标函数） =====
        min_max_objective.backward(retain_graph=True)

        # 梯度裁剪（防止梯度爆炸）
        torch.nn.utils.clip_grad_norm_(self.model_parameters, max_norm=1.0)
        self.model_optimizer.step()

        # ===== 第二步：更新权重参数（最大化目标函数） =====
        # 重新计算梯度（因为模型参数已更新）
        self.model_optimizer.zero_grad()
        self.weight_optimizer.zero_grad()

        # 重新计算损失（使用更新后的模型）
        outputs = self.model(inputs)
        data_loss = self.criterion(outputs, targets)

        if use_residual and self.dataset and hasattr(self.dataset, 'get_residual_points'):
            # 重新获取残差点数据
            residual_data = self.dataset.get_residual_points()
            residual_inputs = residual_data['residual_inputs'].to(self.device)
            residual_masks = {
                'mask_matrix': residual_data['residual_mask_matrix'].to(self.device),
                'mask_warp': residual_data['residual_mask_warp'].to(self.device),
                'mask_weft': residual_data['residual_mask_weft'].to(self.device)
            }
            residual_outputs = self.model(residual_inputs)
            total_physics_loss, heat_eq_loss, balance_eq_loss = self._compute_physics_loss(
                residual_inputs, residual_outputs, residual_masks
            )
        else:
            # 回退到使用训练数据点计算物理损失
            total_physics_loss, heat_eq_loss, balance_eq_loss = self._compute_physics_loss(inputs, outputs, masks)

        # 重新计算加权损失
        weighted_data_loss = lambda_data * data_loss
        weighted_heat_eq_loss = lambda_pde_heat_eq * heat_eq_loss
        weighted_balance_eq_loss = lambda_pde_balance_eq * balance_eq_loss
        total_loss_model = weighted_data_loss + weighted_heat_eq_loss + weighted_balance_eq_loss
        weight_regularization = 0.5 * (lambda_data ** 2 + lambda_pde_heat_eq ** 2 + lambda_pde_balance_eq ** 2)

        # 权重参数的目标是最大化 total_loss_model - weight_regularization
        # 等价于最小化 -(total_loss_model - weight_regularization)
        weight_objective = -(total_loss_model - weight_regularization)

        # 确保weight_objective是Tensor类型
        if not isinstance(weight_objective, torch.Tensor):
            weight_objective = torch.tensor(weight_objective, device=self.device, requires_grad=True)

        weight_objective.backward()

        # 更新权重参数（梯度上升）
        self.weight_optimizer.step()

        # 计算监控指标
        avg_physics_weight = (lambda_pde_heat_eq + lambda_pde_balance_eq) / 2

        # 记录是否使用残差点
        use_residual = residual_data is not None

        return (data_loss.item(), total_loss_model.item(), avg_physics_weight.item(), lambda_data.item(),
                heat_eq_loss.item(), balance_eq_loss.item(), use_residual)

    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        total_data_loss = 0.0
        total_loss = 0.0
        total_heat_eq_loss = 0.0
        total_balance_eq_loss = 0.0
        num_batches = len(self.train_dataloader)
        # 记录每个批次的物理权重
        epoch_physics_weights = []
        epoch_lambda_data = []
        residual_used_count = 0

        from tqdm import tqdm
        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {self.epoch + 1} Training")
        for batch_idx, batch_data in enumerate(progress_bar):
            # 从批次数据中提取输入、目标和掩码
            inputs = batch_data['inputs']
            targets = batch_data['outputs']
            masks = {
                'mask_matrix': batch_data['mask_matrix'],
                'mask_warp': batch_data['mask_warp'],
                'mask_weft': batch_data['mask_weft']
            }

            data_loss, batch_loss, physics_weight, lambda_data, heat_eq_loss, balance_eq_loss, use_residual = (
                self._train_step(inputs, targets, masks, batch_idx))

            total_data_loss += data_loss
            total_loss += batch_loss
            total_heat_eq_loss += heat_eq_loss
            total_balance_eq_loss += balance_eq_loss
            epoch_physics_weights.append(physics_weight)
            epoch_lambda_data.append(lambda_data)

            if use_residual:
                residual_used_count += 1

            # 更新进度条描述
            progress_bar.set_postfix({
                'batch_loss': f'{batch_loss:.6f}',
                'avg_loss': f'{total_loss / (batch_idx + 1):.6f}',
                'residual': '✓' if use_residual else '✗'
            })

        # 计算平均epoch损失
        avg_loss = total_loss / num_batches
        avg_data_loss = total_data_loss / num_batches
        avg_heat_eq_loss = total_heat_eq_loss / num_batches
        avg_balance_eq_loss = total_balance_eq_loss / num_batches
        # 计算平均物理权重
        avg_physics_weight = np.mean(epoch_physics_weights)
        avg_lambda_data = np.mean(epoch_lambda_data)
        # 计算残差点使用比例
        residual_usage_ratio = residual_used_count / num_batches

        return (avg_loss, avg_data_loss, avg_physics_weight, avg_lambda_data, avg_heat_eq_loss, avg_balance_eq_loss,
                residual_usage_ratio)

    def validate(self):
        """验证模型性能"""
        self.model.eval()
        total_loss = 0.0
        num_batches = len(self.val_dataloader)

        with torch.no_grad():
            for batch_data in self.val_dataloader:
                inputs = batch_data['inputs'].to(self.device)
                targets = batch_data['outputs'].to(self.device)

                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)

                total_loss += loss.item()

        return total_loss / num_batches

    def train(self, num_epochs, save_interval=20):
        """
        训练模型

        参数:
            num_epochs: 训练轮数
            save_interval: 模型保存间隔
        """
        print(f"开始训练，共 {num_epochs} 个epoch")
        print(f"训练模式: 标准DataLoader + 验证集")
        print(f"权重模式：可训练权重")

        start_time = time.time()

        for epoch in range(self.epoch, self.epoch + num_epochs):
            self.epoch = epoch

            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 50)

            # 训练一个epoch
            epoch_start = time.time()
            (train_loss, train_data_loss, avg_physics_weight, avg_lambda_data, avg_heat_eq_loss, avg_balance_eq_loss,
             residual_usage_ratio) = self.train_epoch()
            epoch_time = time.time() - epoch_start

            # 验证
            val_loss = self.validate()

            # 学习率调整
            self.scheduler.step(val_loss)
            current_lr = self.model_optimizer.param_groups[0]['lr']

            # 记录损失
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.data_losses.append(train_data_loss)
            self.physics_weights.append(avg_physics_weight)

            lambda_pde_heat_eq, lambda_pde_balance_eq, lambda_data = self._get_positive_weights()

            # 获取当前权重参数值
            lambda_values = {
                'lambda_pde_heat_eq': lambda_pde_heat_eq.item(),
                'lambda_pde_balance_eq': lambda_pde_balance_eq.item(),
                'lambda_data': lambda_data.item()
            }

            # 记录到TensorBoard
            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('Loss/train_data', train_data_loss, epoch)
            self.writer.add_scalar('Loss/heat_eq', avg_heat_eq_loss, epoch)
            self.writer.add_scalar('Loss/balance_eq', avg_balance_eq_loss, epoch)
            self.writer.add_scalar('LearningRate', current_lr, epoch)
            self.writer.add_scalar('PhysicsWeight', avg_physics_weight, epoch)
            self.writer.add_scalar('Lambda/data', lambda_data, epoch)
            self.writer.add_scalar('Lambda/heat_eq', lambda_pde_heat_eq, epoch)
            self.writer.add_scalar('Lambda/balance_eq', lambda_pde_balance_eq, epoch)
            self.writer.add_scalar('ResidualUsage', residual_usage_ratio, epoch)

            # 记录权重参数值
            for name, value in lambda_values.items():
                self.writer.add_scalar(f'Lambda/{name}', value, epoch)

            # 打印训练信息
            print(f"训练损失: {train_loss:.6f} (数据: {train_data_loss:.6f})")
            print(f"验证损失: {val_loss:.6f}")
            print(f"热方程损失: {avg_heat_eq_loss:.6f}, 平衡方程损失: {avg_balance_eq_loss:.6f}")
            print(f"物理权重：{avg_physics_weight:.6f}, 学习率: {current_lr:.2e}, 时间: {epoch_time:.2f}s")
            print(f"残差点使用比例: {residual_usage_ratio:.1%}, 时间: {epoch_time:.2f}s")
            print(f"权重参数: {lambda_values}")

            # 保存最佳模型
            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.save_model("best_model.pth")
                print(f"保存最佳模型，验证损失: {val_loss:.6f}")

            # 定期保存模型
            if (epoch + 1) % save_interval == 0:
                self.save_model(f"model_epoch_{epoch + 1}.pth")

        total_time = time.time() - start_time
        print(f"\n训练完成！总时间: {total_time:.2f}s")
        print(f"最佳验证损失: {self.best_loss:.6f}")

        # 关闭TensorBoard写入器
        self.writer.close()

    def save_model(self, filename):
        """保存模型"""
        model_path = os.path.join(self.model_dir, filename)
        torch.save({
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'model_optimizer_state_dict': self.model_optimizer.state_dict(),
            'weight_optimizer_state_dict': self.weight_optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_loss': self.best_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'data_losses': self.data_losses,
            'physics_weights': self.physics_weights,
            'lambda_pde_heat_eq': self.lambda_pde_heat_eq,
            'lambda_pde_balance_eq': self.lambda_pde_balance_eq,
            'lambda_data': self.lambda_data,
            'norm_stats': self.norm_stats
        }, model_path)

        print(f"模型已保存到: {model_path}")

    def load_model(self, filename, config=None):
        """加载模型

        参数:
            filename: 模型文件名
            config: 可选的配置字典，用于更新训练配置（如学习率等）
        """
        model_path = os.path.join(self.model_dir, filename)

        if not os.path.exists(model_path):
            print(f"模型文件不存在: {model_path}")
            return False

        checkpoint = torch.load(model_path, map_location=self.device)

        # 加载模型状态
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model_optimizer.load_state_dict(checkpoint['model_optimizer_state_dict'])
        self.weight_optimizer.load_state_dict(checkpoint['weight_optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        # 加载训练状态
        self.epoch = checkpoint['epoch']
        self.best_loss = checkpoint['best_loss']
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        self.data_losses = checkpoint.get('data_losses', [])
        self.physics_weights = checkpoint.get('physics_weights', [])

        # 加载权重参数
        if 'lambda_pde_heat_eq' in checkpoint:
            self.lambda_pde_heat_eq = nn.Parameter(
                checkpoint['lambda_pde_heat_eq'].clone().detach().to(self.device),
                requires_grad=True
            )
        if 'lambda_pde_balance_eq' in checkpoint:
            self.lambda_pde_balance_eq = nn.Parameter(
                checkpoint['lambda_pde_balance_eq'].clone().detach().to(self.device),
                requires_grad=True
            )
        if 'lambda_data' in checkpoint:
            self.lambda_data = nn.Parameter(
                checkpoint['lambda_data'].clone().detach().to(self.device),
                requires_grad=True
            )

        self.norm_stats = checkpoint.get('norm_stats', None)
        self.matrix_constraints.norm_stats = self.norm_stats
        self.warp_constraints.norm_stats = self.norm_stats
        self.weft_constraints.norm_stats = self.norm_stats

        print(f"模型已从 {model_path} 加载")
        print(f"恢复训练从 epoch {self.epoch + 1} 开始，最佳损失: {self.best_loss:.6f}")

        # 打印当前配置
        if config is not None:
            print("已更新训练配置:")
            for key, value in config.items():
                print(f"  {key}: {value}")

            # 实际更新优化器的学习率
            if 'model_learning_rate' in config:
                for param_group in self.model_optimizer.param_groups:
                    param_group['lr'] = config['model_learning_rate']

            if 'weight_learning_rate' in config:
                for param_group in self.weight_optimizer.param_groups:
                    param_group['lr'] = config['weight_learning_rate']

            if 'weight_decay' in config:
                for param_group in self.model_optimizer.param_groups:
                    param_group['weight_decay'] = config['weight_decay']

        return True

    def predict(self, inputs, denormalize=True):
        """模型预测

        参数:
            inputs: 输入数据
            denormalize: 是否反归一化

        返回:
            outputs: 预测结果 [温度, u, v, w]
        """
        self.model.eval()

        with torch.no_grad():
            if isinstance(inputs, np.ndarray):
                inputs = torch.FloatTensor(inputs)

            # 归一化输入
            if denormalize and self.norm_stats is not None:
                input_mean = torch.FloatTensor(self.norm_stats['input_mean'])
                input_std = torch.FloatTensor(self.norm_stats['input_std'])
                inputs_norm = (inputs - input_mean) / input_std
            else:
                inputs_norm = inputs

            inputs_norm = inputs_norm.to(self.device)
            outputs_norm = self.model(inputs_norm)
            outputs_norm = outputs_norm.cpu().numpy()

            # 反归一化输出
            if denormalize and self.norm_stats is not None:
                output_mean = self.norm_stats['output_mean']
                output_std = self.norm_stats['output_std']
                outputs = outputs_norm * output_std + output_mean
            else:
                outputs = outputs_norm

            return outputs

    def evaluate(self, dataloader, denormalize=True):
        """在指定数据加载器上评估模型

        参数:
            dataloader: 数据加载器
            denormalize: 是否反归一化

        返回:
            avg_loss: 平均损失
            predictions: 所有预测结果
            targets: 所有目标值
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = len(dataloader)

        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for batch_data in dataloader:
                inputs = batch_data['inputs'].to(self.device)
                targets = batch_data['outputs'].to(self.device)
                targets_np = targets.cpu().numpy()  # 保存原始目标值

                # 预测
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)

                total_loss += loss.item()

                # 收集预测和目标
                outputs_np = outputs.cpu().numpy()
                all_predictions.append(outputs_np)
                all_targets.append(targets_np)

        # 合并所有批次
        all_predictions = np.vstack(all_predictions)
        all_targets = np.vstack(all_targets)

        # 反归一化
        if denormalize and self.norm_stats is not None:
            output_mean = self.norm_stats['output_mean']
            output_std = self.norm_stats['output_std']
            all_predictions = all_predictions * output_std + output_mean
            all_targets = all_targets * output_std + output_mean

        avg_loss = total_loss / num_batches

        # 计算相对误差
        relative_error = np.mean(np.abs(all_predictions - all_targets) / (np.abs(all_targets) + 1e-8))

        print(f"评估结果:")
        print(f"  MSE损失: {avg_loss:.6f}")
        print(f"  相对误差: {relative_error:.4f}")

        return avg_loss, all_predictions, all_targets


def create_thermo_mechanical_trainer(model, train_dataloader, val_dataloader, config=None, norm_stats=None,
                                     dataset=None):
    """
    创建热力耦合训练器函数

    参数:
        model: 神经网络模型
        train_dataloader: 训练数据加载器
        val_dataloader: 验证数据加载器
        config: 训练配置字典
        norm_stats: 归一化统计量

    返回:
        trainer: 训练器实例
    """
    if config is None:
        config = {}

    # 默认配置
    default_config = {
        'device': None,
        'log_dir': 'logs_thermal_mechanical',
        'model_dir': 'models_thermal_mechanical',
        'model_learning_rate': 1e-3,
        'weight_learning_rate': 1e-2,
        'weight_decay': 1e-5,
    }

    # 更新配置
    config = {**default_config, **config}

    # 创建训练器
    trainer = ThermoMechanicalTrainer(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        device=config['device'],
        log_dir=config['log_dir'],
        model_dir=config['model_dir'],
        norm_stats=norm_stats,
        config=config,
        dataset=dataset
    )

    return trainer


def split_dataset(dataset, train_ratio=0.8, batch_size=6000, shuffle=True):
    """
    分割数据集为训练集和验证集

    参数:
        dataset: 数据集对象
        train_ratio: 训练集比例
        batch_size: 批大小
        shuffle: 是否打乱数据

    返回:
        train_dataloader: 训练数据加载器
        val_dataloader: 验证数据加载器
    """
    train_size = int(train_ratio * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_dataloader, val_dataloader


if __name__ == "__main__":
    # 导入网络模块和数据模块
    from Net.network_module import ThermoMechanicalNet
    from Dataloader.data_processor2 import ThermalMechanicalDataset

    # 创建数据集
    dataset = ThermalMechanicalDataset(
        data_dir='material_region2',
        transform=None,
        target_transform=None
    )

    # 获取归一化统计量
    norm_stats = dataset.get_normalization_stats()

    # 分割数据集
    train_dataloader, val_dataloader = split_dataset(
        dataset=dataset,
        train_ratio=0.8,
        batch_size=1000,
        shuffle=True
    )

    # 创建模型（输入维度：坐标x,y,z + 纬纱长度 = 4，输出维度：温度+位移 = 4）
    input_dim = 4
    output_dim = 4
    model = ThermoMechanicalNet(input_dim=input_dim, output_dim=output_dim)

    config = {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'log_dir': 'logs_thermal_mechanical',
        'model_dir': 'models_thermal_mechanical',
        'model_learning_rate': 1e-3,
        'weight_learning_rate': 1e-3,
        'weight_decay': 1e-5
    }

    # 创建训练器
    trainer = create_thermo_mechanical_trainer(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=config,
        norm_stats=norm_stats,
        dataset=dataset  # 添加dataset参数
    )

    # 开始训练
    trainer.train(num_epochs=500, save_interval=20)
