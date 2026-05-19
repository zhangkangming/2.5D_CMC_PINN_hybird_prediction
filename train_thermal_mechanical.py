import torch
import torch.nn as nn
import numpy as np
import os
import time
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from physics_constraint_m.physics_constraint_matrix import MatrixPhysicsConstraint
from physics_constraint_m.physics_constraint_warp import WarpPhysicsConstraint
from physics_constraint_m.physics_constraint_weft import WeftPhysicsConstraint


class ThermoMechanicalTrainer:
    """串联式热力耦合模型训练器（仅力学平衡方程约束）"""

    def __init__(self, model, train_dataloader, val_dataloader, device=None,
                 log_dir="logs_thermal_mechanical", model_dir="models_thermal_mechanical",
                 norm_stats=None, config=None):

        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.norm_stats = norm_stats

        self.config = config if config else {
            'model_learning_rate': 1e-3,
            'weight_learning_rate': 1e-3,
            'weight_decay': 1e-4
        }

        self.criterion = nn.MSELoss()

        self.matrix_constraints = MatrixPhysicsConstraint(model=self.model, device=self.device, norm_stats=norm_stats)
        self.warp_constraints = WarpPhysicsConstraint(model=self.model, device=self.device, norm_stats=norm_stats)
        self.weft_constraints = WeftPhysicsConstraint(model=self.model, device=self.device, norm_stats=norm_stats)

        self.log_dir = log_dir
        self.model_dir = model_dir
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)

        self.epoch = 0
        self.best_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        self.data_losses = []
        self.physics_weights = []

        # 仅保留数据损失和平衡方程损失的自适应权重
        self.lambda_pde_balance_eq = nn.Parameter(torch.tensor(1.0, device=self.device))
        self.lambda_data = nn.Parameter(torch.tensor(1.0, device=self.device))

        self.model_parameters = list(self.model.parameters())
        self.weight_parameters = [self.lambda_pde_balance_eq, self.lambda_data]

        self.model_optimizer = torch.optim.Adam(self.model_parameters, lr=self.config['model_learning_rate'],
                                                weight_decay=self.config['weight_decay'])
        self.weight_optimizer = torch.optim.Adam(self.weight_parameters, lr=self.config['weight_learning_rate'],
                                                 weight_decay=0)

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.model_optimizer, mode='min', patience=10,
                                                                    factor=0.5, verbose=True)
        self.writer = SummaryWriter(log_dir)
        self.model.to(self.device)

        print(f"训练器初始化完成，使用设备: {self.device}")
        print(f"模型参数数量: {self._count_parameters():,}")
        print(f"物理约束：三个区域的固体力学平衡方程 (放弃热传导约束)")

    def _count_parameters(self):
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def _get_positive_weights(self):
        lambda_pde_balance_eq = torch.nn.functional.softplus(self.lambda_pde_balance_eq)
        lambda_data = torch.nn.functional.softplus(self.lambda_data)
        return lambda_pde_balance_eq, lambda_data

    def _compute_physics_loss(self, inputs, outputs, masks):
        """计算三个区域的物理损失（仅平衡方程）"""
        mask_matrix = masks['mask_matrix'].to(self.device)
        mask_warp = masks['mask_warp'].to(self.device)
        mask_weft = masks['mask_weft'].to(self.device)

        # 接收修改后仅返回 4 个值的约束计算
        balance_eq_loss_matrix, _, _, _ = self.matrix_constraints.compute_physics_loss(inputs, outputs, self.norm_stats)
        balance_eq_loss_warp, _, _, _ = self.warp_constraints.compute_physics_loss(inputs, outputs, self.norm_stats)
        balance_eq_loss_weft, _, _, _ = self.weft_constraints.compute_physics_loss(inputs, outputs, self.norm_stats)

        balance_eq_loss = (mask_matrix * balance_eq_loss_matrix +
                           mask_warp * balance_eq_loss_warp +
                           mask_weft * balance_eq_loss_weft).mean()

        return balance_eq_loss

    def _train_step(self, inputs, targets, masks, batch_idx):
        inputs = inputs.to(self.device)
        targets = targets.to(self.device)

        self.model_optimizer.zero_grad()
        self.weight_optimizer.zero_grad()

        outputs = self.model(inputs)

        lambda_pde_balance_eq, lambda_data = self._get_positive_weights()

        data_loss = self.criterion(outputs, targets)
        balance_eq_loss = self._compute_physics_loss(inputs, outputs, masks)

        weighted_data_loss = lambda_data * data_loss
        weighted_balance_eq_loss = lambda_pde_balance_eq * balance_eq_loss

        total_loss_model = weighted_data_loss + weighted_balance_eq_loss
        weight_regularization = 0.5 * (lambda_data ** 2 + lambda_pde_balance_eq ** 2)
        min_max_objective = total_loss_model - weight_regularization

        # 更新模型参数
        min_max_objective.backward(retain_graph=True)
        torch.nn.utils.clip_grad_norm_(self.model_parameters, max_norm=1.0)
        self.model_optimizer.step()

        # 更新权重参数
        self.model_optimizer.zero_grad()
        self.weight_optimizer.zero_grad()

        outputs = self.model(inputs)
        data_loss = self.criterion(outputs, targets)
        balance_eq_loss = self._compute_physics_loss(inputs, outputs, masks)

        weighted_data_loss = lambda_data * data_loss
        weighted_balance_eq_loss = lambda_pde_balance_eq * balance_eq_loss
        total_loss_model = weighted_data_loss + weighted_balance_eq_loss
        weight_regularization = 0.5 * (lambda_data ** 2 + lambda_pde_balance_eq ** 2)

        weight_objective = -(total_loss_model - weight_regularization)
        if not isinstance(weight_objective, torch.Tensor):
            weight_objective = torch.tensor(weight_objective, device=self.device, requires_grad=True)

        weight_objective.backward()
        self.weight_optimizer.step()

        return data_loss.item(), total_loss_model.item(), lambda_pde_balance_eq.item(), lambda_data.item(), balance_eq_loss.item()

    def train_epoch(self):
        self.model.train()
        total_data_loss = 0.0
        total_loss = 0.0
        total_balance_eq_loss = 0.0
        num_batches = len(self.train_dataloader)

        epoch_physics_weights = []
        epoch_lambda_data = []

        from tqdm import tqdm
        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {self.epoch + 1} Training")
        for batch_idx, batch_data in enumerate(progress_bar):
            inputs = batch_data['inputs']
            targets = batch_data['outputs']
            masks = {
                'mask_matrix': batch_data['mask_matrix'],
                'mask_warp': batch_data['mask_warp'],
                'mask_weft': batch_data['mask_weft']
            }

            data_loss, batch_loss, physics_weight, lambda_data, balance_eq_loss = self._train_step(inputs, targets,
                                                                                                   masks, batch_idx)

            total_data_loss += data_loss
            total_loss += batch_loss
            total_balance_eq_loss += balance_eq_loss
            epoch_physics_weights.append(physics_weight)
            epoch_lambda_data.append(lambda_data)

            progress_bar.set_postfix(
                {'batch_loss': f'{batch_loss:.6f}', 'avg_loss': f'{total_loss / (batch_idx + 1):.6f}'})

        avg_loss = total_loss / num_batches
        avg_data_loss = total_data_loss / num_batches
        avg_balance_eq_loss = total_balance_eq_loss / num_batches
        avg_physics_weight = np.mean(epoch_physics_weights)
        avg_lambda_data = np.mean(epoch_lambda_data)

        return avg_loss, avg_data_loss, avg_physics_weight, avg_lambda_data, avg_balance_eq_loss

    def validate(self):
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
        print(f"开始训练，共 {num_epochs} 个epoch")
        start_time = time.time()

        for epoch in range(self.epoch, self.epoch + num_epochs):
            self.epoch = epoch
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 50)

            epoch_start = time.time()
            train_loss, train_data_loss, avg_physics_weight, avg_lambda_data, avg_balance_eq_loss = self.train_epoch()
            epoch_time = time.time() - epoch_start

            val_loss = self.validate()
            self.scheduler.step(val_loss)
            current_lr = self.model_optimizer.param_groups[0]['lr']

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.data_losses.append(train_data_loss)
            self.physics_weights.append(avg_physics_weight)

            lambda_pde_balance_eq, lambda_data = self._get_positive_weights()

            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('Loss/train_data', train_data_loss, epoch)
            self.writer.add_scalar('Loss/balance_eq', avg_balance_eq_loss, epoch)
            self.writer.add_scalar('LearningRate', current_lr, epoch)
            self.writer.add_scalar('Lambda/data', lambda_data.item(), epoch)
            self.writer.add_scalar('Lambda/balance_eq', lambda_pde_balance_eq.item(), epoch)

            print(f"训练损失: {train_loss:.6f} (数据: {train_data_loss:.6f})")
            print(f"验证损失: {val_loss:.6f}")
            print(f"平衡方程损失: {avg_balance_eq_loss:.6f}")
            print(f"物理权重：{avg_physics_weight:.6f}, 学习率: {current_lr:.2e}, 时间: {epoch_time:.2f}s")

            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.save_model("best_model.pth")
                print(f"保存最佳模型，验证损失: {val_loss:.6f}")

            if (epoch + 1) % save_interval == 0:
                self.save_model(f"model_epoch_{epoch + 1}.pth")

        total_time = time.time() - start_time
        print(f"\n训练完成！总时间: {total_time:.2f}s")
        self.writer.close()

    def save_model(self, filename):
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
            'lambda_pde_balance_eq': self.lambda_pde_balance_eq,
            'lambda_data': self.lambda_data,
            'norm_stats': self.norm_stats
        }, model_path)
        print(f"模型已保存到: {model_path}")

    def load_model(self, filename, config=None):
        model_path = os.path.join(self.model_dir, filename)
        if not os.path.exists(model_path):
            return False

        checkpoint = torch.load(model_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model_optimizer.load_state_dict(checkpoint['model_optimizer_state_dict'])
        self.weight_optimizer.load_state_dict(checkpoint['weight_optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.epoch = checkpoint['epoch']
        self.best_loss = checkpoint['best_loss']

        if 'lambda_pde_balance_eq' in checkpoint:
            self.lambda_pde_balance_eq = nn.Parameter(checkpoint['lambda_pde_balance_eq'].clone().detach().to(self.device), requires_grad=True)
        if 'lambda_data' in checkpoint:
            self.lambda_data = nn.Parameter(checkpoint['lambda_data'].clone().detach().to(self.device), requires_grad=True)

        self.norm_stats = checkpoint.get('norm_stats', None)
        self.matrix_constraints.norm_stats = self.norm_stats
        self.warp_constraints.norm_stats = self.norm_stats
        self.weft_constraints.norm_stats = self.norm_stats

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


def create_thermo_mechanical_trainer(model, train_dataloader, val_dataloader, config=None, norm_stats=None):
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
        'weight_learning_rate': 1e-3,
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
        config=config
    )

    return trainer


def split_dataset(dataset, train_ratio=0.8, batch_size=5000, shuffle=True):
    """
    分割数据集为训练集和验证集
    """
    dataset_size = len(dataset)
    train_size = int(train_ratio * dataset_size)
    val_size = dataset_size - train_size

    print(f"数据集分割:")
    print(f"  总数据点: {dataset_size}")
    print(f"  训练集: {train_size} ({train_ratio * 100:.1f}%)")
    print(f"  验证集: {val_size} ({(1 - train_ratio) * 100:.1f}%)")

    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=12,
        pin_memory=True
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=12,
        pin_memory=True
    )

    return train_dataloader, val_dataloader


if __name__ == "__main__":
    # 导入网络模块和数据模块
    from Net.network_module import ThermoMechanicalNet
    from Dataloader.data_processor_npz import MultiVariableThermalDataset

    # 创建数据集
    dataset = MultiVariableThermalDataset(
        npz_file='F:/code/dataset0314/dataset0321/pinn_dataset.npz',
        transform=None,
        target_transform=None,
        sampling_ratio=0.01  # 采样1%的数据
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

    # 创建模型
    input_dim = 8
    output_dim = 4
    model = ThermoMechanicalNet(input_dim=input_dim, output_dim=output_dim)

    config = {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'log_dir': 'F:/code/model/logs_thermal_mechanical_0322',
        'model_dir': 'F:/code/model/models_thermal_mechanical_0322',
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
        norm_stats=norm_stats
    )

    # ================= 断点后继续训练 =================
    total_epochs = 400
    # 保存的热力耦合模型权重
    checkpoint_name = "F:/code/model/models_thermal_mechanical_0322/model_epoch_64.pth"
    checkpoint_path = os.path.join(config['model_dir'], checkpoint_name)

    if os.path.exists(checkpoint_path):
        print(f"\n[*] 检测到历史权重文件，准备从 {checkpoint_name} 恢复训练...")
        trainer.load_model(checkpoint_name, config=config)
        trainer.epoch += 1  # 修正 epoch，进入下一轮
        remaining_epochs = total_epochs - trainer.epoch
        print(f"[*] 目标总Epoch: {total_epochs}，当前将继续训练剩余的 {remaining_epochs} 个Epoch\n")
    else:
        print(f"\n[*] 未找到指定权重文件，将从头开始训练...\n")
        remaining_epochs = total_epochs

    # 开始/继续训练
    if remaining_epochs > 0:
        trainer.train(num_epochs=remaining_epochs, save_interval=1)
    else:
        print("已经达到预定的训练轮数！")

    # 开始训练
    # trainer.train(num_epochs=400, save_interval=1)
