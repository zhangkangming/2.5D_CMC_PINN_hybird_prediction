import torch
import torch.nn as nn
import numpy as np
import time
import os
from torch.utils.data import DataLoader, random_split, Subset
from torch.utils.tensorboard import SummaryWriter
from physics_constraint.physics_constraint_warp_t import WarpPhysicsConstraints
from physics_constraint.physics_constraint_weft_t import WeftPhysicsConstraints
from physics_constraint.physics_constraint_matrix_t import MatrixPhysicsConstraints


class ThermalTrainer:
    """热传导模型训练器 (基于 Data/PDE 解耦架构)"""

    def __init__(self, model, train_dataloader, val_dataloader, device=None,
                 log_dir="logs_thermal", model_dir="models_thermal",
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

        # 初始化三个区域的热传导物理约束
        self.matrix_constraints = MatrixPhysicsConstraints(model=self.model, device=self.device, norm_stats=norm_stats)
        self.warp_constraints = WarpPhysicsConstraints(model=self.model, device=self.device, norm_stats=norm_stats)
        self.weft_constraints = WeftPhysicsConstraints(model=self.model, device=self.device, norm_stats=norm_stats)

        self.log_dir = log_dir
        self.model_dir = model_dir
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)

        self.epoch = 0
        self.best_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        self.physics_losses = []
        self.data_losses = []
        self.physics_weights = []

        # 定义可训练的损失权重
        self.lambda_pde_heat_eq = nn.Parameter(torch.tensor(1.0, device=self.device))
        self.lambda_data = nn.Parameter(torch.tensor(1.0, device=self.device))

        self.model_parameters = list(self.model.parameters())
        self.weight_parameters = [self.lambda_pde_heat_eq, self.lambda_data]

        self.model_optimizer = torch.optim.Adam(
            self.model_parameters, lr=self.config['model_learning_rate'], weight_decay=self.config['weight_decay']
        )
        self.weight_optimizer = torch.optim.Adam(
            self.weight_parameters, lr=self.config['weight_learning_rate'], weight_decay=0
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.model_optimizer, mode='min', patience=10, factor=0.5, verbose=True
        )

        self.writer = SummaryWriter(log_dir)
        self.model.to(self.device)

        print(f"训练器初始化完成，使用设备: {self.device}")
        print(f"训练批次数/epoch: {len(self.train_dataloader)}")

    def _get_positive_weights(self):
        lambda_pde_heat_eq = torch.nn.functional.softplus(self.lambda_pde_heat_eq)
        lambda_data = torch.nn.functional.softplus(self.lambda_data)
        return lambda_pde_heat_eq, lambda_data

    def _compute_physics_loss(self, pde_inputs, pde_preds, pde_masks):
        """只针对 pde_inputs 计算物理损失"""
        mask_matrix = pde_masks['mask_matrix'].to(self.device)
        mask_warp = pde_masks['mask_warp'].to(self.device)
        mask_weft = pde_masks['mask_weft'].to(self.device)

        heat_eq_loss_matrix = self.matrix_constraints.compute_physics_loss(pde_inputs, pde_preds, self.norm_stats)
        heat_eq_loss_warp = self.warp_constraints.compute_physics_loss(pde_inputs, pde_preds, self.norm_stats)
        heat_eq_loss_weft = self.weft_constraints.compute_physics_loss(pde_inputs, pde_preds, self.norm_stats)

        heat_eq_loss = (mask_matrix * heat_eq_loss_matrix +
                        mask_warp * heat_eq_loss_warp +
                        mask_weft * heat_eq_loss_weft).mean()
        return heat_eq_loss

    def _train_step(self, batch_data, batch_idx):
        """彻底分离 Data流 和 PDE流 的前向传播与 Loss 计算"""
        self.model_optimizer.zero_grad()
        self.weight_optimizer.zero_grad()

        # ==================== 1. 计算监督数据损失 ====================
        data_inputs = batch_data['data_inputs'].to(self.device)
        data_targets = batch_data['data_outputs'].to(self.device)

        # Data 点不需要求导计算物理残差，正常前向传播即可
        data_preds = self.model(data_inputs)
        data_loss = self.criterion(data_preds, data_targets)

        # ==================== 2. 计算 PDE 物理约束损失 ====================
        pde_inputs = batch_data['pde_inputs'].to(self.device)
        pde_masks = {
            'mask_matrix': batch_data['pde_mask_matrix'],
            'mask_warp': batch_data['pde_mask_warp'],
            'mask_weft': batch_data['pde_mask_weft']
        }

        # 必须给 PDE 点加上 requires_grad_ 以便计算二阶/一阶导数
        pde_inputs.requires_grad_(True)
        pde_preds = self.model(pde_inputs)
        heat_eq_loss = self._compute_physics_loss(pde_inputs, pde_preds, pde_masks)

        # ==================== 3. 极小极大权重法合并损失 ====================
        lambda_pde_heat_eq, lambda_data = self._get_positive_weights()
        weighted_data_loss = lambda_data * data_loss
        weighted_heat_eq_loss = lambda_pde_heat_eq * heat_eq_loss

        total_loss_model = weighted_data_loss + weighted_heat_eq_loss
        weight_regularization = 0.5 * (lambda_data ** 2 + lambda_pde_heat_eq ** 2)
        min_max_objective = total_loss_model - weight_regularization

        # 更新模型参数 (最小化)
        min_max_objective.backward(retain_graph=True)
        torch.nn.utils.clip_grad_norm_(self.model_parameters, max_norm=1.0)
        self.model_optimizer.step()

        # 更新权重参数 (最大化)
        self.model_optimizer.zero_grad()
        self.weight_optimizer.zero_grad()

        data_preds_new = self.model(data_inputs)
        data_loss_new = self.criterion(data_preds_new, data_targets)

        pde_preds_new = self.model(pde_inputs)
        heat_eq_loss_new = self._compute_physics_loss(pde_inputs, pde_preds_new, pde_masks)

        weighted_data_loss = lambda_data * data_loss_new
        weighted_heat_eq_loss = lambda_pde_heat_eq * heat_eq_loss_new
        total_loss_model = weighted_data_loss + weighted_heat_eq_loss

        weight_objective = -(total_loss_model - weight_regularization)
        if not isinstance(weight_objective, torch.Tensor):
            weight_objective = torch.tensor(weight_objective, device=self.device, requires_grad=True)

        weight_objective.backward()
        self.weight_optimizer.step()

        return data_loss.item(), total_loss_model.item(), lambda_pde_heat_eq.item(), lambda_data.item(), heat_eq_loss.item()

    def train_epoch(self):
        """训练一个epoch"""

        # 动态重采样 PDE 配点
        actual_dataset = self.train_dataloader.dataset
        if isinstance(actual_dataset, Subset):
            actual_dataset = actual_dataset.dataset  # 解开 Subset 包装

        if hasattr(actual_dataset, 'resample_pde'):
            actual_dataset.resample_pde()
            print(" [PDE Resampled] 本 Epoch PDE 配点已刷新，保证全空间遍历。")

        self.model.train()
        total_data_loss = 0.0
        total_loss = 0.0
        total_heat_eq_loss = 0.0
        num_batches = len(self.train_dataloader)

        epoch_physics_weights = []
        epoch_lambda_data = []

        from tqdm import tqdm
        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {self.epoch + 1} Training")
        for batch_idx, batch_data in enumerate(progress_bar):
            data_loss, batch_loss, physics_weight, lambda_data, heat_eq_loss = self._train_step(batch_data, batch_idx)

            total_data_loss += data_loss
            total_loss += batch_loss
            total_heat_eq_loss += heat_eq_loss
            epoch_physics_weights.append(physics_weight)
            epoch_lambda_data.append(lambda_data)

            progress_bar.set_postfix({
                'batch_loss': f'{batch_loss:.6f}',
                'avg_loss': f'{total_loss / (batch_idx + 1):.6f}'
            })

        return (total_loss / num_batches, total_data_loss / num_batches,
                np.mean(epoch_physics_weights), np.mean(epoch_lambda_data), total_heat_eq_loss / num_batches)

    def validate(self):
        """验证模型性能时只看 Data MSE Loss，物理约束不参与验证分数评估"""
        self.model.eval()
        total_loss = 0.0
        num_batches = len(self.val_dataloader)

        with torch.no_grad():
            for batch_data in self.val_dataloader:
                inputs = batch_data['data_inputs'].to(self.device)
                targets = batch_data['data_outputs'].to(self.device)

                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                total_loss += loss.item()

        return total_loss / num_batches

    def train(self, num_epochs, save_interval=20):
        print(f"开始双流解耦架构训练，共 {num_epochs} 个epoch")
        start_time = time.time()

        for epoch in range(self.epoch, self.epoch + num_epochs):
            self.epoch = epoch
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 50)

            epoch_start = time.time()
            train_loss, train_data_loss, avg_physics_weight, avg_lambda_data, avg_heat_eq_loss = self.train_epoch()
            epoch_time = time.time() - epoch_start

            val_loss = self.validate()
            self.scheduler.step(val_loss)
            current_lr = self.model_optimizer.param_groups[0]['lr']

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.data_losses.append(train_data_loss)
            self.physics_weights.append(avg_physics_weight)

            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('Loss/train_data', train_data_loss, epoch)
            self.writer.add_scalar('Loss/heat_eq', avg_heat_eq_loss, epoch)
            self.writer.add_scalar('LearningRate', current_lr, epoch)

            print(f"训练损失: {train_loss:.6f} (数据 MSE: {train_data_loss:.6f})")
            print(f"验证损失: {val_loss:.6f}")
            print(f"物理方程损失: {avg_heat_eq_loss:.6f}")
            print(f"PDE权重: {avg_physics_weight:.6f}, Data权重: {avg_lambda_data:.6f}, 耗时: {epoch_time:.2f}s")

            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.save_model("best_model.pth")
                print(f" 保存最佳模型，验证损失降至: {val_loss:.6f}")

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
            'best_loss': self.best_loss,
            'norm_stats': self.norm_stats
        }, model_path)
        print(f"模型已保存到: {model_path}")

    def load_model(self, filename, config=None):
        """加载模型权重与优化器状态，支持接续训练时修改超参数"""
        model_path = os.path.join(self.model_dir, filename)

        if not os.path.exists(model_path):
            print(f"⚠️ 警告: 找不到模型文件 {model_path}，将从头开始全新训练。")
            return False

        print(f"🔄 正在加载历史权重文件: {model_path} ...")
        checkpoint = torch.load(model_path, map_location=self.device)

        # 恢复模型权重和优化器状态
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model_optimizer.load_state_dict(checkpoint['model_optimizer_state_dict'])

        # 恢复训练进度
        self.epoch = checkpoint.get('epoch', 0)
        self.best_loss = checkpoint.get('best_loss', float('inf'))

        # 恢复归一化统计量
        if 'norm_stats' in checkpoint:
            self.norm_stats = checkpoint['norm_stats']

        # =========================================================
        # ★ 核心升级：动态修改优化器的超参数 (学习率、权重衰减)
        # =========================================================
        if config is not None:
            print("🔧 检测到新配置，正在更新优化器超参数...")
            for param_group in self.model_optimizer.param_groups:
                if 'model_learning_rate' in config:
                    param_group['lr'] = config['model_learning_rate']
                if 'weight_decay' in config:
                    param_group['weight_decay'] = config['weight_decay']
            print(f"   -> 当前学习率已被重置为: {self.model_optimizer.param_groups[0]['lr']}")
        else:
            print(f"   -> 沿用历史学习率: {self.model_optimizer.param_groups[0]['lr']}")

        print(f"✅ 模型加载成功！")
        print(f"   -> 将从 Epoch {self.epoch + 1} 恢复训练")
        print(f"   -> 历史最佳验证 MSE: {self.best_loss:.6f}")
        return True


def split_dataset(dataset, train_ratio=0.8, batch_size=5000, shuffle=True):
    dataset_size = len(dataset)
    train_size = int(train_ratio * dataset_size)
    val_size = dataset_size - train_size

    print(f"数据集分割: 训练集 {train_size}, 验证集 {val_size}")

    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                                  pin_memory=False)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)

    return train_dataloader, val_dataloader


def create_trainer(model, train_dataloader, val_dataloader, config=None, norm_stats=None):
    if config is None:
        config = {}
    default_config = {
        'device': None, 'log_dir': 'logs_thermal', 'model_dir': 'models_thermal',
        'model_learning_rate': 1e-3, 'weight_learning_rate': 1e-3, 'weight_decay': 1e-5,
    }
    config = {**default_config, **config}

    return ThermalTrainer(
        model=model, train_dataloader=train_dataloader, val_dataloader=val_dataloader,
        device=config['device'], log_dir=config['log_dir'], model_dir=config['model_dir'],
        norm_stats=norm_stats, config=config
    )


if __name__ == "__main__":
    from Net.network_module import ThermoMechanicalNet
    from Dataloader.data_processor_npz_only_t_separate import MultiVariableThermalDatasetPINN

    # 创建数据集
    dataset = MultiVariableThermalDatasetPINN(
        npz_file='F:/code/dataset0314/dataset0321/pinn_dataset_only_t.npz',
        data_ratio=0.01,  # 1%的标签数据
        pde_ratio=0.40,  # 30%的 PDE 配点 # 5% 的PDE配点 # 10% # 20%
    )

    norm_stats = dataset.get_normalization_stats()

    train_dataloader, val_dataloader = split_dataset(dataset=dataset, train_ratio=0.8, batch_size=4096, shuffle=True)

    model = ThermoMechanicalNet(input_dim=8, output_dim=1)

    config = {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'log_dir': 'F:/code/model/logs_thermal_decoupled_0328_0.01_0.40',
        'model_dir': 'F:/code/model/models_thermal_decoupled_0328_0.01_0.40',
        'model_learning_rate': 1e-3,
        'weight_learning_rate': 1e-3,
        'weight_decay': 1e-5
    }

    trainer = create_trainer(model, train_dataloader, val_dataloader, config=config, norm_stats=norm_stats)

    # ==========================================================
    # 断点续训 (Checkpoint Resuming)
    # ==========================================================
    """resume_training = True  # 开关：是否断点续训？
    checkpoint_name = "E:/code/model/models_thermal_decoupled_0328/model_epoch_19.pth"
    target_total_epochs = 100

    if resume_training:
        success = trainer.load_model(checkpoint_name, config=config)
        if success:
            # 计算还需要再跑多少轮
            remaining_epochs = target_total_epochs - trainer.epoch
            if remaining_epochs <= 0:
                print(f"模型已经达到或超过预定的 {target_total_epochs} 轮总训练量，无需继续训练！")
                remaining_epochs = 0
            else:
                print(f"目标总 Epoch 为 {target_total_epochs}，当前将继续训练剩余的 {remaining_epochs} 个 Epoch。")
        else:
            print(f"未能加载历史权重，将从 0 开始完整训练 {target_total_epochs} 个 Epoch。")
            remaining_epochs = target_total_epochs
    else:
        print(f"断点续训未开启，将从头开始全新训练 {target_total_epochs} 个 Epoch。")
        remaining_epochs = target_total_epochs

    if remaining_epochs > 0:
        trainer.train(num_epochs=remaining_epochs, save_interval=1)"""
    trainer.train(num_epochs=100, save_interval=1)
