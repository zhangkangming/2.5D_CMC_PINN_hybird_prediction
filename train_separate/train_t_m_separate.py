import torch
import torch.nn as nn
import numpy as np
import os
import time
from torch.utils.data import DataLoader, random_split, Subset
from torch.utils.tensorboard import SummaryWriter
from physics_constraint_m.physics_constraint_matrix import MatrixPhysicsConstraint
from physics_constraint_m.physics_constraint_warp import WarpPhysicsConstraint
from physics_constraint_m.physics_constraint_weft import WeftPhysicsConstraint


class ThermoMechanicalTrainer:
    """热力耦合模型训练器（基于 Data/PDE 解耦架构）"""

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

        # 初始化三个区域的固体力学平衡方程约束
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

        # 仅保留数据损失和力学平衡方程损失的自适应权重 (Min-Max)
        self.lambda_pde_balance_eq = nn.Parameter(torch.tensor(1.0, device=self.device))
        self.lambda_data = nn.Parameter(torch.tensor(1.0, device=self.device))

        self.model_parameters = list(self.model.parameters())
        self.weight_parameters = [self.lambda_pde_balance_eq, self.lambda_data]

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
        print(f"模型参数数量: {self._count_parameters():,}")
        print(f"物理约束：三个区域的固体力学平衡方程 (Data/PDE 双流解耦架构)")

    def _count_parameters(self):
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def _get_positive_weights(self):
        lambda_pde_balance_eq = torch.nn.functional.softplus(self.lambda_pde_balance_eq)
        lambda_data = torch.nn.functional.softplus(self.lambda_data)
        return lambda_pde_balance_eq, lambda_data

    def _compute_physics_loss(self, pde_inputs, pde_preds, pde_masks):
        """仅计算三个区域的固体力学物理损失（强形式）"""
        mask_matrix = pde_masks['mask_matrix'].to(self.device)
        mask_warp = pde_masks['mask_warp'].to(self.device)
        mask_weft = pde_masks['mask_weft'].to(self.device)

        balance_eq_loss_matrix, _, _, _ = self.matrix_constraints.compute_physics_loss(pde_inputs, pde_preds,
                                                                                       self.norm_stats)
        balance_eq_loss_warp, _, _, _ = self.warp_constraints.compute_physics_loss(pde_inputs, pde_preds,
                                                                                   self.norm_stats)
        balance_eq_loss_weft, _, _, _ = self.weft_constraints.compute_physics_loss(pde_inputs, pde_preds,
                                                                                   self.norm_stats)

        balance_eq_loss = (mask_matrix * balance_eq_loss_matrix +
                           mask_warp * balance_eq_loss_warp +
                           mask_weft * balance_eq_loss_weft).mean()

        return balance_eq_loss

    def _train_step(self, batch_data, batch_idx):
        """Data 与 PDE 双流解耦的单步训练 (含 Min-Max 权重优化)"""
        self.model_optimizer.zero_grad()
        self.weight_optimizer.zero_grad()

        # ==================== 1. Data 流 (监督数据, 用于锚定刚体位移和边界) ====================
        data_inputs = batch_data['data_inputs'].to(self.device)
        data_targets = batch_data['data_outputs'].to(self.device)

        data_preds = self.model(data_inputs)
        data_loss = self.criterion(data_preds, data_targets)

        # ==================== 2. PDE 流 (物理配点, 求解二阶力学平衡残差) ====================
        pde_inputs = batch_data['pde_inputs'].to(self.device)
        pde_masks = {
            'mask_matrix': batch_data['pde_mask_matrix'],
            'mask_warp': batch_data['pde_mask_warp'],
            'mask_weft': batch_data['pde_mask_weft']
        }

        pde_inputs.requires_grad_(True)
        pde_preds = self.model(pde_inputs)
        balance_eq_loss = self._compute_physics_loss(pde_inputs, pde_preds, pde_masks)

        # ==================== 3. 极小极大权重优化 (Phase 1: 最小化模型参数) ====================
        lambda_pde_balance_eq, lambda_data = self._get_positive_weights()
        weighted_data_loss = lambda_data * data_loss
        weighted_balance_eq_loss = lambda_pde_balance_eq * balance_eq_loss

        total_loss_model = weighted_data_loss + weighted_balance_eq_loss
        weight_regularization = 0.5 * (lambda_data ** 2 + lambda_pde_balance_eq ** 2)
        min_max_objective = total_loss_model - weight_regularization

        min_max_objective.backward(retain_graph=True)
        torch.nn.utils.clip_grad_norm_(self.model_parameters, max_norm=1.0)
        self.model_optimizer.step()

        # ==================== 4. 极小极大权重优化 (Phase 2: 最大化权重参数) ====================
        self.model_optimizer.zero_grad()
        self.weight_optimizer.zero_grad()

        # 重新前向传播以获取最新损失
        data_preds_new = self.model(data_inputs)
        data_loss_new = self.criterion(data_preds_new, data_targets)

        pde_preds_new = self.model(pde_inputs)
        balance_eq_loss_new = self._compute_physics_loss(pde_inputs, pde_preds_new, pde_masks)

        weighted_data_loss_new = lambda_data * data_loss_new
        weighted_balance_eq_loss_new = lambda_pde_balance_eq * balance_eq_loss_new
        total_loss_model_new = weighted_data_loss_new + weighted_balance_eq_loss_new

        weight_objective = -(total_loss_model_new - weight_regularization)
        if not isinstance(weight_objective, torch.Tensor):
            weight_objective = torch.tensor(weight_objective, device=self.device, requires_grad=True)

        weight_objective.backward()
        self.weight_optimizer.step()

        return data_loss.item(), total_loss_model.item(), lambda_pde_balance_eq.item(), lambda_data.item(), balance_eq_loss.item()

    def train_epoch(self):
        # 1. 拨开 Dataset 包装层
        dataset_wrapper = self.train_dataloader.dataset
        if isinstance(dataset_wrapper, Subset):
            actual_dataset = dataset_wrapper.dataset
        else:
            actual_dataset = dataset_wrapper

        # 2. 触发 PDE 重采样
        if hasattr(actual_dataset, 'resample_pde'):
            actual_dataset.resample_pde()

        self.model.train()
        total_data_loss = 0.0
        total_loss = 0.0
        total_balance_eq_loss = 0.0

        batch_size = self.train_dataloader.batch_size
        num_pde = actual_dataset.num_pde
        num_data = actual_dataset.num_data
        num_batches = max(1, num_pde // batch_size)

        pde_perm = torch.randperm(num_pde, device=self.device)
        train_indices_tensor = torch.tensor(range(num_data), device=self.device)

        epoch_physics_weights = []
        epoch_lambda_data = []

        from tqdm import tqdm
        progress_bar = tqdm(range(num_batches), desc=f"Epoch {self.epoch + 1} Training")

        for i in progress_bar:
            # 切割 PDE 索引
            pde_idx = pde_perm[i * batch_size: (i + 1) * batch_size]

            # 抽取 Data 索引
            rand_idx = torch.randint(0, num_data, (batch_size,), device=self.device)
            safe_data_idx = train_indices_tensor[rand_idx] % num_data

            # 瞬间组装 Batch
            batch_data = {
                'data_inputs': actual_dataset.data_inputs_tensor[safe_data_idx],
                'data_outputs': actual_dataset.data_outputs_tensor[safe_data_idx],
                'pde_inputs': actual_dataset.pde_inputs_tensor[pde_idx],
                'pde_mask_matrix': actual_dataset.pde_mask_matrix[pde_idx],
                'pde_mask_warp': actual_dataset.pde_mask_warp[pde_idx],
                'pde_mask_weft': actual_dataset.pde_mask_weft[pde_idx]
            }

            # 执行极小极大对抗训练步
            data_loss, batch_loss, physics_weight, lambda_data, balance_eq_loss = self._train_step(batch_data, i)

            total_data_loss += data_loss
            total_loss += batch_loss
            total_balance_eq_loss += balance_eq_loss
            epoch_physics_weights.append(physics_weight)
            epoch_lambda_data.append(lambda_data)

            progress_bar.set_postfix({
                'MSE': f'{data_loss:.5f}',
                'PDE': f'{balance_eq_loss:.5f}',
                'W_PDE': f'{physics_weight:.2f}'
            })

        return (total_loss / num_batches, total_data_loss / num_batches,
                np.mean(epoch_physics_weights), np.mean(epoch_lambda_data), total_balance_eq_loss / num_batches)

    def validate(self):
        """验证时也使用极速 GPU 切片，并加入取模保护"""
        self.model.eval()
        total_loss = 0.0

        dataset_wrapper = self.val_dataloader.dataset
        if isinstance(dataset_wrapper, Subset):
            val_indices = dataset_wrapper.indices
            actual_dataset = dataset_wrapper.dataset
        else:
            val_indices = range(dataset_wrapper.num_data)
            actual_dataset = dataset_wrapper

        val_indices_tensor = torch.tensor(val_indices, device=self.device)
        num_val_data = len(val_indices_tensor)
        batch_size = self.val_dataloader.batch_size
        num_batches = max(1, num_val_data // batch_size)

        with torch.no_grad():
            for i in range(num_batches):
                start = i * batch_size
                end = min((i + 1) * batch_size, num_val_data)

                raw_val_idx = val_indices_tensor[start:end]
                safe_val_idx = raw_val_idx % actual_dataset.num_data

                inputs = actual_dataset.data_inputs_tensor[safe_val_idx]
                targets = actual_dataset.data_outputs_tensor[safe_val_idx]

                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                total_loss += loss.item()

        return total_loss / num_batches

    def train(self, num_epochs, save_interval=20):
        print(f"开始解耦架构训练，共 {num_epochs} 个 epoch")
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

            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('Loss/train_data_MSE', train_data_loss, epoch)
            self.writer.add_scalar('Loss/balance_eq', avg_balance_eq_loss, epoch)
            self.writer.add_scalar('LearningRate', current_lr, epoch)
            self.writer.add_scalar('Lambda/data', avg_lambda_data, epoch)
            self.writer.add_scalar('Lambda/balance_eq', avg_physics_weight, epoch)

            print(f"训练总损失: {train_loss:.6f} (数据 MSE: {train_data_loss:.6f})")
            print(f"验证损失: {val_loss:.6f}")
            print(f"力学平衡残差: {avg_balance_eq_loss:.6f}")
            print(f"PDE权重: {avg_physics_weight:.4f}, Data权重: {avg_lambda_data:.4f}, 时间: {epoch_time:.2f}s")

            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.save_model("best_model.pth")
                print(f"⭐ 保存最佳模型，验证损失: {val_loss:.6f}")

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
            self.lambda_pde_balance_eq = nn.Parameter(
                checkpoint['lambda_pde_balance_eq'].clone().detach().to(self.device), requires_grad=True)
        if 'lambda_data' in checkpoint:
            self.lambda_data = nn.Parameter(checkpoint['lambda_data'].clone().detach().to(self.device),
                                            requires_grad=True)

        if 'norm_stats' in checkpoint:
            self.norm_stats = checkpoint['norm_stats']
            self.matrix_constraints.norm_stats = self.norm_stats
            self.warp_constraints.norm_stats = self.norm_stats
            self.weft_constraints.norm_stats = self.norm_stats

        # 支持动态更新学习率
        if config is not None:
            for param_group in self.model_optimizer.param_groups:
                if 'model_learning_rate' in config:
                    param_group['lr'] = config['model_learning_rate']
                if 'weight_decay' in config:
                    param_group['weight_decay'] = config['weight_decay']

        return True


# ==========================================================
# 辅助函数区
# ==========================================================
def split_dataset(dataset, train_ratio=0.8, batch_size=4096, shuffle=True):
    dataset_size = len(dataset)
    train_size = int(train_ratio * dataset_size)
    val_size = dataset_size - train_size

    print(f"数据集分割: 训练集 {train_size}, 验证集 {val_size}")

    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    #  Dataset 内部数据全量储存在 GPU，设置 num_workers=0
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_dataloader, val_dataloader


def create_thermo_mechanical_trainer(model, train_dataloader, val_dataloader, config=None, norm_stats=None):
    if config is None:
        config = {}
    default_config = {
        'device': None, 'log_dir': 'logs_tm', 'model_dir': 'models_tm',
        'model_learning_rate': 1e-3, 'weight_learning_rate': 1e-3, 'weight_decay': 1e-5,
    }
    config = {**default_config, **config}

    return ThermoMechanicalTrainer(
        model=model, train_dataloader=train_dataloader, val_dataloader=val_dataloader,
        device=config['device'], log_dir=config['log_dir'], model_dir=config['model_dir'],
        norm_stats=norm_stats, config=config
    )


# ==========================================================
# 主程序
# ==========================================================
if __name__ == "__main__":
    from Net.network_module import ThermoMechanicalNet
    from Dataloader.data_processor_npz_separate import ThermoMechanicalDatasetPINN

    # 创建双数据流数据集 (1% Data 锚定刚体位移，10% PDE 约束全场)
    dataset = ThermoMechanicalDatasetPINN(
        npz_file='F:/code/dataset0314/dataset0321/pinn_dataset.npz',
        data_ratio=0.01,
        pde_ratio=0.10
    )

    norm_stats = dataset.get_normalization_stats()

    train_dataloader, val_dataloader = split_dataset(
        dataset=dataset,
        train_ratio=0.8,
        batch_size=4096,
        shuffle=True
    )

    model = ThermoMechanicalNet(input_dim=8, output_dim=4)

    config = {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'log_dir': 'F:/code/model/logs_t_m_decoupled_0402_0.01',
        'model_dir': 'F:/code/model/models_t_m_decoupled_0402_0.01',
        'model_learning_rate': 1e-3,
        'weight_learning_rate': 1e-3,
        'weight_decay': 1e-5
    }

    trainer = create_thermo_mechanical_trainer(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=config,
        norm_stats=norm_stats
    )

    # 断点续训控制
    total_epochs = 120
    resume_training = True
    checkpoint_name = "F:/code/model/models_t_m_decoupled_0402_0.01/model_epoch_50.pth"  # 填入需要恢复的权重文件

    if resume_training:
        success = trainer.load_model(checkpoint_name, config=config)
        if success:
            remaining_epochs = total_epochs - trainer.epoch
            print(f"\n[*] 成功加载断点，目标总 Epoch: {total_epochs}，将继续训练 {remaining_epochs} 个 Epoch。")
        else:
            remaining_epochs = total_epochs
            print(f"\n[*] 未找到权重，将全新开始训练 {remaining_epochs} 个 Epoch。")
    else:
        remaining_epochs = total_epochs

    if remaining_epochs > 0:
        trainer.train(num_epochs=remaining_epochs, save_interval=1)
    else:
        print(" 已经达到预定的训练轮数，无需训练！")

    # trainer.train(num_epochs=60, save_interval=1)
