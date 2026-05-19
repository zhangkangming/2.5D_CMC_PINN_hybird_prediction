import torch
import torch.nn as nn
import os
import time
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter


class ThermoMechanicalDataDrivenTrainer:
    """纯数据驱动热力耦合模型训练器（仅依赖 Data Loss，无任何物理约束）"""

    def __init__(self, model, train_dataloader, val_dataloader, device=None,
                 log_dir="logs_thermal_mechanical_dd", model_dir="models_thermal_mechanical_dd",
                 norm_stats=None, config=None):

        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.norm_stats = norm_stats

        self.config = config if config else {
            'model_learning_rate': 1e-3,
            'weight_decay': 1e-5
        }

        # 纯数据驱动，只使用 MSE 损失
        self.criterion = nn.MSELoss()

        self.log_dir = log_dir
        self.model_dir = model_dir
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)

        self.epoch = 0
        self.best_loss = float('inf')
        self.train_losses = []
        self.val_losses = []

        # 仅保留模型参数优化器
        self.model_optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config['model_learning_rate'],
            weight_decay=self.config['weight_decay']
        )

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.model_optimizer, mode='min', patience=10,
            factor=0.5, verbose=True
        )
        self.writer = SummaryWriter(log_dir)
        self.model.to(self.device)

        print(f"纯数据驱动训练器初始化完成，使用设备: {self.device}")
        print(f"模型参数数量: {self._count_parameters():,}")
        print(f"⚠️ 警告：当前为纯数据驱动模式 (Baseline)，已移除所有物理平衡方程约束！")

    def _count_parameters(self):
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def _train_step(self, inputs, targets):
        """纯数据驱动的前向与反向传播"""
        inputs = inputs.to(self.device)
        targets = targets.to(self.device)

        self.model_optimizer.zero_grad()

        # 前向传播
        outputs = self.model(inputs)

        # 计算 MSE 损失
        loss = self.criterion(outputs, targets)

        # 反向传播与更新
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.model_optimizer.step()

        return loss.item()

    def train_epoch(self):
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_dataloader)

        from tqdm import tqdm
        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {self.epoch + 1} Training")
        for batch_idx, batch_data in enumerate(progress_bar):
            # 由于不再需要物理约束，也不需要传入 masks
            inputs = batch_data['inputs']
            targets = batch_data['outputs']

            batch_loss = self._train_step(inputs, targets)
            total_loss += batch_loss

            progress_bar.set_postfix(
                {'batch_loss': f'{batch_loss:.6f}', 'avg_loss': f'{total_loss / (batch_idx + 1):.6f}'})

        avg_loss = total_loss / num_batches
        return avg_loss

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
        print(f"开始纯数据驱动训练，共 {num_epochs} 个epoch")
        start_time = time.time()

        for epoch in range(self.epoch, self.epoch + num_epochs):
            self.epoch = epoch
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 50)

            epoch_start = time.time()
            train_loss = self.train_epoch()
            epoch_time = time.time() - epoch_start

            val_loss = self.validate()
            self.scheduler.step(val_loss)
            current_lr = self.model_optimizer.param_groups[0]['lr']

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)

            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('LearningRate', current_lr, epoch)

            print(f"训练损失: {train_loss:.6f}")
            print(f"验证损失: {val_loss:.6f}")
            print(f"学习率: {current_lr:.2e}, 时间: {epoch_time:.2f}s")

            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.save_model("best_model_dd.pth")
                print(f"保存最佳Baseline模型，验证损失: {val_loss:.6f}")

            if (epoch + 1) % save_interval == 0:
                self.save_model(f"model_epoch_{epoch + 1}_dd.pth")

        total_time = time.time() - start_time
        print(f"\nBaseline训练完成！总时间: {total_time:.2f}s")
        self.writer.close()

    def save_model(self, filename):
        model_path = os.path.join(self.model_dir, filename)
        torch.save({
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'model_optimizer_state_dict': self.model_optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_loss': self.best_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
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
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.epoch = checkpoint['epoch']
        self.best_loss = checkpoint['best_loss']
        self.norm_stats = checkpoint.get('norm_stats', None)

        return True


def create_thermo_mechanical_dd_trainer(model, train_dataloader, val_dataloader, config=None, norm_stats=None):
    if config is None:
        config = {}

    default_config = {
        'device': None,
        'log_dir': 'logs_thermal_mechanical_dd',
        'model_dir': 'models_thermal_mechanical_dd',
        'model_learning_rate': 1e-3,
        'weight_decay': 1e-5,
    }
    config = {**default_config, **config}

    trainer = ThermoMechanicalDataDrivenTrainer(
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


def split_dataset(dataset, train_ratio=0.8, batch_size=1000, shuffle=True):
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

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=12,
                                  pin_memory=True)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=12,
                                pin_memory=True)

    return train_dataloader, val_dataloader


if __name__ == "__main__":
    from Net.network_module import ThermoMechanicalNet
    from Dataloader.data_processor_npz import MultiVariableThermalDataset

    # 创建数据集
    dataset = MultiVariableThermalDataset(
        npz_file='F:/code/dataset0314/dataset0321/pinn_dataset.npz',
        transform=None,
        target_transform=None,
        sampling_ratio=0.01 ,  # 同样采样10%的数据以控制变量
    )

    norm_stats = dataset.get_normalization_stats()

    train_dataloader, val_dataloader = split_dataset(
        dataset=dataset,
        train_ratio=0.8,
        batch_size=1000,
        shuffle=True
    )

    input_dim = 8
    output_dim = 4
    model = ThermoMechanicalNet(input_dim=input_dim, output_dim=output_dim)

    # 使用带有 _dd 后缀的目录
    config = {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'log_dir': 'F:/code/model/logs_thermal_mechanical_dd_0325',
        'model_dir': 'F:/code/model/models_thermal_mechanical_dd_0325',
        'model_learning_rate': 1e-3,
        'weight_decay': 1e-5
    }

    trainer = create_thermo_mechanical_dd_trainer(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=config,
        norm_stats=norm_stats
    )

    total_epochs = 120
    # 保存的热力耦合模型权重
    checkpoint_name = "F:/code/model/models_thermal_mechanical_dd_0325/model_epoch_9_dd.pth"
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

    # 训练
    # trainer.train(num_epochs=total_epochs, save_interval=1)
