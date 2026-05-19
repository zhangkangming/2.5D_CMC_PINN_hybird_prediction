import torch
import torch.nn as nn
import numpy as np
import os
import time
from torch.utils.tensorboard import SummaryWriter


class DataDrivenTrainer:
    """纯数据驱动的神经网络训练器"""

    def __init__(self, model, train_dataloader, val_dataloader, device=None,
                 log_dir="logs_data_driven", model_dir="models_data_driven",
                 norm_stats=None, config=None):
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
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.norm_stats = norm_stats

        # 简化配置，专注于数据拟合
        self.config = config if config else {
            'learning_rate': 1e-3,
            'weight_decay': 1e-4,
            'grad_clip': 1.0
        }

        # 使用MSE损失函数
        self.criterion = nn.MSELoss()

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

        # 简化的优化器（只优化模型参数）
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config['learning_rate'],
            weight_decay=self.config['weight_decay']
        )

        # 学习率调度器
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=10, factor=0.5, verbose=True
        )

        # TensorBoard记录器
        self.writer = SummaryWriter(log_dir)

        # 将模型移动到设备
        self.model.to(self.device)

        print(f"纯数据驱动训练器初始化完成，使用设备: {self.device}")
        print(f"模型参数数量: {self._count_parameters():,}")
        print(f"训练批次数/epoch: {len(self.train_dataloader)}")
        print(f"验证批次数: {len(self.val_dataloader)}")
        print(f"训练模式: 纯数据驱动，无物理约束")

    def _count_parameters(self):
        """计算模型参数数量"""
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def _train_step(self, inputs, targets):
        """单个训练步骤（简化版，只关注数据拟合）"""
        inputs = inputs.to(self.device)
        targets = targets.to(self.device)

        # 清空梯度
        self.optimizer.zero_grad()

        # 前向传播
        outputs = self.model(inputs)

        # 计算数据损失（只关注数据拟合）
        data_loss = self.criterion(outputs, targets)

        # 反向传播
        data_loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.config['grad_clip'])

        # 优化器步骤
        self.optimizer.step()

        return data_loss.item()

    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_dataloader)

        from tqdm import tqdm
        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {self.epoch + 1} Training")

        for batch_idx, batch_data in enumerate(progress_bar):
            # 从批次数据中提取输入和目标
            inputs = batch_data['inputs']
            targets = batch_data['outputs']

            # 执行训练步骤
            batch_loss = self._train_step(inputs, targets)
            total_loss += batch_loss

            # 更新进度条描述
            progress_bar.set_postfix({
                'batch_loss': f'{batch_loss:.6f}',
                'avg_loss': f'{total_loss / (batch_idx + 1):.6f}'
            })

        # 计算平均epoch损失
        avg_loss = total_loss / num_batches
        return avg_loss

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
        print(f"开始纯数据驱动训练，共 {num_epochs} 个epoch")
        print(f"训练模式: 标准DataLoader + 验证集")
        print(f"损失函数: MSE (只关注数据拟合)")

        start_time = time.time()

        for epoch in range(self.epoch, self.epoch + num_epochs):
            self.epoch = epoch

            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 50)

            # 训练一个epoch
            epoch_start = time.time()
            train_loss = self.train_epoch()
            epoch_time = time.time() - epoch_start

            # 验证
            val_loss = self.validate()

            # 学习率调整
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']

            # 记录损失
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)

            # 记录到TensorBoard
            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('LearningRate', current_lr, epoch)

            # 打印训练信息
            print(f"训练损失: {train_loss:.6f}")
            print(f"验证损失: {val_loss:.6f}")
            print(f"学习率: {current_lr:.2e}, 时间: {epoch_time:.2f}s")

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
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_loss': self.best_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'norm_stats': self.norm_stats
        }, model_path)

        print(f"模型已保存到: {model_path}")

    def load_model(self, filename, config=None):
        """加载模型"""
        model_path = os.path.join(self.model_dir, filename)

        if not os.path.exists(model_path):
            print(f"模型文件不存在: {model_path}")
            return False

        checkpoint = torch.load(model_path, map_location=self.device)

        # 加载模型状态
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        # 加载训练状态
        self.epoch = checkpoint['epoch']
        self.best_loss = checkpoint['best_loss']
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        self.norm_stats = checkpoint.get('norm_stats', None)

        print(f"模型已从 {model_path} 加载")
        print(f"恢复训练从 epoch {self.epoch + 1} 开始，最佳损失: {self.best_loss:.6f}")

        # 更新配置
        if config is not None:
            print("已更新训练配置:")
            for key, value in config.items():
                print(f"  {key}: {value}")

            if 'learning_rate' in config:
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = config['learning_rate']

            if 'weight_decay' in config:
                for param_group in self.optimizer.param_groups:
                    param_group['weight_decay'] = config['weight_decay']

        return True

    def predict(self, inputs, denormalize=True):
        """模型预测"""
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
        """在指定数据加载器上评估模型"""
        self.model.eval()
        total_loss = 0.0
        num_batches = len(dataloader)

        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for batch_data in dataloader:
                inputs = batch_data['inputs'].to(self.device)
                targets = batch_data['outputs'].to(self.device)

                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                total_loss += loss.item()

                # 收集预测和目标
                all_predictions.append(outputs.cpu().numpy())
                all_targets.append(targets.cpu().numpy())

        # 合并所有批次
        predictions = np.vstack(all_predictions)
        targets = np.vstack(all_targets)

        # 反归一化
        if denormalize and self.norm_stats is not None:
            output_mean = self.norm_stats['output_mean']
            output_std = self.norm_stats['output_std']
            predictions = predictions * output_std + output_mean
            targets = targets * output_std + output_mean

        avg_loss = total_loss / num_batches
        return avg_loss, predictions, targets


def create_data_driven_trainer(model, train_dataloader, val_dataloader, config=None, norm_stats=None):
    """
    创建纯数据驱动训练器函数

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
        'log_dir': 'logs_data_driven',
        'model_dir': 'models_data_driven',
        'learning_rate': 1e-3,
        'weight_decay': 1e-4,
        'grad_clip': 1.0,
    }

    # 更新配置
    config = {**default_config, **config}

    # 创建训练器
    trainer = DataDrivenTrainer(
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
    from torch.utils.data import random_split, DataLoader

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
        batch_size=6000,
        shuffle=True
    )

    # 创建模型（输入维度：坐标x,y,z + 纬纱长度 = 4，输出维度：温度+位移 = 4）
    input_dim = 4
    output_dim = 4
    model = ThermoMechanicalNet(input_dim=input_dim, output_dim=output_dim)

    config = {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'log_dir': 'logs_data_driven',
        'model_dir': 'models_data_driven',
        'learning_rate': 1e-3,
        'weight_decay': 1e-4,
        'grad_clip': 1.0,
    }

    # 创建训练器
    trainer = create_data_driven_trainer(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=config,
        norm_stats=norm_stats
    )

    # 开始训练
    trainer.train(num_epochs=500, save_interval=20)
