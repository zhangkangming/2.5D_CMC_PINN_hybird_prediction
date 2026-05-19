import torch
import torch.nn as nn
import os
import time
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter


class ThermoMechanicalTrainerDNN:
    """纯数据驱动模型训练器 (Baseline)"""

    def __init__(self, model, train_dataloader, val_dataloader, device=None,
                 log_dir="logs_tm_dnn", model_dir="models_tm_dnn",
                 norm_stats=None, config=None):

        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.norm_stats = norm_stats

        self.config = config if config else {
            'model_learning_rate': 1e-3,
            'weight_decay': 1e-4
        }

        self.criterion = nn.MSELoss()

        self.log_dir = log_dir
        self.model_dir = model_dir
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)

        self.epoch = 0
        self.best_loss = float('inf')

        self.model_parameters = list(self.model.parameters())
        self.model_optimizer = torch.optim.Adam(
            self.model_parameters, lr=self.config['model_learning_rate'], weight_decay=self.config['weight_decay']
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.model_optimizer, mode='min', patience=10, factor=0.5, verbose=True
        )
        self.writer = SummaryWriter(log_dir)
        self.model.to(self.device)

        print(f" DNN 基线训练器初始化完成，使用设备: {self.device}")
        print(f"   -> 模型参数数量: {self._count_parameters()}")
        print(f"   -> 模式: 纯数据监督驱动 (无物理方程约束)")

    def _count_parameters(self):
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def _train_step(self, batch_data):
        self.model_optimizer.zero_grad()

        # 仅有单流 Data 前向传播
        inputs = batch_data['inputs'].to(self.device)
        targets = batch_data['outputs'].to(self.device)

        preds = self.model(inputs)
        loss = self.criterion(preds, targets)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model_parameters, max_norm=1.0)
        self.model_optimizer.step()

        return loss.item()

    def train_epoch(self):
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_dataloader)

        from tqdm import tqdm
        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {self.epoch + 1} Training")
        for batch_data in progress_bar:
            batch_loss = self._train_step(batch_data)
            total_loss += batch_loss
            progress_bar.set_postfix({'MSE_Loss': f'{batch_loss:.6f}'})

        return total_loss / num_batches

    def validate(self):
        self.model.eval()
        total_loss = 0.0
        num_batches = len(self.val_dataloader)

        with torch.no_grad():
            for batch_data in self.val_dataloader:
                inputs = batch_data['inputs'].to(self.device)
                targets = batch_data['outputs'].to(self.device)
                preds = self.model(inputs)
                loss = self.criterion(preds, targets)
                total_loss += loss.item()

        return total_loss / num_batches

    def train(self, num_epochs, save_interval=20):
        print(f" 开始 DNN 基线训练，共 {num_epochs} 个 epoch")
        start_time = time.time()

        for epoch in range(self.epoch, self.epoch + num_epochs):
            self.epoch = epoch
            epoch_start = time.time()

            train_loss = self.train_epoch()
            val_loss = self.validate()

            self.scheduler.step(val_loss)
            current_lr = self.model_optimizer.param_groups[0]['lr']
            epoch_time = time.time() - epoch_start

            self.writer.add_scalar('Loss/train_MSE', train_loss, epoch)
            self.writer.add_scalar('Loss/val_MSE', val_loss, epoch)
            self.writer.add_scalar('LearningRate', current_lr, epoch)

            print(
                f"Epoch {epoch + 1:03d} | Train MSE: {train_loss:.6f} | Val MSE: {val_loss:.6f} | Time: {epoch_time:.2f}s")

            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.save_model("best_model.pth")

            if (epoch + 1) % save_interval == 0:
                self.save_model(f"model_epoch_{epoch + 1}.pth")

        print(f"\n 训练完成！总时间: {time.time() - start_time:.2f}s")
        self.writer.close()

    def save_model(self, filename):
        model_path = os.path.join(self.model_dir, filename)
        torch.save({
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'model_optimizer_state_dict': self.model_optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_loss': self.best_loss,
            'norm_stats': self.norm_stats
        }, model_path)


# ==========================================================
# 辅助函数区
# ==========================================================
def split_dataset(dataset, train_ratio=0.8, batch_size=5000, shuffle=True):
    """分割数据集，供 DNN 训练使用"""
    dataset_size = len(dataset)
    train_size = int(train_ratio * dataset_size)
    val_size = dataset_size - train_size

    print(f"数据集分割: 训练集 {train_size}, 验证集 {val_size}")

    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # ★ 注意：因为 Dataset 内部数据通常已设为 Tensor 并存入 GPU，必须设置 num_workers=0
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_dataloader, val_dataloader


def create_dnn_trainer(model, train_dataloader, val_dataloader, config=None, norm_stats=None):
    """DNN 训练器工厂函数"""
    if config is None:
        config = {}
    default_config = {
        'device': None, 'log_dir': 'logs_tm_dnn', 'model_dir': 'models_tm_dnn',
        'model_learning_rate': 1e-3, 'weight_decay': 1e-5,
    }
    config = {**default_config, **config}

    return ThermoMechanicalTrainerDNN(
        model=model, train_dataloader=train_dataloader, val_dataloader=val_dataloader,
        device=config['device'], log_dir=config['log_dir'], model_dir=config['model_dir'],
        norm_stats=norm_stats, config=config
    )


# ==========================================================
# 主程序控制中枢
# ==========================================================
if __name__ == "__main__":
    from Net.network_module import ThermoMechanicalNet
    from Dataloader.data_processor_t_m_datadriven import ThermoMechanicalDatasetDNN

    print("=" * 50)
    print("初始化纯数据驱动 (DNN) 基线模型数据...")
    dataset = ThermoMechanicalDatasetDNN(
        npz_file='E:/code/dataset0314/dataset0321/pinn_dataset.npz',
        data_ratio=0.01  # 极限稀疏数据量 1%
    )

    norm_stats = dataset.get_normalization_stats()

    train_dataloader, val_dataloader = split_dataset(
        dataset=dataset,
        train_ratio=0.8,
        batch_size=4096,
        shuffle=True
    )

    # 创建网络模型 (输入8维：坐标3+区域1+参数4，输出4维：T, u, v, w)
    model = ThermoMechanicalNet(input_dim=8, output_dim=4)

    # 配置参数
    config = {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'log_dir': 'E:/code/model/logs_t_m_dd_0.01',
        'model_dir': 'E:/code/model/models_t_m_dd_0.01',
        'model_learning_rate': 1e-3,
        'weight_decay': 1e-5
    }

    # 创建纯数据驱动训练器
    trainer = create_dnn_trainer(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=config,
        norm_stats=norm_stats
    )

    total_epochs = 400
    """resume_training = True
    checkpoint_name = "model_epoch_100.pth"  # 填入你需要恢复的权重文件名

    if resume_training:
        # 如果 trainer 类中有 load_model 函数则尝试加载
        if hasattr(trainer, 'load_model'):
            success = trainer.load_model(checkpoint_name, config=config)
            if success:
                remaining_epochs = total_epochs - trainer.epoch
                print(f"\n[*] 成功加载断点，目标总 Epoch: {total_epochs}，将继续训练 {remaining_epochs} 个 Epoch。")
            else:
                remaining_epochs = total_epochs
                print(f"\n[*] 未找到权重，将全新开始训练 {remaining_epochs} 个 Epoch。")
        else:
            remaining_epochs = total_epochs
    else:
        remaining_epochs = total_epochs

    # 8. 执行训练
    if remaining_epochs > 0:
        # DNN 的速度极快，可以适度拉长 save_interval
        trainer.train(num_epochs=remaining_epochs, save_interval=1)
    else:
        print(" 已经达到预定的训练轮数，无需重复训练！")"""

    trainer.train(num_epochs=total_epochs, save_interval=20)
