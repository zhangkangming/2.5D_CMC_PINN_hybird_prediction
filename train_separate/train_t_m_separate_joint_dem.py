import torch
import torch.nn as nn
# import numpy as np
import os
import time
from torch.utils.data import DataLoader, random_split, Subset
from torch.utils.tensorboard import SummaryWriter
from physics_constraint_t_m_DEM.physics_constraint_matrix import MatrixPhysicsConstraint
from physics_constraint_t_m_DEM.physics_constraint_warp import WarpPhysicsConstraint
from physics_constraint_t_m_DEM.physics_constraint_weft import WeftPhysicsConstraint


class ThermoMechanicalTrainer:
    """热力耦合模型训练器（PINN-DEM 弱形式能量法：固定权重 + GPU 极速切片）"""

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
            'weight_decay': 1e-4
        }

        self.criterion = nn.MSELoss()

        # 初始化三个区域的热固耦合能量泛函约束 (弱形式 DEM)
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
        self.physics_losses = []

        # =========================================================
        # ★ 固定权重 (用于联合训练 DEM)
        # =========================================================
        self.lambda_data = 1.0
        self.lambda_pde_mech = 0.01  # 力学应变能权重
        self.lambda_pde_heat = 0.01  # 热耗散能权重

        self.model_parameters = list(self.model.parameters())

        self.model_optimizer = torch.optim.Adam(
            self.model_parameters, lr=self.config['model_learning_rate'], weight_decay=self.config['weight_decay']
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.model_optimizer, mode='min', patience=10, factor=0.5, verbose=True
        )
        self.writer = SummaryWriter(log_dir)
        self.model.to(self.device)

        print(f"训练器初始化完成，使用设备: {self.device}")
        print(f"模型参数数量: {self._count_parameters():,}")
        print(f"模式：联合 PINN-DEM (弱形式能量法 + 固定权重 Data={self.lambda_data}, Mech_Energy={self.lambda_pde_mech}, Heat_Energy={self.lambda_pde_heat})")

    def _count_parameters(self):
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def _compute_physics_loss(self, pde_inputs, pde_preds, pde_masks):
        """同时计算三个区域的热耗散能和固体力学应变能（联合 DEM）"""
        mask_matrix = pde_masks['mask_matrix'].to(self.device)
        mask_warp = pde_masks['mask_warp'].to(self.device)
        mask_weft = pde_masks['mask_weft'].to(self.device)

        # 解包获取热耗散能和力学应变能
        heat_energy_matrix, mech_energy_matrix, _, _, _ = self.matrix_constraints.compute_physics_loss(pde_inputs, pde_preds, self.norm_stats)
        heat_energy_warp, mech_energy_warp, _, _, _ = self.warp_constraints.compute_physics_loss(pde_inputs, pde_preds, self.norm_stats)
        heat_energy_weft, mech_energy_weft, _, _, _ = self.weft_constraints.compute_physics_loss(pde_inputs, pde_preds, self.norm_stats)

        # 按掩码进行全域加权平均，计算系统总热耗散能与总势能
        total_mech_energy_loss = (mask_matrix * mech_energy_matrix +
                                  mask_warp * mech_energy_warp +
                                  mask_weft * mech_energy_weft).mean()

        total_heat_energy_loss = (mask_matrix * heat_energy_matrix +
                                  mask_warp * heat_energy_warp +
                                  mask_weft * heat_energy_weft).mean()

        return total_heat_energy_loss, total_mech_energy_loss

    def _train_step(self, batch_data, batch_idx):
        """单次前向与反向传播的极速训练步 (热力联合 DEM 弱形式)"""
        self.model_optimizer.zero_grad()

        # ==================== 1. Data 流 ====================
        data_inputs = batch_data['data_inputs'].to(self.device)
        data_targets = batch_data['data_outputs'].to(self.device)

        data_preds = self.model(data_inputs)
        data_loss = self.criterion(data_preds, data_targets)

        # ==================== 2. Energy 流 (热耗散 + 力学势能) ====================
        pde_inputs = batch_data['pde_inputs'].to(self.device)
        pde_masks = {
            'mask_matrix': batch_data['pde_mask_matrix'],
            'mask_warp': batch_data['pde_mask_warp'],
            'mask_weft': batch_data['pde_mask_weft']
        }

        pde_inputs.requires_grad_(True)
        pde_preds = self.model(pde_inputs)

        # 获取两种能量积分损失
        heat_energy_loss, mech_energy_loss = self._compute_physics_loss(pde_inputs, pde_preds, pde_masks)

        # ==================== 3. 线性加权直接反向传播 ====================
        weighted_data_loss = self.lambda_data * data_loss
        weighted_mech_energy = self.lambda_pde_mech * mech_energy_loss
        weighted_heat_energy = self.lambda_pde_heat * heat_energy_loss

        total_loss = weighted_data_loss + weighted_mech_energy + weighted_heat_energy

        # 在每个 Epoch 的首个 Batch 打印，为论文提供能量量级数据
        if batch_idx == 0:
            print(f"\n--- [Batch 0] 多物理场能量泛函监测 (DEM) ---")
            print(f"数据 MSE 损失     : {data_loss.item():.4e} (权重={self.lambda_data}) -> 实际贡献: {weighted_data_loss.item():.4e}")
            print(f"热传导耗散能积分  : {heat_energy_loss.item():.4e} (权重={self.lambda_pde_heat}) -> 实际贡献: {weighted_heat_energy.item():.4e}")
            print(f"固体力学势能积分  : {mech_energy_loss.item():.4e} (权重={self.lambda_pde_mech}) -> 实际贡献: {weighted_mech_energy.item():.4e}")
            print(f"--------------------------------------------")

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model_parameters, max_norm=1.0)
        self.model_optimizer.step()

        return data_loss.item(), total_loss.item(), heat_energy_loss.item(), mech_energy_loss.item()

    def train_epoch(self):
        dataset_wrapper = self.train_dataloader.dataset
        if isinstance(dataset_wrapper, Subset):
            actual_dataset = dataset_wrapper.dataset
        else:
            actual_dataset = dataset_wrapper

        if hasattr(actual_dataset, 'resample_pde'):
            actual_dataset.resample_pde()
            print(" [PDE Resampled] 本 Epoch PDE 配点已刷新，保证全空间遍历。")

        self.model.train()
        total_data_loss = 0.0
        total_loss = 0.0
        total_mech_energy_loss = 0.0
        total_heat_energy_loss = 0.0

        batch_size = self.train_dataloader.batch_size
        num_pde = actual_dataset.num_pde
        num_data = actual_dataset.num_data
        num_batches = max(1, num_pde // batch_size)

        pde_perm = torch.randperm(num_pde, device=self.device)
        train_indices_tensor = torch.tensor(range(num_data), device=self.device)

        from tqdm import tqdm
        progress_bar = tqdm(range(num_batches), desc=f"Epoch {self.epoch + 1} Training")

        for i in progress_bar:
            pde_idx = pde_perm[i * batch_size: (i + 1) * batch_size]

            rand_idx = torch.randint(0, num_data, (batch_size,), device=self.device)
            safe_data_idx = train_indices_tensor[rand_idx] % num_data

            batch_data = {
                'data_inputs': actual_dataset.data_inputs_tensor[safe_data_idx],
                'data_outputs': actual_dataset.data_outputs_tensor[safe_data_idx],
                'pde_inputs': actual_dataset.pde_inputs_tensor[pde_idx],
                'pde_mask_matrix': actual_dataset.pde_mask_matrix[pde_idx],
                'pde_mask_warp': actual_dataset.pde_mask_warp[pde_idx],
                'pde_mask_weft': actual_dataset.pde_mask_weft[pde_idx]
            }

            # 接收能量泛函损失
            data_loss, batch_loss, heat_energy_loss, mech_energy_loss = self._train_step(batch_data, i)

            total_data_loss += data_loss
            total_loss += batch_loss
            total_heat_energy_loss += heat_energy_loss
            total_mech_energy_loss += mech_energy_loss

            progress_bar.set_postfix({
                'MSE': f'{data_loss:.5f}',
                'HeatDEM': f'{heat_energy_loss:.2e}',
                'MechDEM': f'{mech_energy_loss:.2e}'
            })

        return (total_loss / num_batches, total_data_loss / num_batches,
                total_heat_energy_loss / num_batches, total_mech_energy_loss / num_batches)

    def validate(self):
        self.model.eval()
        total_loss = 0.0

        dataset_wrapper = self.val_dataloader.dataset
        if isinstance(dataset_wrapper, Subset):
            actual_dataset = dataset_wrapper.dataset
        else:
            actual_dataset = dataset_wrapper

        num_val_data = len(self.val_dataloader.dataset)
        batch_size = self.val_dataloader.batch_size
        num_batches = max(1, num_val_data // batch_size)

        val_start_idx = actual_dataset.num_data - num_val_data

        with torch.no_grad():
            for i in range(num_batches):
                start = val_start_idx + i * batch_size
                end = min(val_start_idx + (i + 1) * batch_size, actual_dataset.num_data)

                inputs = actual_dataset.data_inputs_tensor[start:end]
                targets = actual_dataset.data_outputs_tensor[start:end]

                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                total_loss += loss.item()

        return total_loss / num_batches

    def train(self, num_epochs, save_interval=1):
        print(f"开始极速固定权重【热力联合 PINN-DEM 弱形式】训练，共 {num_epochs} 个 epoch")
        start_time = time.time()

        for epoch in range(self.epoch, self.epoch + num_epochs):
            self.epoch = epoch
            epoch_start = time.time()

            # 接收能量损失
            train_loss, train_data_loss, avg_heat_energy, avg_mech_energy = self.train_epoch()
            epoch_time = time.time() - epoch_start

            val_loss = self.validate()
            self.scheduler.step(val_loss)
            current_lr = self.model_optimizer.param_groups[0]['lr']

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.data_losses.append(train_data_loss)
            self.physics_losses.append(avg_mech_energy) # 如果需要，可拆分保存

            # Tensorboard 标签更名为 DEM 能量
            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('Loss/train_data_MSE', train_data_loss, epoch)
            self.writer.add_scalar('Loss/heat_energy_DEM', avg_heat_energy, epoch)
            self.writer.add_scalar('Loss/mech_energy_DEM', avg_mech_energy, epoch)
            self.writer.add_scalar('LearningRate', current_lr, epoch)

            print(f"Epoch {epoch + 1:03d} | Train Total: {train_loss:.6f} | Data MSE: {train_data_loss:.6f}")
            print(f"          | Heat DEM: {avg_heat_energy:.4e} | Mech DEM: {avg_mech_energy:.4e} | Val MSE: {val_loss:.6f} | Time: {epoch_time:.2f}s")

            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.save_model("best_model.pth")

            if (epoch + 1) % save_interval == 0:
                self.save_model(f"model_epoch_{epoch + 1}.pth")

        print(f"\n训练完成！总时间: {time.time() - start_time:.2f}s")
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

    def load_model(self, filename, config=None):
        model_path = os.path.join(self.model_dir, filename)
        if not os.path.exists(model_path): return False
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model_optimizer.load_state_dict(checkpoint['model_optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint.get('scheduler_state_dict', self.scheduler.state_dict()))
        self.epoch = checkpoint.get('epoch', 0)
        self.best_loss = checkpoint.get('best_loss', float('inf'))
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

    # 创建双数据流数据集
    dataset = ThermoMechanicalDatasetPINN(
        npz_file='F:/code/dataset0314/dataset0321/pinn_dataset.npz',
        data_ratio=0.01, # 数据监督点
        pde_ratio=0.30 # PDE配点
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
        'log_dir': 'F:/code/model_joint/logs_t_m_joint_0409_0.01_0.30_dem',
        'model_dir': 'F:/code/model_joint/models_t_m_joint_0409_0.01_0.30_dem',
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
    total_epochs = 60
    """resume_training = True
    checkpoint_name = "F:/code/model/models_t_m_decoupled_0402_0.01_no_min_max/model_epoch_1.pth"  # 填入需要恢复的权重文件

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
        print(" 已经达到预定的训练轮数，无需训练！")"""

    trainer.train(num_epochs=60, save_interval=1)
