import os
import time
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, random_split, Subset
from torch.utils.tensorboard import SummaryWriter

from physics_constraint_t_DEM.physics_warp_t_dem import WarpPhysicsConstraints
from physics_constraint_t_DEM.physics_weft_t_dem import WeftPhysicsConstraints
from physics_constraint_t_DEM.physics_matrix_t_dem import MatrixPhysicsConstraints


class ThermalTrainer:
    """热传导模型训练器 (基于 Data/PDE 解耦架构 + DEM 固定权重法 + 外推整场验证)"""

    def __init__(
        self,
        model,
        train_dataloader,
        val_dataloader,
        device=None,
        log_dir="logs_thermal",
        model_dir="models_thermal",
        norm_stats=None,
        config=None,
        external_val_npz_files=None,   # 新增：外推整场验证样本
    ):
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

        # 初始化三个区域的热传导物理约束 (DEM能量法)
        self.matrix_constraints = MatrixPhysicsConstraints(model=self.model, device=self.device, norm_stats=norm_stats)
        self.warp_constraints = WarpPhysicsConstraints(model=self.model, device=self.device, norm_stats=norm_stats)
        self.weft_constraints = WeftPhysicsConstraints(model=self.model, device=self.device, norm_stats=norm_stats)

        self.log_dir = log_dir
        self.model_dir = model_dir
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)

        self.epoch = 0
        self.best_loss = float('inf')                # 稀疏点验证 MSE 最优
        self.best_external_metric = float('inf')     # 外推整场 avg_rel_l2 最优

        self.train_losses = []
        self.val_losses = []
        self.physics_losses = []
        self.data_losses = []
        self.external_history = []

        # =========================================================
        # 固定权重：Data 主导，PDE 作为 DEM 能量正则
        # =========================================================
        self.lambda_data = 1.0
        self.lambda_pde = 0.01

        self.model_parameters = list(self.model.parameters())

        self.model_optimizer = torch.optim.Adam(
            self.model_parameters,
            lr=self.config['model_learning_rate'],
            weight_decay=self.config['weight_decay']
        )

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.model_optimizer, mode='min', patience=10, factor=0.5, verbose=True
        )

        self.writer = SummaryWriter(log_dir)
        self.model.to(self.device)

        # 外推整场验证文件
        self.external_val_npz_files = external_val_npz_files if external_val_npz_files is not None else []

        print(f"训练器初始化完成，使用设备: {self.device}")
        print(f"训练批次数/epoch: {len(self.train_dataloader)}")
        print(f"当前固定权重配置: Lambda Data = {self.lambda_data}, Lambda PDE = {self.lambda_pde}")
        if len(self.external_val_npz_files) > 0:
            print("已启用外推整场验证样本:")
            for f in self.external_val_npz_files:
                print(f"  - {f}")
        else:
            print("未启用外推整场验证样本。")

    # =========================================================
    # DEM 物理损失
    # =========================================================
    def _compute_physics_loss(self, pde_inputs, pde_preds, pde_masks):
        """只针对 pde_inputs 计算物理损失 (DEM 总势能)"""
        mask_matrix = pde_masks['mask_matrix'].to(self.device)
        mask_warp = pde_masks['mask_warp'].to(self.device)
        mask_weft = pde_masks['mask_weft'].to(self.device)

        heat_eq_loss_matrix = self.matrix_constraints.compute_physics_loss(pde_inputs, pde_preds, self.norm_stats)
        heat_eq_loss_warp = self.warp_constraints.compute_physics_loss(pde_inputs, pde_preds, self.norm_stats)
        heat_eq_loss_weft = self.weft_constraints.compute_physics_loss(pde_inputs, pde_preds, self.norm_stats)

        heat_eq_loss = (
            mask_matrix * heat_eq_loss_matrix +
            mask_warp * heat_eq_loss_warp +
            mask_weft * heat_eq_loss_weft
        ).mean()

        return heat_eq_loss

    # =========================================================
    # 单步训练
    # =========================================================
    def _train_step(self, batch_data, batch_idx):
        self.model_optimizer.zero_grad()

        # ==================== 1. 监督数据损失 ====================
        data_inputs = batch_data['data_inputs'].to(self.device)
        data_targets = batch_data['data_outputs'].to(self.device)

        data_preds = self.model(data_inputs)
        data_loss = self.criterion(data_preds, data_targets)

        # ==================== 2. PDE 物理约束损失 (DEM) ====================
        pde_inputs = batch_data['pde_inputs'].to(self.device)
        pde_masks = {
            'mask_matrix': batch_data['pde_mask_matrix'],
            'mask_warp': batch_data['pde_mask_warp'],
            'mask_weft': batch_data['pde_mask_weft']
        }

        pde_inputs.requires_grad_(True)
        pde_preds = self.model(pde_inputs)
        heat_eq_loss = self._compute_physics_loss(pde_inputs, pde_preds, pde_masks)

        # ==================== 3. 加权总损失 ====================
        weighted_data_loss = self.lambda_data * data_loss
        weighted_heat_eq_loss = self.lambda_pde * heat_eq_loss
        total_loss = weighted_data_loss + weighted_heat_eq_loss

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model_parameters, max_norm=1.0)
        self.model_optimizer.step()

        return data_loss.item(), total_loss.item(), heat_eq_loss.item()

    # =========================================================
    # 单个 epoch 训练
    # =========================================================
    def train_epoch(self):
        """训练一个 epoch"""
        actual_dataset = self.train_dataloader.dataset
        if isinstance(actual_dataset, Subset):
            actual_dataset = actual_dataset.dataset

        if hasattr(actual_dataset, 'resample_pde'):
            actual_dataset.resample_pde()
            print(" [PDE Resampled] 本 Epoch PDE 配点已刷新，保证全空间遍历。")

        self.model.train()
        total_data_loss = 0.0
        total_loss = 0.0
        total_heat_eq_loss = 0.0
        num_batches = len(self.train_dataloader)

        from tqdm import tqdm
        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {self.epoch + 1} Training")

        for batch_idx, batch_data in enumerate(progress_bar):
            data_loss, batch_loss, heat_eq_loss = self._train_step(batch_data, batch_idx)

            total_data_loss += data_loss
            total_loss += batch_loss
            total_heat_eq_loss += heat_eq_loss

            progress_bar.set_postfix({
                'batch_loss': f'{batch_loss:.6f}',
                'data_MSE': f'{data_loss:.6f}',
                'DEM_energy': f'{heat_eq_loss:.6f}'
            })

        return (
            total_loss / num_batches,
            total_data_loss / num_batches,
            total_heat_eq_loss / num_batches
        )

    # =========================================================
    # 监督点级验证
    # =========================================================
    def validate(self):
        """验证模型性能：只看 val_dataloader 上的数据点 MSE"""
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

    # =========================================================
    # 外推整场验证：单个 npz
    # =========================================================
    def evaluate_single_npz_fullfield(self, npz_file):
        """
        对单个外推样本做整场预测并计算误差
        返回:
            {
                "file": str,
                "mae": float,
                "rmse": float,
                "max_error": float,
                "rel_l2": float
            }
        """
        self.model.eval()

        data = np.load(npz_file)

        coords = data["coords"].reshape(-1, 3)
        region_labels = data["region"].reshape(-1)

        # fields 可能是 (N,4) 或 (N,1)
        fields = data["fields"].reshape(-1, 4) if data["fields"].shape[-1] == 4 else data["fields"].reshape(-1, 1)
        true_values = fields[:, 0]  # 温度场取第0列

        params = data["parameters"].reshape(1, 4)
        num_points = coords.shape[0]
        params_flat = np.repeat(params, num_points, axis=0)

        # 输入顺序：x,y,z,region,p1,p2,p3,p4
        input_data = np.column_stack([
            coords,
            region_labels.reshape(-1, 1),
            params_flat
        ]).astype(np.float32)

        # 输入归一化
        if self.norm_stats is not None:
            input_mean = self.norm_stats['input_mean']
            input_std = self.norm_stats['input_std']
            input_data = (input_data - input_mean) / input_std

        inputs_tensor = torch.FloatTensor(input_data).to(self.device)

        with torch.no_grad():
            predictions = self.model(inputs_tensor).cpu().numpy()

        # 输出反归一化
        if self.norm_stats is not None:
            output_mean = self.norm_stats['output_mean']
            output_std = self.norm_stats['output_std']
            predictions = predictions * output_std + output_mean

        pred_temperature = predictions[:, 0]

        abs_err = np.abs(pred_temperature - true_values)
        sq_err = (pred_temperature - true_values) ** 2

        mae = abs_err.mean()
        rmse = np.sqrt(sq_err.mean())
        max_error = abs_err.max()
        rel_l2 = np.sqrt(np.sum(sq_err) / (np.sum(true_values ** 2) + 1e-12))

        return {
            "file": npz_file,
            "mae": float(mae),
            "rmse": float(rmse),
            "max_error": float(max_error),
            "rel_l2": float(rel_l2),
        }

    # =========================================================
    # 外推整场验证：多个 npz 平均
    # =========================================================
    def validate_external_fullfield(self):
        """
        对多个外推整场样本做验证
        返回:
            {
                "samples": [...],
                "avg_mae": float,
                "avg_rmse": float,
                "avg_max_error": float,
                "avg_rel_l2": float
            }
        """
        if not self.external_val_npz_files:
            return None

        metrics = []
        for npz_file in self.external_val_npz_files:
            m = self.evaluate_single_npz_fullfield(npz_file)
            metrics.append(m)

        avg_mae = np.mean([m["mae"] for m in metrics])
        avg_rmse = np.mean([m["rmse"] for m in metrics])
        avg_max_error = np.mean([m["max_error"] for m in metrics])
        avg_rel_l2 = np.mean([m["rel_l2"] for m in metrics])

        result = {
            "samples": metrics,
            "avg_mae": float(avg_mae),
            "avg_rmse": float(avg_rmse),
            "avg_max_error": float(avg_max_error),
            "avg_rel_l2": float(avg_rel_l2),
        }

        self.external_history.append(result)
        return result

    # =========================================================
    # 保存模型
    # =========================================================
    def save_model(self, filename):
        model_path = os.path.join(self.model_dir, filename)
        torch.save({
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'model_optimizer_state_dict': self.model_optimizer.state_dict(),
            'best_loss': self.best_loss,
            'best_external_metric': self.best_external_metric,
            'norm_stats': self.norm_stats
        }, model_path)
        print(f"模型已保存到: {model_path}")

    # =========================================================
    # 加载模型
    # =========================================================
    def load_model(self, filename, config=None):
        """加载模型权重与优化器状态，支持断点续训"""
        model_path = filename if os.path.isfile(filename) else os.path.join(self.model_dir, filename)

        if not os.path.exists(model_path):
            print(f"⚠️ 警告: 找不到模型文件 {model_path}，将从头开始全新训练。")
            return False

        print(f"🔄 正在加载历史权重文件: {model_path} ...")
        checkpoint = torch.load(model_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model_optimizer.load_state_dict(checkpoint['model_optimizer_state_dict'])

        self.epoch = checkpoint.get('epoch', 0)
        self.best_loss = checkpoint.get('best_loss', float('inf'))
        self.best_external_metric = checkpoint.get('best_external_metric', float('inf'))

        if 'norm_stats' in checkpoint:
            self.norm_stats = checkpoint['norm_stats']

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

        print("✅ 模型加载成功！")
        print(f"   -> 将从 Epoch {self.epoch + 1} 恢复训练")
        print(f"   -> 历史最佳验证 MSE: {self.best_loss:.6f}")
        print(f"   -> 历史最佳外推 avg_rel_l2: {self.best_external_metric:.6f}")
        return True

    # =========================================================
    # 主训练循环
    # =========================================================
    def train(self, num_epochs, save_interval=20, external_val_interval=5):
        """
        num_epochs: 训练总 epoch 数
        save_interval: 每隔多少 epoch 额外存一次 checkpoint
        external_val_interval: 每隔多少 epoch 做一次 waitui02/03/04 外推整场验证
        """
        print(f"开始固定权重 DEM 架构训练，共 {num_epochs} 个 epoch")
        start_time = time.time()

        start_epoch = self.epoch
        end_epoch = self.epoch + num_epochs

        for epoch in range(start_epoch, end_epoch):
            self.epoch = epoch
            print(f"\nEpoch {epoch + 1}/{end_epoch}")
            print("-" * 60)

            epoch_start = time.time()

            train_loss, train_data_loss, avg_heat_eq_loss = self.train_epoch()
            val_loss = self.validate()

            self.scheduler.step(val_loss)
            current_lr = self.model_optimizer.param_groups[0]['lr']
            epoch_time = time.time() - epoch_start

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.data_losses.append(train_data_loss)
            self.physics_losses.append(avg_heat_eq_loss)

            # TensorBoard
            self.writer.add_scalar('Loss/train_total', train_loss, epoch)
            self.writer.add_scalar('Loss/train_data_MSE', train_data_loss, epoch)
            self.writer.add_scalar('Loss/val_MSE', val_loss, epoch)
            self.writer.add_scalar('Loss/DEM_Energy', avg_heat_eq_loss, epoch)
            self.writer.add_scalar('LearningRate', current_lr, epoch)

            print(f"训练总损失: {train_loss:.6f} | 数据 MSE: {train_data_loss:.6f}")
            print(f"验证 MSE: {val_loss:.6f}")
            print(f"物理能量(DEM): {avg_heat_eq_loss:.6f}")
            print(f"学习率: {current_lr:.6e} | 耗时: {epoch_time:.2f}s")

            # =========================================================
            # 1) 保存点级验证最优模型
            # =========================================================
            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.save_model("best_val_mse_model.pth")
                print(f"⭐ 保存最佳点验证模型，val_MSE 降至: {val_loss:.6f}")

            # =========================================================
            # 2) 每隔 external_val_interval 做一次外推整场验证
            # =========================================================
            if self.external_val_npz_files and ((epoch + 1) % external_val_interval == 0):
                external_metrics = self.validate_external_fullfield()

                self.writer.add_scalar('External/avg_MAE', external_metrics['avg_mae'], epoch)
                self.writer.add_scalar('External/avg_RMSE', external_metrics['avg_rmse'], epoch)
                self.writer.add_scalar('External/avg_MaxError', external_metrics['avg_max_error'], epoch)
                self.writer.add_scalar('External/avg_RelL2', external_metrics['avg_rel_l2'], epoch)

                print("\n[外推整场验证结果]")
                print(f"avg_MAE      : {external_metrics['avg_mae']:.6f}")
                print(f"avg_RMSE     : {external_metrics['avg_rmse']:.6f}")
                print(f"avg_MaxError : {external_metrics['avg_max_error']:.6f}")
                print(f"avg_RelL2    : {external_metrics['avg_rel_l2']:.6f}")

                for sample_metric in external_metrics["samples"]:
                    sample_name = os.path.splitext(os.path.basename(sample_metric["file"]))[0]
                    self.writer.add_scalar(f'External/{sample_name}_MAE', sample_metric['mae'], epoch)
                    self.writer.add_scalar(f'External/{sample_name}_RMSE', sample_metric['rmse'], epoch)
                    self.writer.add_scalar(f'External/{sample_name}_MaxError', sample_metric['max_error'], epoch)
                    self.writer.add_scalar(f'External/{sample_name}_RelL2', sample_metric['rel_l2'], epoch)

                    print(
                        f"  {sample_name} | "
                        f"MAE={sample_metric['mae']:.6f}, "
                        f"RMSE={sample_metric['rmse']:.6f}, "
                        f"MaxError={sample_metric['max_error']:.6f}, "
                        f"RelL2={sample_metric['rel_l2']:.6f}"
                    )

                # 用外推整场 avg_rel_l2 作为真正的 early stopping 判据
                if external_metrics['avg_rel_l2'] < self.best_external_metric:
                    self.best_external_metric = external_metrics['avg_rel_l2']
                    self.save_model("best_external_model.pth")
                    print(f"⭐ 保存最佳外推模型，avg_rel_l2 降至: {self.best_external_metric:.6f}")

                print("-" * 60)

            # =========================================================
            # 3) 常规 checkpoint
            # =========================================================
            if (epoch + 1) % save_interval == 0:
                self.save_model(f"model_epoch_{epoch + 1}.pth")

        total_time = time.time() - start_time
        print(f"\n训练完成！总时间: {total_time:.2f}s")
        print(f"最佳点验证 MSE: {self.best_loss:.6f}")
        print(f"最佳外推 avg_rel_l2: {self.best_external_metric:.6f}")
        self.writer.close()


# =========================================================
# 数据集划分
# =========================================================
def split_dataset(dataset, train_ratio=0.8, batch_size=5000, shuffle=True):
    dataset_size = len(dataset)
    train_size = int(train_ratio * dataset_size)
    val_size = dataset_size - train_size

    print(f"数据集分割: 训练集 {train_size}, 验证集 {val_size}")

    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    return train_dataloader, val_dataloader


# =========================================================
# 创建训练器
# =========================================================
def create_trainer(
    model,
    train_dataloader,
    val_dataloader,
    config=None,
    norm_stats=None,
    external_val_npz_files=None
):
    if config is None:
        config = {}

    default_config = {
        'device': None,
        'log_dir': 'logs_thermal',
        'model_dir': 'models_thermal',
        'model_learning_rate': 1e-3,
        'weight_decay': 1e-5,
    }

    config = {**default_config, **config}

    return ThermalTrainer(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        device=config['device'],
        log_dir=config['log_dir'],
        model_dir=config['model_dir'],
        norm_stats=norm_stats,
        config=config,
        external_val_npz_files=external_val_npz_files
    )


# =========================================================
# 主函数
# =========================================================
if __name__ == "__main__":
    from Net.network_module_script import ThermoMechanicalNet
    from Dataloader.data_processor_npz_only_t_separate import MultiVariableThermalDatasetPINN

    # =========================
    # 1. 创建数据集
    # =========================
    dataset = MultiVariableThermalDatasetPINN(
        npz_file='F:/code/dataset0314/dataset0321/pinn_dataset_only_t.npz',
        data_ratio=0.01,
        pde_ratio=0.05,
    )

    norm_stats = dataset.get_normalization_stats()

    train_dataloader, val_dataloader = split_dataset(
        dataset=dataset,
        train_ratio=0.8,
        batch_size=4096,
        shuffle=True
    )

    # =========================
    # 2. 创建模型
    # =========================
    model = ThermoMechanicalNet(input_dim=8, output_dim=1)

    # =========================
    # 3. 配置
    # =========================
    config = {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'log_dir': 'F:/code/model_improved/logs_thermal_decoupled_0328_dem_0.01_0.05_hidden_8',
        'model_dir': 'F:/code/model_improved/models_thermal_decoupled_0328_dem_0.01_0.05_hidden_8',
        'model_learning_rate': 1e-3,
        'weight_decay': 1e-5
    }

    # =========================
    # 4. 三个外推整场验证样本
    # =========================
    external_val_npz_files = [
        "F:/code/dataset0314/dataset0324_test/dataset_test_waitui_02_only_t.npz",
        "F:/code/dataset0314/dataset0324_test/dataset_test_waitui_03_only_t.npz",
        "F:/code/dataset0314/dataset0324_test/dataset_test_waitui_04_only_t.npz",
    ]

    trainer = create_trainer(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=config,
        norm_stats=norm_stats,
        external_val_npz_files=external_val_npz_files
    )

    # ==========================================================
    # 断点续训示例
    # ==========================================================
    """
    resume_training = True
    checkpoint_name = "F:/code/model/models_thermal_decoupled_0328_dem_0.01_0.40/model_epoch_100.pth"
    target_total_epochs = 300

    if resume_training:
        success = trainer.load_model(checkpoint_name, config=config)
        if success:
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
        trainer.train(num_epochs=remaining_epochs, save_interval=1, external_val_interval=5)
    """

    # =========================
    # 5. 开始训练
    # =========================
    trainer.train(
        num_epochs=200,
        save_interval=1,
        external_val_interval=1
    )