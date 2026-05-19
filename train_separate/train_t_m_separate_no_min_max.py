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
    """热力耦合模型训练器（M-Net 强形式：固定权重 + GPU 极速切片 + 外推整场验证）"""

    def __init__(self, model, train_dataloader, val_dataloader, device=None,
                 log_dir="logs_thermal_mechanical", model_dir="models_thermal_mechanical",
                 norm_stats=None, config=None, external_val_npz_files=None):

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

        # 三个区域的固体力学平衡方程约束 (强形式)
        self.matrix_constraints = MatrixPhysicsConstraint(model=self.model, device=self.device, norm_stats=norm_stats)
        self.warp_constraints = WarpPhysicsConstraint(model=self.model, device=self.device, norm_stats=norm_stats)
        self.weft_constraints = WeftPhysicsConstraint(model=self.model, device=self.device, norm_stats=norm_stats)

        self.log_dir = log_dir
        self.model_dir = model_dir
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)

        self.epoch = 0
        self.best_loss = float('inf')               # 点级验证 MSE 最优
        self.best_external_metric = float('inf')    # 外推位移场平均 rel_l2 最优

        self.train_losses = []
        self.val_losses = []
        self.data_losses = []
        self.physics_losses = []
        self.external_history = []

        # 固定权重
        self.lambda_data = 1.0
        self.lambda_pde = 1.0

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

        self.external_val_npz_files = external_val_npz_files if external_val_npz_files is not None else []

        print(f"训练器初始化完成，使用设备: {self.device}")
        print(f"模型参数数量: {self._count_parameters():,}")
        print(f"模式：M-Net 强形式 PINN (固定权重 Data={self.lambda_data}, PDE={self.lambda_pde})")
        if len(self.external_val_npz_files) > 0:
            print("已启用外推整场验证样本:")
            for f in self.external_val_npz_files:
                print(f"  - {f}")
        else:
            print("未启用外推整场验证样本。")

    def _count_parameters(self):
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    # =========================================================
    # 强形式 PDE 损失
    # =========================================================
    def _compute_physics_loss(self, pde_inputs, pde_preds, pde_masks):
        """仅计算三个区域的固体力学物理损失（强形式）"""
        mask_matrix = pde_masks['mask_matrix'].to(self.device)
        mask_warp = pde_masks['mask_warp'].to(self.device)
        mask_weft = pde_masks['mask_weft'].to(self.device)

        balance_eq_loss_matrix, _, _, _ = self.matrix_constraints.compute_physics_loss(
            pde_inputs, pde_preds, self.norm_stats
        )
        balance_eq_loss_warp, _, _, _ = self.warp_constraints.compute_physics_loss(
            pde_inputs, pde_preds, self.norm_stats
        )
        balance_eq_loss_weft, _, _, _ = self.weft_constraints.compute_physics_loss(
            pde_inputs, pde_preds, self.norm_stats
        )

        balance_eq_loss = (
            mask_matrix * balance_eq_loss_matrix +
            mask_warp * balance_eq_loss_warp +
            mask_weft * balance_eq_loss_weft
        ).mean()

        return balance_eq_loss

    # =========================================================
    # 单步训练
    # =========================================================
    def _train_step(self, batch_data, batch_idx):
        self.model_optimizer.zero_grad()

        # 1) Data 流
        data_inputs = batch_data['data_inputs'].to(self.device)
        data_targets = batch_data['data_outputs'].to(self.device)

        data_preds = self.model(data_inputs)
        data_loss = self.criterion(data_preds, data_targets)

        # 2) PDE 流 (强形式)
        pde_inputs = batch_data['pde_inputs'].to(self.device)
        pde_masks = {
            'mask_matrix': batch_data['pde_mask_matrix'],
            'mask_warp': batch_data['pde_mask_warp'],
            'mask_weft': batch_data['pde_mask_weft']
        }

        pde_inputs.requires_grad_(True)
        pde_preds = self.model(pde_inputs)
        balance_eq_loss = self._compute_physics_loss(pde_inputs, pde_preds, pde_masks)

        # 3) 固定权重总损失
        total_loss = self.lambda_data * data_loss + self.lambda_pde * balance_eq_loss

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model_parameters, max_norm=1.0)
        self.model_optimizer.step()

        return data_loss.item(), total_loss.item(), balance_eq_loss.item()

    # =========================================================
    # 一个 epoch 训练
    # =========================================================
    def train_epoch(self):
        dataset_wrapper = self.train_dataloader.dataset
        if isinstance(dataset_wrapper, Subset):
            train_indices = dataset_wrapper.indices
            actual_dataset = dataset_wrapper.dataset
        else:
            train_indices = range(dataset_wrapper.num_data)
            actual_dataset = dataset_wrapper

        if hasattr(actual_dataset, 'resample_pde'):
            actual_dataset.resample_pde()
            print(" [PDE Resampled] 本 Epoch PDE 配点已刷新，保证全空间遍历。")

        self.model.train()
        total_data_loss = 0.0
        total_loss = 0.0
        total_balance_eq_loss = 0.0

        batch_size = self.train_dataloader.batch_size
        num_pde = actual_dataset.num_pde
        num_batches = max(1, num_pde // batch_size)

        pde_perm = torch.randperm(num_pde, device=self.device)
        train_indices_tensor = torch.tensor(train_indices, device=self.device)
        num_train_data = len(train_indices_tensor)

        from tqdm import tqdm
        progress_bar = tqdm(range(num_batches), desc=f"Epoch {self.epoch + 1} Training")

        for i in progress_bar:
            pde_idx = pde_perm[i * batch_size: (i + 1) * batch_size]

            rand_idx = torch.randint(0, num_train_data, (batch_size,), device=self.device)
            raw_data_idx = train_indices_tensor[rand_idx]
            safe_data_idx = raw_data_idx % actual_dataset.num_data

            batch_data = {
                'data_inputs': actual_dataset.data_inputs_tensor[safe_data_idx],
                'data_outputs': actual_dataset.data_outputs_tensor[safe_data_idx],
                'pde_inputs': actual_dataset.pde_inputs_tensor[pde_idx],
                'pde_mask_matrix': actual_dataset.pde_mask_matrix[pde_idx],
                'pde_mask_warp': actual_dataset.pde_mask_warp[pde_idx],
                'pde_mask_weft': actual_dataset.pde_mask_weft[pde_idx]
            }

            data_loss, batch_loss, balance_eq_loss = self._train_step(batch_data, i)

            total_data_loss += data_loss
            total_loss += batch_loss
            total_balance_eq_loss += balance_eq_loss

            progress_bar.set_postfix({
                'Data_MSE': f'{data_loss:.6f}',
                'PDE_Loss': f'{balance_eq_loss:.6f}'
            })

        return (
            total_loss / num_batches,
            total_data_loss / num_batches,
            total_balance_eq_loss / num_batches
        )

    # =========================================================
    # 点级验证：按真实 val subset 索引取样
    # =========================================================
    def validate(self):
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

    # =========================================================
    # 单个外推样本整场验证
    # =========================================================
    def evaluate_single_npz_fullfield(self, npz_file):
        self.model.eval()

        data = np.load(npz_file)

        coords = data["coords"].reshape(-1, 3)
        region_labels = data["region"].reshape(-1)
        fields = data["fields"].reshape(-1, 4)

        true_T = fields[:, 0]
        true_u = fields[:, 1]
        true_v = fields[:, 2]
        true_w = fields[:, 3]

        params = data["parameters"].reshape(1, 4)
        num_points = coords.shape[0]
        params_flat = np.repeat(params, num_points, axis=0)

        input_data = np.column_stack([
            coords,
            region_labels.reshape(-1, 1),
            params_flat
        ]).astype(np.float32)

        if self.norm_stats is not None:
            input_mean = self.norm_stats['input_mean']
            input_std = self.norm_stats['input_std']
            input_data = (input_data - input_mean) / input_std

        inputs_tensor = torch.FloatTensor(input_data).to(self.device)

        with torch.no_grad():
            predictions = self.model(inputs_tensor).cpu().numpy()

        if self.norm_stats is not None:
            output_mean = self.norm_stats['output_mean']
            output_std = self.norm_stats['output_std']
            predictions = predictions * output_std + output_mean

        pred_T = predictions[:, 0]
        pred_u = predictions[:, 1]
        pred_v = predictions[:, 2]
        pred_w = predictions[:, 3]

        def calc_metrics(pred, true):
            abs_err = np.abs(pred - true)
            sq_err = (pred - true) ** 2
            mae = abs_err.mean()
            rmse = np.sqrt(sq_err.mean())
            max_error = abs_err.max()
            rel_l2 = np.sqrt(np.sum(sq_err) / (np.sum(true ** 2) + 1e-12))
            return {
                "mae": float(mae),
                "rmse": float(rmse),
                "max_error": float(max_error),
                "rel_l2": float(rel_l2)
            }

        T_metrics = calc_metrics(pred_T, true_T)
        u_metrics = calc_metrics(pred_u, true_u)
        v_metrics = calc_metrics(pred_v, true_v)
        w_metrics = calc_metrics(pred_w, true_w)

        disp_avg_rel_l2 = (u_metrics["rel_l2"] + v_metrics["rel_l2"] + w_metrics["rel_l2"]) / 3.0
        disp_avg_rmse = (u_metrics["rmse"] + v_metrics["rmse"] + w_metrics["rmse"]) / 3.0

        return {
            "file": npz_file,
            "T": T_metrics,
            "u": u_metrics,
            "v": v_metrics,
            "w": w_metrics,
            "disp_avg_rel_l2": float(disp_avg_rel_l2),
            "disp_avg_rmse": float(disp_avg_rmse),
        }

    # =========================================================
    # 多个外推样本整场验证
    # =========================================================
    def validate_external_fullfield(self):
        if not self.external_val_npz_files:
            return None

        metrics = []
        for npz_file in self.external_val_npz_files:
            m = self.evaluate_single_npz_fullfield(npz_file)
            metrics.append(m)

        avg_disp_rel_l2 = np.mean([m["disp_avg_rel_l2"] for m in metrics])
        avg_disp_rmse = np.mean([m["disp_avg_rmse"] for m in metrics])

        avg_u_rel_l2 = np.mean([m["u"]["rel_l2"] for m in metrics])
        avg_v_rel_l2 = np.mean([m["v"]["rel_l2"] for m in metrics])
        avg_w_rel_l2 = np.mean([m["w"]["rel_l2"] for m in metrics])

        result = {
            "samples": metrics,
            "avg_disp_rel_l2": float(avg_disp_rel_l2),
            "avg_disp_rmse": float(avg_disp_rmse),
            "avg_u_rel_l2": float(avg_u_rel_l2),
            "avg_v_rel_l2": float(avg_v_rel_l2),
            "avg_w_rel_l2": float(avg_w_rel_l2),
        }

        self.external_history.append(result)
        return result

    # =========================================================
    # 主训练循环
    # =========================================================
    def train(self, num_epochs, save_interval=20, external_val_interval=5):
        print(f"开始 M-Net 固定权重强形式 PINN 训练，共 {num_epochs} 个 epoch")
        start_time = time.time()

        start_epoch = self.epoch
        end_epoch = self.epoch + num_epochs

        for epoch in range(start_epoch, end_epoch):
            self.epoch = epoch
            print(f"\nEpoch {epoch + 1}/{end_epoch}")
            print("-" * 60)

            epoch_start = time.time()
            train_loss, train_data_loss, avg_balance_eq_loss = self.train_epoch()
            val_loss = self.validate()
            self.scheduler.step(val_loss)
            current_lr = self.model_optimizer.param_groups[0]['lr']
            epoch_time = time.time() - epoch_start

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.data_losses.append(train_data_loss)
            self.physics_losses.append(avg_balance_eq_loss)

            self.writer.add_scalar('Loss/train_total', train_loss, epoch)
            self.writer.add_scalar('Loss/val_MSE', val_loss, epoch)
            self.writer.add_scalar('Loss/train_data_MSE', train_data_loss, epoch)
            self.writer.add_scalar('Loss/balance_eq_PDE', avg_balance_eq_loss, epoch)
            self.writer.add_scalar('LearningRate', current_lr, epoch)

            print(f"训练总损失: {train_loss:.6f} | 数据 MSE: {train_data_loss:.6f}")
            print(f"验证 MSE: {val_loss:.6f}")
            print(f"力学平衡方程损失: {avg_balance_eq_loss:.6f} | 耗时: {epoch_time:.2f}s")

            # 1) 点验证最优
            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.save_model("best_val_mse_model.pth")
                print(f"⭐ 保存最佳点验证模型，val_MSE 降至: {val_loss:.6f}")

            # 2) 外推整场验证
            if self.external_val_npz_files and ((epoch + 1) % external_val_interval == 0):
                external_metrics = self.validate_external_fullfield()

                self.writer.add_scalar('External/avg_disp_rel_l2', external_metrics['avg_disp_rel_l2'], epoch)
                self.writer.add_scalar('External/avg_disp_rmse', external_metrics['avg_disp_rmse'], epoch)
                self.writer.add_scalar('External/avg_u_rel_l2', external_metrics['avg_u_rel_l2'], epoch)
                self.writer.add_scalar('External/avg_v_rel_l2', external_metrics['avg_v_rel_l2'], epoch)
                self.writer.add_scalar('External/avg_w_rel_l2', external_metrics['avg_w_rel_l2'], epoch)

                print("\n[外推整场验证结果 - 位移主指标]")
                print(f"avg_disp_rel_l2 : {external_metrics['avg_disp_rel_l2']:.6f}")
                print(f"avg_disp_rmse   : {external_metrics['avg_disp_rmse']:.6f}")
                print(f"avg_u_rel_l2    : {external_metrics['avg_u_rel_l2']:.6f}")
                print(f"avg_v_rel_l2    : {external_metrics['avg_v_rel_l2']:.6f}")
                print(f"avg_w_rel_l2    : {external_metrics['avg_w_rel_l2']:.6f}")

                for sample_metric in external_metrics["samples"]:
                    sample_name = os.path.splitext(os.path.basename(sample_metric["file"]))[0]

                    self.writer.add_scalar(f'External/{sample_name}_disp_avg_rel_l2', sample_metric['disp_avg_rel_l2'], epoch)
                    self.writer.add_scalar(f'External/{sample_name}_u_rel_l2', sample_metric['u']['rel_l2'], epoch)
                    self.writer.add_scalar(f'External/{sample_name}_v_rel_l2', sample_metric['v']['rel_l2'], epoch)
                    self.writer.add_scalar(f'External/{sample_name}_w_rel_l2', sample_metric['w']['rel_l2'], epoch)

                    print(
                        f"  {sample_name} | "
                        f"disp_avg_rel_l2={sample_metric['disp_avg_rel_l2']:.6f}, "
                        f"u={sample_metric['u']['rel_l2']:.6f}, "
                        f"v={sample_metric['v']['rel_l2']:.6f}, "
                        f"w={sample_metric['w']['rel_l2']:.6f}"
                    )

                if external_metrics['avg_disp_rel_l2'] < self.best_external_metric:
                    self.best_external_metric = external_metrics['avg_disp_rel_l2']
                    self.save_model("best_external_model.pth")
                    print(f"⭐ 保存最佳外推模型，avg_disp_rel_l2 降至: {self.best_external_metric:.6f}")

                print("-" * 60)

            # 3) 常规 checkpoint
            if (epoch + 1) % save_interval == 0:
                self.save_model(f"model_epoch_{epoch + 1}.pth")

        print(f"\n训练完成！总时间: {time.time() - start_time:.2f}s")
        print(f"最佳点验证 MSE: {self.best_loss:.6f}")
        print(f"最佳外推 avg_disp_rel_l2: {self.best_external_metric:.6f}")
        self.writer.close()

    # =========================================================
    # 保存 / 加载
    # =========================================================
    def save_model(self, filename):
        model_path = os.path.join(self.model_dir, filename)
        torch.save({
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'model_optimizer_state_dict': self.model_optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_loss': self.best_loss,
            'best_external_metric': self.best_external_metric,
            'norm_stats': self.norm_stats
        }, model_path)
        print(f"模型已保存到: {model_path}")

    def load_model(self, filename, config=None):
        model_path = filename if os.path.isfile(filename) else os.path.join(self.model_dir, filename)
        if not os.path.exists(model_path):
            print(f"⚠️ 找不到模型文件: {model_path}")
            return False

        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model_optimizer.load_state_dict(checkpoint['model_optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint.get('scheduler_state_dict', self.scheduler.state_dict()))

        self.epoch = checkpoint.get('epoch', 0)
        self.best_loss = checkpoint.get('best_loss', float('inf'))
        self.best_external_metric = checkpoint.get('best_external_metric', float('inf'))

        if 'norm_stats' in checkpoint:
            self.norm_stats = checkpoint['norm_stats']
            self.matrix_constraints.norm_stats = self.norm_stats
            self.warp_constraints.norm_stats = self.norm_stats
            self.weft_constraints.norm_stats = self.norm_stats

        if config is not None:
            for param_group in self.model_optimizer.param_groups:
                if 'model_learning_rate' in config:
                    param_group['lr'] = config['model_learning_rate']
                if 'weight_decay' in config:
                    param_group['weight_decay'] = config['weight_decay']

        print(f"✅ 模型加载成功，将从 Epoch {self.epoch + 1} 继续训练")
        print(f"   -> 历史最佳点验证 MSE: {self.best_loss:.6f}")
        print(f"   -> 历史最佳外推 avg_disp_rel_l2: {self.best_external_metric:.6f}")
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

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_dataloader, val_dataloader


def create_thermo_mechanical_trainer(model, train_dataloader, val_dataloader,
                                     config=None, norm_stats=None, external_val_npz_files=None):
    if config is None:
        config = {}

    default_config = {
        'device': None,
        'log_dir': 'logs_tm',
        'model_dir': 'models_tm',
        'model_learning_rate': 1e-3,
        'weight_decay': 1e-5,
    }
    config = {**default_config, **config}

    return ThermoMechanicalTrainer(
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


# ==========================================================
# 主程序
# ==========================================================
if __name__ == "__main__":
    from Net.network_module import ThermoMechanicalNet
    from Dataloader.data_processor_npz_separate import ThermoMechanicalDatasetPINN

    dataset = ThermoMechanicalDatasetPINN(
        npz_file='F:/code/dataset0314/dataset0321/pinn_dataset.npz',
        data_ratio=0.01,
        pde_ratio=0.05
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
        'log_dir': 'F:/code/model/logs_t_m_decoupled_0402_0.01_no_min_max',
        'model_dir': 'F:/code/model/models_t_m_decoupled_0402_0.01_no_min_max',
        'model_learning_rate': 1e-3,
        'weight_decay': 1e-5
    }

    external_val_npz_files = [
        "F:/code/dataset0314/dataset0324_test/dataset_test_waitui_02.npz",
        "F:/code/dataset0314/dataset0324_test/dataset_test_waitui_03.npz",
        "F:/code/dataset0314/dataset0324_test/dataset_test_waitui_04.npz",
    ]

    trainer = create_thermo_mechanical_trainer(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=config,
        norm_stats=norm_stats,
        external_val_npz_files=external_val_npz_files
    )

    total_epochs = 60
    resume_training = True
    checkpoint_name = "F:/code/model/models_t_m_decoupled_0402_0.01_no_min_max/model_epoch_1.pth"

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
        trainer.train(num_epochs=remaining_epochs, save_interval=1, external_val_interval=5)
    else:
        print("已经达到预定训练轮数，无需训练！")