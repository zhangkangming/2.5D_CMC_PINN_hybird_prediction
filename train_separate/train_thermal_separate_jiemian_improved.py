import os
import time
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, random_split, Subset
from torch.utils.tensorboard import SummaryWriter

from physics_constraint.physics_constraint_warp_t import WarpPhysicsConstraints
from physics_constraint.physics_constraint_weft_t import WeftPhysicsConstraints
from physics_constraint.physics_constraint_matrix_t import MatrixPhysicsConstraints


class ThermalTrainer:
    """
    热传导模型训练器
    基于：
    - Data/PDE 解耦双流
    - 强形式 PINN
    - 外推整场验证
    - 界面增强有效性评估（全域/界面/内部误差）
    """

    def __init__(self, model, train_dataloader, val_dataloader, device=None,
                 log_dir="logs_thermal", model_dir="models_thermal",
                 norm_stats=None, config=None, external_val_npz_files=None):
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.norm_stats = norm_stats

        self.config = config if config else {
            'model_learning_rate': 1e-3,
            'weight_learning_rate': 1e-3,
            'weight_decay': 1e-4,
            'interface_k': 8,
            'interface_expand_layers': 1,
        }

        self.criterion = nn.MSELoss()

        # 三个区域的热传导物理约束
        self.matrix_constraints = MatrixPhysicsConstraints(
            model=self.model, device=self.device, norm_stats=norm_stats
        )
        self.warp_constraints = WarpPhysicsConstraints(
            model=self.model, device=self.device, norm_stats=norm_stats
        )
        self.weft_constraints = WeftPhysicsConstraints(
            model=self.model, device=self.device, norm_stats=norm_stats
        )

        self.log_dir = log_dir
        self.model_dir = model_dir
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)

        self.epoch = 0
        self.best_loss = float('inf')               # 点验证 MSE 最优
        self.best_external_metric = float('inf')    # 外推整场 avg_rel_l2 最优
        self.best_interface_metric = float('inf')   # 外推整场 avg_interface_rmse 最优

        self.train_losses = []
        self.val_losses = []
        self.physics_losses = []
        self.data_losses = []
        self.physics_weights = []
        self.external_history = []
        self.interface_sample_history = []

        # 可训练损失权重
        self.lambda_pde_heat_eq = nn.Parameter(torch.tensor(1.0, device=self.device))
        self.lambda_data = nn.Parameter(torch.tensor(1.0, device=self.device))

        self.model_parameters = list(self.model.parameters())
        self.weight_parameters = [self.lambda_pde_heat_eq, self.lambda_data]

        self.model_optimizer = torch.optim.Adam(
            self.model_parameters,
            lr=self.config['model_learning_rate'],
            weight_decay=self.config['weight_decay']
        )
        self.weight_optimizer = torch.optim.Adam(
            self.weight_parameters,
            lr=self.config['weight_learning_rate'],
            weight_decay=0
        )

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.model_optimizer, mode='min', patience=10, factor=0.5, verbose=True
        )

        self.writer = SummaryWriter(log_dir)
        self.model.to(self.device)

        self.external_val_npz_files = external_val_npz_files if external_val_npz_files is not None else []

        print(f"训练器初始化完成，使用设备: {self.device}")
        print(f"模型参数数量: {self._count_parameters():,}")
        print(f"训练批次数/epoch: {len(self.train_dataloader)}")
        if len(self.external_val_npz_files) > 0:
            print("已启用外推整场验证样本:")
            for f in self.external_val_npz_files:
                print(f"  - {f}")
        else:
            print("未启用外推整场验证样本。")

    def _count_parameters(self):
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def _get_positive_weights(self):
        lambda_pde_heat_eq = torch.nn.functional.softplus(self.lambda_pde_heat_eq)
        lambda_data = torch.nn.functional.softplus(self.lambda_data)
        return lambda_pde_heat_eq, lambda_data

    def _compute_physics_loss(self, pde_inputs, pde_preds, pde_masks):
        """只针对 pde_inputs 计算物理损失"""
        mask_matrix = pde_masks['mask_matrix'].to(self.device)
        mask_warp = pde_masks['mask_warp'].to(self.device)
        mask_weft = pde_masks['mask_weft'].to(self.device)

        heat_eq_loss_matrix = self.matrix_constraints.compute_physics_loss(
            pde_inputs, pde_preds, self.norm_stats
        )
        heat_eq_loss_warp = self.warp_constraints.compute_physics_loss(
            pde_inputs, pde_preds, self.norm_stats
        )
        heat_eq_loss_weft = self.weft_constraints.compute_physics_loss(
            pde_inputs, pde_preds, self.norm_stats
        )

        heat_eq_loss = (
            mask_matrix * heat_eq_loss_matrix +
            mask_warp * heat_eq_loss_warp +
            mask_weft * heat_eq_loss_weft
        ).mean()
        return heat_eq_loss

    def _get_actual_dataset(self):
        actual_dataset = self.train_dataloader.dataset
        if isinstance(actual_dataset, Subset):
            actual_dataset = actual_dataset.dataset
        return actual_dataset

    def _get_current_interface_ratio(self):
        """
        读取当前数据集最近一次 PDE 重采样后的界面点占比。
        需要新版 dataset 在 resample_pde() 末尾记录：
            self.last_pde_interface_ratio = ...
        若没有该属性，则返回 None。
        """
        actual_dataset = self._get_actual_dataset()
        if hasattr(actual_dataset, 'last_pde_interface_ratio'):
            try:
                return float(actual_dataset.last_pde_interface_ratio)
            except Exception:
                return None
        return None

    def _train_step(self, batch_data, batch_idx):
        """Data 流和 PDE 流分离的强形式 PINN 训练步"""
        self.model_optimizer.zero_grad()
        self.weight_optimizer.zero_grad()

        # 1. 监督数据损失
        data_inputs = batch_data['data_inputs'].to(self.device)
        data_targets = batch_data['data_outputs'].to(self.device)

        data_preds = self.model(data_inputs)
        data_loss = self.criterion(data_preds, data_targets)

        # 2. PDE 物理损失
        pde_inputs = batch_data['pde_inputs'].to(self.device)
        pde_masks = {
            'mask_matrix': batch_data['pde_mask_matrix'],
            'mask_warp': batch_data['pde_mask_warp'],
            'mask_weft': batch_data['pde_mask_weft']
        }

        pde_inputs.requires_grad_(True)
        pde_preds = self.model(pde_inputs)
        heat_eq_loss = self._compute_physics_loss(pde_inputs, pde_preds, pde_masks)

        # 3. Min-Max 可训练权重
        lambda_pde_heat_eq, lambda_data = self._get_positive_weights()
        weighted_data_loss = lambda_data * data_loss
        weighted_heat_eq_loss = lambda_pde_heat_eq * heat_eq_loss

        total_loss_model = weighted_data_loss + weighted_heat_eq_loss
        weight_regularization = 0.5 * (lambda_data ** 2 + lambda_pde_heat_eq ** 2)
        min_max_objective = total_loss_model - weight_regularization

        # 更新模型参数（最小化）
        min_max_objective.backward(retain_graph=True)
        torch.nn.utils.clip_grad_norm_(self.model_parameters, max_norm=1.0)
        self.model_optimizer.step()

        # 更新权重参数（最大化）
        self.model_optimizer.zero_grad()
        self.weight_optimizer.zero_grad()

        data_preds_new = self.model(data_inputs)
        data_loss_new = self.criterion(data_preds_new, data_targets)

        pde_preds_new = self.model(pde_inputs)
        heat_eq_loss_new = self._compute_physics_loss(pde_inputs, pde_preds_new, pde_masks)

        lambda_pde_heat_eq_new, lambda_data_new = self._get_positive_weights()

        weighted_data_loss_new = lambda_data_new * data_loss_new
        weighted_heat_eq_loss_new = lambda_pde_heat_eq_new * heat_eq_loss_new
        total_loss_model_new = weighted_data_loss_new + weighted_heat_eq_loss_new

        weight_regularization_new = 0.5 * (lambda_data_new ** 2 + lambda_pde_heat_eq_new ** 2)
        weight_objective = -(total_loss_model_new - weight_regularization_new)

        if not isinstance(weight_objective, torch.Tensor):
            weight_objective = torch.tensor(weight_objective, device=self.device, requires_grad=True)

        weight_objective.backward()
        self.weight_optimizer.step()

        return (
            data_loss.item(),
            total_loss_model_new.item(),
            lambda_pde_heat_eq_new.item(),
            lambda_data_new.item(),
            heat_eq_loss.item()
        )

    def train_epoch(self):
        """训练一个 epoch"""
        actual_dataset = self._get_actual_dataset()

        if hasattr(actual_dataset, 'resample_pde'):
            actual_dataset.resample_pde()
            print(" [PDE Resampled] 本 Epoch PDE 配点已刷新。")

        interface_ratio = self._get_current_interface_ratio()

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
            data_loss, batch_loss, physics_weight, lambda_data, heat_eq_loss = self._train_step(
                batch_data, batch_idx
            )

            total_data_loss += data_loss
            total_loss += batch_loss
            total_heat_eq_loss += heat_eq_loss
            epoch_physics_weights.append(physics_weight)
            epoch_lambda_data.append(lambda_data)

            progress_bar.set_postfix({
                'batch_loss': f'{batch_loss:.6f}',
                'avg_loss': f'{total_loss / (batch_idx + 1):.6f}'
            })

        return (
            total_loss / num_batches,
            total_data_loss / num_batches,
            np.mean(epoch_physics_weights),
            np.mean(epoch_lambda_data),
            total_heat_eq_loss / num_batches,
            interface_ratio
        )

    def validate(self):
        """点级验证：只看 val_dataloader 上的数据 MSE"""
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

    @staticmethod
    def _estimate_local_scale_same_region_for_npz(coords, region_labels, same_region_k_for_scale=3):
        """
        对验证样本中的每个点估计局部尺度 h_local：
        在同标签区域中寻找最近的若干个邻居，
        用这些距离的均值作为局部点间距尺度。
        """
        from scipy.spatial import cKDTree

        n = len(coords)
        local_scale = np.zeros(n, dtype=np.float64)

        for label in [0, 1, 2]:
            idx = np.where(region_labels == label)[0]
            if len(idx) == 0:
                continue

            coords_label = coords[idx]

            if len(coords_label) == 1:
                local_scale[idx] = 1.0
                continue

            k_use = min(same_region_k_for_scale + 1, len(coords_label))
            tree_label = cKDTree(coords_label)
            dists, _ = tree_label.query(coords_label, k=k_use)

            if dists.ndim == 1:
                dists = dists[:, None]

            if dists.shape[1] > 1:
                neighbor_dists = dists[:, 1:]  # 去掉自身距离 0
                h = neighbor_dists.mean(axis=1)
            else:
                h = np.ones(len(coords_label), dtype=np.float64)

            positive_mask = h > 1e-12
            if np.any(positive_mask):
                fill_value = np.median(h[positive_mask])
            else:
                fill_value = 1.0

            h[~positive_mask] = fill_value
            local_scale[idx] = h

        return local_scale

    @staticmethod
    def _compute_cross_region_distance_for_npz(coords, region_labels):
        """
        对验证样本中的每个点计算最近异标签点距离 d_cross。
        """
        from scipy.spatial import cKDTree

        n = len(coords)
        d_cross = np.full(n, np.inf, dtype=np.float64)

        for label in [0, 1, 2]:
            idx_self = np.where(region_labels == label)[0]
            idx_other = np.where(region_labels != label)[0]

            if len(idx_self) == 0:
                continue
            if len(idx_other) == 0:
                continue

            coords_self = coords[idx_self]
            coords_other = coords[idx_other]

            tree_other = cKDTree(coords_other)
            dists, _ = tree_other.query(coords_self, k=1)

            d_cross[idx_self] = dists

        return d_cross

    @staticmethod
    def _build_interface_mask_for_npz(coords,
                                      region_labels,
                                      same_region_k_for_scale=3,
                                      interface_band_scale=1.5):
        """
        对单个验证样本做界面识别：
        基于“最近异标签距离 + 局部尺度阈值”

        判定规则：
            d_cross <= interface_band_scale * h_local
        """
        n = len(coords)
        if n <= 1:
            return np.zeros(n, dtype=bool)

        h_local = ThermalTrainer._estimate_local_scale_same_region_for_npz(
            coords=coords,
            region_labels=region_labels,
            same_region_k_for_scale=same_region_k_for_scale
        )

        d_cross = ThermalTrainer._compute_cross_region_distance_for_npz(
            coords=coords,
            region_labels=region_labels
        )

        interface_mask = d_cross <= (interface_band_scale * h_local)
        return interface_mask

    def evaluate_single_npz_fullfield(self, npz_file):
        """对单个 npz 做整场预测并计算全域/界面/内部误差"""
        self.model.eval()

        data = np.load(npz_file)
        coords = data["coords"].reshape(-1, 3)
        region_labels = data["region"].reshape(-1)

        fields = data["fields"].reshape(-1, 4) if data["fields"].shape[-1] == 4 else data["fields"].reshape(-1, 1)
        true_values = fields[:, 0]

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

        pred_temperature = predictions[:, 0]

        abs_err = np.abs(pred_temperature - true_values)
        sq_err = (pred_temperature - true_values) ** 2

        mae = abs_err.mean()
        rmse = np.sqrt(sq_err.mean())
        max_error = abs_err.max()
        rel_l2 = np.sqrt(np.sum(sq_err) / (np.sum(true_values ** 2) + 1e-12))

        # 界面/内部误差
        same_region_k_for_scale = self.config.get('same_region_k_for_scale', 3)
        interface_band_scale = self.config.get('interface_band_scale', 1.5)

        interface_mask = self._build_interface_mask_for_npz(
            coords=coords,
            region_labels=region_labels,
            same_region_k_for_scale=same_region_k_for_scale,
            interface_band_scale=interface_band_scale
        )

        interior_mask = ~interface_mask

        if interface_mask.sum() > 0:
            interface_mae = abs_err[interface_mask].mean()
            interface_rmse = np.sqrt(sq_err[interface_mask].mean())
            interface_max_error = abs_err[interface_mask].max()
        else:
            interface_mae = 0.0
            interface_rmse = 0.0
            interface_max_error = 0.0

        if interior_mask.sum() > 0:
            interior_mae = abs_err[interior_mask].mean()
            interior_rmse = np.sqrt(sq_err[interior_mask].mean())
            interior_max_error = abs_err[interior_mask].max()
        else:
            interior_mae = 0.0
            interior_rmse = 0.0
            interior_max_error = 0.0

        interface_penalty = float(interface_rmse - interior_rmse)

        print(f"[{os.path.basename(npz_file)}] 验证界面点占比: {interface_mask.mean() * 100:.2f}%")

        return {
            "file": npz_file,
            "mae": float(mae),
            "rmse": float(rmse),
            "max_error": float(max_error),
            "rel_l2": float(rel_l2),

            "interface_ratio": float(interface_mask.mean()),
            "interface_mae": float(interface_mae),
            "interface_rmse": float(interface_rmse),
            "interface_max_error": float(interface_max_error),

            "interior_mae": float(interior_mae),
            "interior_rmse": float(interior_rmse),
            "interior_max_error": float(interior_max_error),

            "interface_penalty": interface_penalty,
        }

    def validate_external_fullfield(self):
        """对多个外推整场样本做验证"""
        if not self.external_val_npz_files:
            return None

        metrics = []
        for npz_file in self.external_val_npz_files:
            m = self.evaluate_single_npz_fullfield(npz_file)
            metrics.append(m)

        result = {
            "samples": metrics,
            "avg_mae": float(np.mean([m["mae"] for m in metrics])),
            "avg_rmse": float(np.mean([m["rmse"] for m in metrics])),
            "avg_max_error": float(np.mean([m["max_error"] for m in metrics])),
            "avg_rel_l2": float(np.mean([m["rel_l2"] for m in metrics])),

            "avg_interface_ratio": float(np.mean([m["interface_ratio"] for m in metrics])),
            "avg_interface_mae": float(np.mean([m["interface_mae"] for m in metrics])),
            "avg_interface_rmse": float(np.mean([m["interface_rmse"] for m in metrics])),
            "avg_interface_max_error": float(np.mean([m["interface_max_error"] for m in metrics])),

            "avg_interior_mae": float(np.mean([m["interior_mae"] for m in metrics])),
            "avg_interior_rmse": float(np.mean([m["interior_rmse"] for m in metrics])),
            "avg_interior_max_error": float(np.mean([m["interior_max_error"] for m in metrics])),

            "avg_interface_penalty": float(np.mean([m["interface_penalty"] for m in metrics])),
        }

        self.external_history.append(result)
        return result

    def train(self, num_epochs, save_interval=20, external_val_interval=5):
        print(f"开始双流解耦强形式 PINN 架构训练，共 {num_epochs} 个 epoch")
        start_time = time.time()

        start_epoch = self.epoch
        end_epoch = self.epoch + num_epochs

        for epoch in range(start_epoch, end_epoch):
            self.epoch = epoch
            print(f"\nEpoch {epoch + 1}/{end_epoch}")
            print("-" * 60)

            epoch_start = time.time()
            train_loss, train_data_loss, avg_physics_weight, avg_lambda_data, avg_heat_eq_loss, interface_ratio = self.train_epoch()
            val_loss = self.validate()
            self.scheduler.step(val_loss)
            current_lr = self.model_optimizer.param_groups[0]['lr']
            epoch_time = time.time() - epoch_start

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.data_losses.append(train_data_loss)
            self.physics_losses.append(avg_heat_eq_loss)
            self.physics_weights.append(avg_physics_weight)

            self.writer.add_scalar('Loss/train_total', train_loss, epoch)
            self.writer.add_scalar('Loss/val_MSE', val_loss, epoch)
            self.writer.add_scalar('Loss/train_data_MSE', train_data_loss, epoch)
            self.writer.add_scalar('Loss/heat_eq', avg_heat_eq_loss, epoch)
            self.writer.add_scalar('Weights/lambda_pde', avg_physics_weight, epoch)
            self.writer.add_scalar('Weights/lambda_data', avg_lambda_data, epoch)
            self.writer.add_scalar('LearningRate', current_lr, epoch)

            if interface_ratio is not None:
                self.interface_sample_history.append(interface_ratio)
                self.writer.add_scalar('Sampling/interface_ratio', interface_ratio, epoch)

            print(f"训练总损失: {train_loss:.6f} | 数据 MSE: {train_data_loss:.6f}")
            print(f"验证 MSE: {val_loss:.6f}")
            print(f"物理方程损失: {avg_heat_eq_loss:.6f}")
            print(f"PDE权重: {avg_physics_weight:.6f}, Data权重: {avg_lambda_data:.6f}")
            print(f"学习率: {current_lr:.6e} | 耗时: {epoch_time:.2f}s")
            if interface_ratio is not None:
                print(f"当前 PDE 界面点占比: {interface_ratio * 100:.2f}%")

            # 1) 保存点验证最优模型
            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.save_model("best_val_mse_model.pth")
                print(f"⭐ 保存最佳点验证模型，val_MSE 降至: {val_loss:.6f}")

            # 2) 外推整场验证
            if self.external_val_npz_files and ((epoch + 1) % external_val_interval == 0):
                external_metrics = self.validate_external_fullfield()

                self.writer.add_scalar('External/avg_MAE', external_metrics['avg_mae'], epoch)
                self.writer.add_scalar('External/avg_RMSE', external_metrics['avg_rmse'], epoch)
                self.writer.add_scalar('External/avg_MaxError', external_metrics['avg_max_error'], epoch)
                self.writer.add_scalar('External/avg_RelL2', external_metrics['avg_rel_l2'], epoch)

                self.writer.add_scalar('External/avg_InterfaceMAE', external_metrics['avg_interface_mae'], epoch)
                self.writer.add_scalar('External/avg_InterfaceRMSE', external_metrics['avg_interface_rmse'], epoch)
                self.writer.add_scalar('External/avg_InterfaceMaxError', external_metrics['avg_interface_max_error'], epoch)

                self.writer.add_scalar('External/avg_InteriorMAE', external_metrics['avg_interior_mae'], epoch)
                self.writer.add_scalar('External/avg_InteriorRMSE', external_metrics['avg_interior_rmse'], epoch)
                self.writer.add_scalar('External/avg_InteriorMaxError', external_metrics['avg_interior_max_error'], epoch)

                self.writer.add_scalar('External/avg_InterfacePenalty', external_metrics['avg_interface_penalty'], epoch)

                print("\n[外推整场验证结果]")
                print(f"avg_MAE               : {external_metrics['avg_mae']:.6f}")
                print(f"avg_RMSE              : {external_metrics['avg_rmse']:.6f}")
                print(f"avg_MaxError          : {external_metrics['avg_max_error']:.6f}")
                print(f"avg_RelL2             : {external_metrics['avg_rel_l2']:.6f}")
                print(f"avg_InterfaceMAE      : {external_metrics['avg_interface_mae']:.6f}")
                print(f"avg_InterfaceRMSE     : {external_metrics['avg_interface_rmse']:.6f}")
                print(f"avg_InterfaceMaxError : {external_metrics['avg_interface_max_error']:.6f}")
                print(f"avg_InteriorMAE       : {external_metrics['avg_interior_mae']:.6f}")
                print(f"avg_InteriorRMSE      : {external_metrics['avg_interior_rmse']:.6f}")
                print(f"avg_InteriorMaxError  : {external_metrics['avg_interior_max_error']:.6f}")
                print(f"avg_InterfacePenalty  : {external_metrics['avg_interface_penalty']:.6f}")

                for sample_metric in external_metrics["samples"]:
                    sample_name = os.path.splitext(os.path.basename(sample_metric["file"]))[0]

                    self.writer.add_scalar(f'External/{sample_name}_MAE', sample_metric['mae'], epoch)
                    self.writer.add_scalar(f'External/{sample_name}_RMSE', sample_metric['rmse'], epoch)
                    self.writer.add_scalar(f'External/{sample_name}_MaxError', sample_metric['max_error'], epoch)
                    self.writer.add_scalar(f'External/{sample_name}_RelL2', sample_metric['rel_l2'], epoch)
                    self.writer.add_scalar(f'External/{sample_name}_InterfaceRMSE', sample_metric['interface_rmse'], epoch)
                    self.writer.add_scalar(f'External/{sample_name}_InteriorRMSE', sample_metric['interior_rmse'], epoch)
                    self.writer.add_scalar(f'External/{sample_name}_InterfacePenalty', sample_metric['interface_penalty'], epoch)

                    print(
                        f"  {sample_name} | "
                        f"RMSE={sample_metric['rmse']:.6f}, "
                        f"InterfaceRMSE={sample_metric['interface_rmse']:.6f}, "
                        f"InteriorRMSE={sample_metric['interior_rmse']:.6f}, "
                        f"MaxError={sample_metric['max_error']:.6f}"
                    )

                if external_metrics['avg_rel_l2'] < self.best_external_metric:
                    self.best_external_metric = external_metrics['avg_rel_l2']
                    self.save_model("best_external_model.pth")
                    print(f"⭐ 保存最佳外推模型，avg_rel_l2 降至: {self.best_external_metric:.6f}")

                if external_metrics['avg_interface_rmse'] < self.best_interface_metric:
                    self.best_interface_metric = external_metrics['avg_interface_rmse']
                    self.save_model("best_interface_model.pth")
                    print(f"⭐ 保存最佳界面模型，avg_interface_rmse 降至: {self.best_interface_metric:.6f}")

                print("-" * 60)

            # 3) 常规 checkpoint
            if (epoch + 1) % save_interval == 0:
                self.save_model(f"model_epoch_{epoch + 1}.pth")

        total_time = time.time() - start_time
        print(f"\n训练完成！总时间: {total_time:.2f}s")
        print(f"最佳点验证 MSE: {self.best_loss:.6f}")
        print(f"最佳外推 avg_rel_l2: {self.best_external_metric:.6f}")
        print(f"最佳界面 avg_interface_rmse: {self.best_interface_metric:.6f}")
        self.writer.close()

    def save_model(self, filename):
        model_path = os.path.join(self.model_dir, filename)
        torch.save({
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'model_optimizer_state_dict': self.model_optimizer.state_dict(),
            'weight_optimizer_state_dict': self.weight_optimizer.state_dict(),
            'lambda_pde_heat_eq': self.lambda_pde_heat_eq.detach().cpu(),
            'lambda_data': self.lambda_data.detach().cpu(),
            'best_loss': self.best_loss,
            'best_external_metric': self.best_external_metric,
            'best_interface_metric': self.best_interface_metric,
            'norm_stats': self.norm_stats
        }, model_path)
        print(f"模型已保存到: {model_path}")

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

        if 'weight_optimizer_state_dict' in checkpoint:
            self.weight_optimizer.load_state_dict(checkpoint['weight_optimizer_state_dict'])

        if 'lambda_pde_heat_eq' in checkpoint:
            self.lambda_pde_heat_eq.data = checkpoint['lambda_pde_heat_eq'].to(self.device)

        if 'lambda_data' in checkpoint:
            self.lambda_data.data = checkpoint['lambda_data'].to(self.device)

        self.epoch = checkpoint.get('epoch', 0)
        self.best_loss = checkpoint.get('best_loss', float('inf'))
        self.best_external_metric = checkpoint.get('best_external_metric', float('inf'))
        self.best_interface_metric = checkpoint.get('best_interface_metric', float('inf'))

        if 'norm_stats' in checkpoint:
            self.norm_stats = checkpoint['norm_stats']

        if config is not None:
            print("🔧 检测到新配置，正在更新优化器超参数...")
            for param_group in self.model_optimizer.param_groups:
                if 'model_learning_rate' in config:
                    param_group['lr'] = config['model_learning_rate']
                if 'weight_decay' in config:
                    param_group['weight_decay'] = config['weight_decay']
            for param_group in self.weight_optimizer.param_groups:
                if 'weight_learning_rate' in config:
                    param_group['lr'] = config['weight_learning_rate']
            print(f"   -> 当前模型学习率: {self.model_optimizer.param_groups[0]['lr']}")
            print(f"   -> 当前权重学习率: {self.weight_optimizer.param_groups[0]['lr']}")
        else:
            print(f"   -> 沿用历史模型学习率: {self.model_optimizer.param_groups[0]['lr']}")
            print(f"   -> 沿用历史权重学习率: {self.weight_optimizer.param_groups[0]['lr']}")

        print("✅ 模型加载成功！")
        print(f"   -> 将从 Epoch {self.epoch + 1} 恢复训练")
        print(f"   -> 历史最佳验证 MSE: {self.best_loss:.6f}")
        print(f"   -> 历史最佳外推 avg_rel_l2: {self.best_external_metric:.6f}")
        print(f"   -> 历史最佳界面 avg_interface_rmse: {self.best_interface_metric:.6f}")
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


def create_trainer(model, train_dataloader, val_dataloader, config=None, norm_stats=None, external_val_npz_files=None):
    if config is None:
        config = {}

    default_config = {
        'device': None,
        'log_dir': 'logs_thermal',
        'model_dir': 'models_thermal',
        'model_learning_rate': 1e-3,
        'weight_learning_rate': 1e-3,
        'weight_decay': 1e-5,
        'same_region_k_for_scale': 1,
        'interface_band_scale': 0.0000000001,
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


if __name__ == "__main__":
    from Net.network_module import ThermoMechanicalNet
    from Dataloader.data_processor_jiemian_improved_only_t import MultiVariableThermalDatasetPINN

    # 断点续训配置
    # =========================================================
    resume_training = False  # True: 断点续训；False: 从头训练
    checkpoint_path = r'E:/code/model_improved/models_thermal_interface_enhanced_040/model_epoch_100.pth'
    target_total_epochs = 200  # 目标总训练轮数，不是“再训练多少轮”

    # baseline：interface_sample_ratio = 0.0
    dataset = MultiVariableThermalDatasetPINN(
        npz_file='E:/code/dataset0314/dataset0321/pinn_dataset_only_t.npz',
        data_ratio=0.01,
        pde_ratio=0.05,
        random_state=42,
        same_region_k_for_scale=1.0,
        interface_band_scale=0.0000000001,
        interface_sample_ratio=0.4,
        region_sample_ratios={0: 0.2, 1: 0.2, 2: 0.2}
    )

    norm_stats = dataset.get_normalization_stats()

    train_dataloader, val_dataloader = split_dataset(
        dataset=dataset,
        train_ratio=0.8,
        batch_size=4096,
        shuffle=True
    )

    model = ThermoMechanicalNet(input_dim=8, output_dim=1)

    config = {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'log_dir': 'E:/code/model_improved/logs_thermal_interface_improved',
        'model_dir': 'E:/code/model_improved/models_thermal_interface_improved',
        'model_learning_rate': 1e-3,
        'weight_learning_rate': 1e-3,
        'weight_decay': 1e-5,
        'same_region_k_for_scale': 3,
        'interface_band_scale': 1.5,
    }

    external_val_npz_files = [
        "E:/code/dataset0314/dataset0324_test/dataset_test_waitui_02_only_t.npz",
        "E:/code/dataset0314/dataset0324_test/dataset_test_waitui_03_only_t.npz",
        "E:/code/dataset0314/dataset0324_test/dataset_test_waitui_04_only_t.npz",
    ]

    trainer = create_trainer(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=config,
        norm_stats=norm_stats,
        external_val_npz_files=external_val_npz_files
    )

    # 7. 断点续训逻辑
    # =========================================================
    if resume_training:
        print("\n========== Interface-enhanced：启用断点续训 ==========")
        success = trainer.load_model(checkpoint_path, config=config)

        if success:
            remaining_epochs = target_total_epochs - trainer.epoch
            if remaining_epochs <= 0:
                print(f"当前 checkpoint 已达到/超过目标总轮数 {target_total_epochs}，无需继续训练。")
                remaining_epochs = 0
            else:
                print(f"将从 Epoch {trainer.epoch + 1} 继续训练，剩余 {remaining_epochs} 个 Epoch。")
        else:
            print("checkpoint 加载失败，将从头开始训练。")
            remaining_epochs = target_total_epochs
    else:
        print("\n========== Interface-enhanced：从头开始训练 ==========")
        remaining_epochs = target_total_epochs

    if remaining_epochs > 0:
        trainer.train(
            num_epochs=remaining_epochs,
            save_interval=1,
            external_val_interval=1
        )
    else:
        print("训练结束。")
