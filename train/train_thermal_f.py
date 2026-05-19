import torch
from Net.network_module_Fourier import ThermoMechanicalNetWithFourier
from train_thermal import ThermalTrainer, split_dataset
from Dataloader.data_processor import ThermalDataset


def create_fourier_trainer(model, train_dataloader, val_dataloader, config=None, norm_stats=None):
    """创建带有Fourier特征的训练器"""
    return ThermalTrainer(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=config,
        norm_stats=norm_stats
    )


if __name__ == "__main__":
    # 创建数据集
    dataset = ThermalDataset(
        data_dir='material_region1',
        transform=None,
        target_transform=None,
        sampling_ratio=0.30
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

    # 创建带有Fourier特征的模型
    input_dim = 4  # 坐标x,y,z + 纬纱长度
    output_dim = 1  # 温度

    # Fourier特征配置（推荐参数）
    fourier_config = {
        'fourier_mapping_size': 64,  # 映射维度：64-128之间
        'fourier_scale': 10.0,  # 频率缩放因子：5.0-20.0之间
        'use_modified_mlp': True,  # 使用改进的MLP（推荐）
    }

    model = ThermoMechanicalNetWithFourier(
        input_dim=input_dim,
        output_dim=output_dim,
        **fourier_config
    )

    # 训练配置（可适当调整学习率）
    config = {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'log_dir': 'logs_thermal_fourier',
        'model_dir': 'models_thermal_fourier',
        'model_learning_rate': 8e-4,  # 稍微降低学习率
        'weight_learning_rate': 1e-2,
        'weight_decay': 1e-5,
        'fourier_mapping_size': fourier_config['fourier_mapping_size'],
        'fourier_scale': fourier_config['fourier_scale']
    }

    # 创建训练器
    trainer = create_fourier_trainer(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=config,
        norm_stats=norm_stats
    )

    # 开始训练
    trainer.train(num_epochs=400, save_interval=10)
