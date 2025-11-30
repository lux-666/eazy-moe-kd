"""
训练工具模块
包含通用训练循环、模型保存/加载、优化器/调度器创建等
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts, LambdaLR
from typing import Dict, Any, Optional, Callable, Tuple
from tqdm import tqdm
import yaml
import random
import numpy as np

from .metrics import AverageMeter, accuracy, compute_accuracy


def set_seed(seed: int):
    """
    设置随机种子以确保可复现性
    
    Args:
        seed: 随机种子
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path: str) -> Dict:
    """
    加载 YAML 配置文件
    
    Args:
        config_path: 配置文件路径
    
    Returns:
        配置字典
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def save_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: Optional[Any],
    epoch: int,
    metrics: Dict[str, float],
    save_path: str,
    is_best: bool = False
):
    """
    保存模型检查点
    
    Args:
        model: 模型
        optimizer: 优化器
        scheduler: 学习率调度器
        epoch: 当前 epoch
        metrics: 指标字典
        save_path: 保存路径
        is_best: 是否为最佳模型
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'metrics': metrics
    }
    
    torch.save(checkpoint, save_path)
    
    if is_best:
        best_path = save_path.replace('.pth', '_best.pth')
        torch.save(checkpoint, best_path)


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    optimizer: Optional[optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: str = 'cuda'
) -> Tuple[nn.Module, int, Dict]:
    """
    加载模型检查点
    
    Args:
        model: 模型
        checkpoint_path: 检查点路径
        optimizer: 优化器 (可选)
        scheduler: 学习率调度器 (可选)
        device: 设备
    
    Returns:
        (model, epoch, metrics)
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler is not None and checkpoint.get('scheduler_state_dict'):
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    epoch = checkpoint.get('epoch', 0)
    metrics = checkpoint.get('metrics', {})
    
    return model, epoch, metrics


def get_optimizer(
    model: nn.Module,
    optimizer_name: str = 'sgd',
    lr: float = 0.1,
    momentum: float = 0.9,
    weight_decay: float = 5e-4
) -> optim.Optimizer:
    """
    创建优化器
    
    Args:
        model: 模型
        optimizer_name: 优化器名称 ('sgd', 'adam', 'adamw')
        lr: 学习率
        momentum: 动量 (仅 SGD)
        weight_decay: 权重衰减
    
    Returns:
        优化器
    """
    if optimizer_name.lower() == 'sgd':
        optimizer = optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=True
        )
    elif optimizer_name.lower() == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
    elif optimizer_name.lower() == 'adamw':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    return optimizer


def get_scheduler(
    optimizer: optim.Optimizer,
    scheduler_name: str = 'cosine',
    epochs: int = 100,
    warmup_epochs: int = 5,
    min_lr: float = 1e-6
) -> Tuple[Any, Optional[LambdaLR]]:
    """
    创建学习率调度器
    
    Args:
        optimizer: 优化器
        scheduler_name: 调度器名称 ('cosine', 'step')
        epochs: 总 epoch 数
        warmup_epochs: 预热 epoch 数
        min_lr: 最小学习率
    
    Returns:
        (主调度器, warmup 调度器)
    """
    # Warmup 调度器
    if warmup_epochs > 0:
        def warmup_lambda(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / warmup_epochs
            return 1.0
        warmup_scheduler = LambdaLR(optimizer, lr_lambda=warmup_lambda)
    else:
        warmup_scheduler = None
    
    # 主调度器
    if scheduler_name.lower() == 'cosine':
        main_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=epochs - warmup_epochs,
            eta_min=min_lr
        )
    elif scheduler_name.lower() == 'step':
        main_scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[epochs // 2, epochs * 3 // 4],
            gamma=0.1
        )
    else:
        main_scheduler = None
    
    return main_scheduler, warmup_scheduler


def train_one_epoch(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: str = 'cuda',
    epoch: int = 0,
    log_freq: int = 100
) -> Dict[str, float]:
    """
    训练一个 epoch
    
    Args:
        model: 模型
        train_loader: 训练数据加载器
        criterion: 损失函数
        optimizer: 优化器
        device: 设备
        epoch: 当前 epoch
        log_freq: 日志记录频率
    
    Returns:
        训练指标字典
    """
    model.train()
    
    loss_meter = AverageMeter('Loss', ':.4f')
    acc_meter = AverageMeter('Acc', ':.2f')
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch} [Train]', leave=False)
    
    for batch_idx, (images, targets) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        
        # 前向传播
        outputs = model(images)
        
        # 处理 MoE 模型返回 (logits, aux_loss) 的情况
        if isinstance(outputs, tuple):
            logits, aux_loss = outputs
            loss = criterion(logits, targets) + aux_loss
        else:
            logits = outputs
            loss = criterion(logits, targets)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # 更新指标
        acc = compute_accuracy(logits, targets)
        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(acc, images.size(0))
        
        # 更新进度条
        pbar.set_postfix({
            'loss': f'{loss_meter.avg:.4f}',
            'acc': f'{acc_meter.avg:.2f}%'
        })
    
    return {
        'loss': loss_meter.avg,
        'accuracy': acc_meter.avg
    }


@torch.no_grad()
def validate(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: str = 'cuda',
    epoch: int = 0
) -> Dict[str, float]:
    """
    验证模型
    
    Args:
        model: 模型
        val_loader: 验证数据加载器
        criterion: 损失函数
        device: 设备
        epoch: 当前 epoch
    
    Returns:
        验证指标字典
    """
    model.eval()
    
    loss_meter = AverageMeter('Loss', ':.4f')
    acc_meter = AverageMeter('Acc', ':.2f')
    
    pbar = tqdm(val_loader, desc=f'Epoch {epoch} [Val]', leave=False)
    
    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        
        outputs = model(images)
        
        # 处理 MoE 模型返回 (logits, aux_loss) 的情况
        if isinstance(outputs, tuple):
            logits, _ = outputs
        else:
            logits = outputs
        
        loss = criterion(logits, targets)
        acc = compute_accuracy(logits, targets)
        
        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(acc, images.size(0))
        
        pbar.set_postfix({
            'loss': f'{loss_meter.avg:.4f}',
            'acc': f'{acc_meter.avg:.2f}%'
        })
    
    return {
        'loss': loss_meter.avg,
        'accuracy': acc_meter.avg
    }


def get_current_lr(optimizer: optim.Optimizer) -> float:
    """获取当前学习率"""
    for param_group in optimizer.param_groups:
        return param_group['lr']


if __name__ == '__main__':
    # 测试训练工具模块
    print("=" * 50)
    print("测试训练工具模块")
    print("=" * 50)
    
    # 测试种子设置
    set_seed(42)
    print("随机种子设置完成")
    
    # 测试优化器创建
    model = nn.Linear(10, 5)
    optimizer = get_optimizer(model, 'sgd', lr=0.1)
    print(f"优化器创建完成: {type(optimizer).__name__}")
    
    # 测试调度器创建
    main_scheduler, warmup_scheduler = get_scheduler(
        optimizer, 'cosine', epochs=100, warmup_epochs=5
    )
    print(f"调度器创建完成: {type(main_scheduler).__name__}")
    
    print("\n训练工具测试完成!")
