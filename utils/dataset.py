"""
数据加载与预处理模块
CIFAR-10 数据集加载、数据增强、训练/验证/测试集划分
"""

import torch
from torch.utils.data import DataLoader, Subset, random_split
import torchvision
import torchvision.transforms as transforms
from typing import Tuple, Dict, Optional
import numpy as np


# CIFAR-10 数据集统计量 (用于归一化)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)

# ImageNet 统计量 (用于预训练模型)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_transforms(
    train: bool = True,
    use_imagenet_stats: bool = True,
    image_size: int = 224
) -> transforms.Compose:
    """
    获取数据变换
    
    Args:
        train: 是否为训练集变换 (包含数据增强)
        use_imagenet_stats: 是否使用 ImageNet 统计量 (预训练模型需要)
        image_size: 目标图像尺寸
    
    Returns:
        transforms.Compose: 数据变换组合
    """
    mean = IMAGENET_MEAN if use_imagenet_stats else CIFAR10_MEAN
    std = IMAGENET_STD if use_imagenet_stats else CIFAR10_STD
    
    if train:
        # 训练集变换: 数据增强
        transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.RandomCrop(image_size, padding=image_size // 8),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        # 验证/测试集变换: 只做 resize 和归一化
        transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    
    return transform


def get_cifar10_datasets(
    data_dir: str = './data',
    val_split: float = 0.1,
    use_imagenet_stats: bool = True,
    image_size: int = 224,
    seed: int = 42
) -> Tuple[torch.utils.data.Dataset, torch.utils.data.Dataset, torch.utils.data.Dataset]:
    """
    获取 CIFAR-10 数据集 (训练集、验证集、测试集)
    
    Args:
        data_dir: 数据存储目录
        val_split: 验证集比例 (从训练集划分)
        use_imagenet_stats: 是否使用 ImageNet 统计量
        image_size: 目标图像尺寸
        seed: 随机种子
    
    Returns:
        (train_dataset, val_dataset, test_dataset)
    """
    # 获取变换
    train_transform = get_transforms(train=True, use_imagenet_stats=use_imagenet_stats, image_size=image_size)
    eval_transform = get_transforms(train=False, use_imagenet_stats=use_imagenet_stats, image_size=image_size)
    
    # 下载并加载 CIFAR-10
    full_train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=True,
        transform=train_transform
    )
    
    # 用于验证集的数据集 (使用 eval_transform)
    full_train_dataset_eval = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=True,
        transform=eval_transform
    )
    
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=True,
        transform=eval_transform
    )
    
    # 划分训练集和验证集
    num_train = len(full_train_dataset)
    num_val = int(num_train * val_split)
    num_train = num_train - num_val
    
    # 使用固定随机种子确保可复现
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(full_train_dataset), generator=generator).tolist()
    
    train_indices = indices[:num_train]
    val_indices = indices[num_train:]
    
    train_dataset = Subset(full_train_dataset, train_indices)
    val_dataset = Subset(full_train_dataset_eval, val_indices)
    
    print(f"数据集划分完成:")
    print(f"  训练集: {len(train_dataset)} 样本")
    print(f"  验证集: {len(val_dataset)} 样本")
    print(f"  测试集: {len(test_dataset)} 样本")
    
    return train_dataset, val_dataset, test_dataset


def get_dataloaders(
    data_dir: str = './data',
    batch_size: int = 128,
    val_split: float = 0.1,
    num_workers: int = 4,
    use_imagenet_stats: bool = True,
    image_size: int = 224,
    seed: int = 42,
    pin_memory: bool = True
) -> Dict[str, DataLoader]:
    """
    获取数据加载器
    
    Args:
        data_dir: 数据存储目录
        batch_size: 批次大小
        val_split: 验证集比例
        num_workers: 数据加载线程数
        use_imagenet_stats: 是否使用 ImageNet 统计量
        image_size: 目标图像尺寸
        seed: 随机种子
        pin_memory: 是否固定内存 (GPU 加速)
    
    Returns:
        包含 'train', 'val', 'test' 数据加载器的字典
    """
    train_dataset, val_dataset, test_dataset = get_cifar10_datasets(
        data_dir=data_dir,
        val_split=val_split,
        use_imagenet_stats=use_imagenet_stats,
        image_size=image_size,
        seed=seed
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    return {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader
    }


# CIFAR-10 类别名称
CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]


def get_class_name(idx: int) -> str:
    """根据索引获取类别名称"""
    return CIFAR10_CLASSES[idx]


if __name__ == '__main__':
    # 测试数据加载
    print("=" * 50)
    print("测试数据加载模块")
    print("=" * 50)
    
    dataloaders = get_dataloaders(
        data_dir='./data',
        batch_size=64,
        val_split=0.1,
        num_workers=0,  # Windows 上设为 0 避免多进程问题
        image_size=224
    )
    
    # 测试训练集
    print("\n测试训练集加载:")
    for batch_idx, (images, labels) in enumerate(dataloaders['train']):
        print(f"  Batch {batch_idx}: images shape = {images.shape}, labels shape = {labels.shape}")
        print(f"  图像值范围: [{images.min():.3f}, {images.max():.3f}]")
        print(f"  标签示例: {labels[:10].tolist()}")
        break
    
    # 测试验证集
    print("\n测试验证集加载:")
    for batch_idx, (images, labels) in enumerate(dataloaders['val']):
        print(f"  Batch {batch_idx}: images shape = {images.shape}, labels shape = {labels.shape}")
        break
    
    # 测试测试集
    print("\n测试测试集加载:")
    for batch_idx, (images, labels) in enumerate(dataloaders['test']):
        print(f"  Batch {batch_idx}: images shape = {images.shape}, labels shape = {labels.shape}")
        break
    
    print("\n数据加载测试完成!")
