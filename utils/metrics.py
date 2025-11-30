"""
评价指标模块
包含准确率计算等常用指标
"""

import torch
from typing import Tuple, Optional
import numpy as np


class AverageMeter:
    """
    计算并存储平均值和当前值
    用于跟踪训练过程中的各种指标
    """
    def __init__(self, name: str = '', fmt: str = ':f'):
        self.name = name
        self.fmt = fmt
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
    
    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


def accuracy(
    output: torch.Tensor,
    target: torch.Tensor,
    topk: Tuple[int, ...] = (1,)
) -> list:
    """
    计算 top-k 准确率
    
    Args:
        output: 模型输出 logits, shape (batch_size, num_classes)
        target: 真实标签, shape (batch_size,)
        topk: 要计算的 top-k 值元组
    
    Returns:
        list: 每个 k 对应的准确率 (百分比)
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        
        # 获取 top-k 预测
        _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size).item())
        
        return res


def compute_accuracy(
    output: torch.Tensor,
    target: torch.Tensor
) -> float:
    """
    计算 top-1 准确率 (简化版)
    
    Args:
        output: 模型输出 logits
        target: 真实标签
    
    Returns:
        float: 准确率 (百分比)
    """
    with torch.no_grad():
        pred = output.argmax(dim=1)
        correct = pred.eq(target).sum().item()
        total = target.size(0)
        return 100.0 * correct / total


def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
    """
    计算模型参数量
    
    Args:
        model: PyTorch 模型
        trainable_only: 是否只计算可训练参数
    
    Returns:
        int: 参数数量
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def count_parameters_in_millions(model: torch.nn.Module, trainable_only: bool = True) -> float:
    """
    计算模型参数量 (以百万为单位)
    
    Args:
        model: PyTorch 模型
        trainable_only: 是否只计算可训练参数
    
    Returns:
        float: 参数数量 (M)
    """
    return count_parameters(model, trainable_only) / 1e6


def measure_inference_time(
    model: torch.nn.Module,
    input_shape: Tuple[int, ...] = (1, 3, 224, 224),
    device: str = 'cuda',
    num_warmup: int = 10,
    num_iterations: int = 100
) -> Tuple[float, float]:
    """
    测量模型推理时间
    
    Args:
        model: PyTorch 模型
        input_shape: 输入张量形状
        device: 设备
        num_warmup: 预热迭代次数
        num_iterations: 正式测量迭代次数
    
    Returns:
        (mean_time, std_time): 平均时间和标准差 (毫秒)
    """
    model.eval()
    model.to(device)
    
    dummy_input = torch.randn(*input_shape).to(device)
    
    # 预热
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(dummy_input)
    
    # 同步 CUDA
    if device == 'cuda':
        torch.cuda.synchronize()
    
    # 正式测量
    times = []
    with torch.no_grad():
        for _ in range(num_iterations):
            if device == 'cuda':
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                _ = model(dummy_input)
                end.record()
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end))
            else:
                import time
                start = time.time()
                _ = model(dummy_input)
                times.append((time.time() - start) * 1000)
    
    times = np.array(times)
    return times.mean(), times.std()


if __name__ == '__main__':
    # 测试指标模块
    print("=" * 50)
    print("测试评价指标模块")
    print("=" * 50)
    
    # 测试准确率计算
    batch_size = 32
    num_classes = 10
    
    output = torch.randn(batch_size, num_classes)
    target = torch.randint(0, num_classes, (batch_size,))
    
    top1, top5 = accuracy(output, target, topk=(1, 5))
    print(f"Top-1 准确率: {top1:.2f}%")
    print(f"Top-5 准确率: {top5:.2f}%")
    
    acc = compute_accuracy(output, target)
    print(f"简化版 Top-1 准确率: {acc:.2f}%")
    
    # 测试 AverageMeter
    meter = AverageMeter('Loss', ':.4f')
    for i in range(10):
        meter.update(np.random.random())
    print(f"AverageMeter 测试: {meter}")
    
    print("\n评价指标测试完成!")
