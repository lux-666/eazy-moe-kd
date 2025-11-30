"""
模型评估脚本

用法:
    # 评估 Teacher
    python eval.py --model_type teacher --checkpoint checkpoints/teacher_best.pth
    
    # 评估 Dense Student
    python eval.py --model_type dense --checkpoint checkpoints/dense_student_best.pth
    
    # 评估 MoE Student
    python eval.py --model_type moe --checkpoint checkpoints/moe_student_best.pth --num_experts 4 --top_k 2
"""

import os
import argparse
import torch
import torch.nn as nn
from tqdm import tqdm
import time

from models import create_teacher, create_dense_student, create_moe_student
from utils import (
    get_dataloaders, compute_accuracy, count_parameters_in_millions,
    measure_inference_time, AverageMeter
)
from utils.train_utils import load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description='模型评估')
    parser.add_argument('--model_type', type=str, required=True,
                        choices=['teacher', 'dense', 'moe'],
                        help='模型类型')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='模型检查点路径')
    parser.add_argument('--data_dir', type=str, default='./data',
                        help='数据目录')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='批次大小')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='数据加载线程数')
    
    # MoE 专用参数
    parser.add_argument('--num_experts', type=int, default=4,
                        help='MoE 专家数量')
    parser.add_argument('--top_k', type=int, default=2,
                        help='MoE top-k 值')
    parser.add_argument('--hidden_dim', type=int, default=256,
                        help='MoE 专家隐藏层维度')
    
    parser.add_argument('--device', type=str, default='cuda',
                        help='设备')
    parser.add_argument('--measure_time', action='store_true',
                        help='是否测量推理时间')
    
    return parser.parse_args()


@torch.no_grad()
def evaluate(model, test_loader, device, model_type='dense'):
    """
    评估模型
    
    Args:
        model: 待评估模型
        test_loader: 测试数据加载器
        device: 设备
        model_type: 模型类型
    
    Returns:
        评估指标字典
    """
    model.eval()
    
    criterion = nn.CrossEntropyLoss()
    loss_meter = AverageMeter('Loss', ':.4f')
    acc_meter = AverageMeter('Acc', ':.2f')
    
    # 用于混淆矩阵
    all_preds = []
    all_targets = []
    
    pbar = tqdm(test_loader, desc='评估中')
    
    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        
        # 前向传播
        outputs = model(images)
        
        # 处理不同模型的输出
        if isinstance(outputs, tuple):
            logits = outputs[0]  # (logits, aux_loss) 或 (logits, features)
        else:
            logits = outputs
        
        loss = criterion(logits, targets)
        acc = compute_accuracy(logits, targets)
        
        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(acc, images.size(0))
        
        # 记录预测和标签
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_targets.extend(targets.cpu().tolist())
        
        pbar.set_postfix({
            'loss': f'{loss_meter.avg:.4f}',
            'acc': f'{acc_meter.avg:.2f}%'
        })
    
    return {
        'loss': loss_meter.avg,
        'accuracy': acc_meter.avg,
        'predictions': all_preds,
        'targets': all_targets
    }


def main():
    args = parse_args()
    
    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}\n")
    
    # 创建数据加载器
    print("加载数据集...")
    dataloaders = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        val_split=0.1,
        num_workers=args.num_workers,
        use_imagenet_stats=True,
        image_size=224,
        seed=42
    )
    
    # 创建模型
    print(f"创建模型: {args.model_type}")
    if args.model_type == 'teacher':
        model = create_teacher(num_classes=10, pretrained=False)
    elif args.model_type == 'dense':
        model = create_dense_student(num_classes=10, pretrained=False)
    elif args.model_type == 'moe':
        model = create_moe_student(
            num_classes=10,
            pretrained=False,
            num_experts=args.num_experts,
            top_k=args.top_k,
            hidden_dim=args.hidden_dim
        )
    
    # 加载检查点
    print(f"加载检查点: {args.checkpoint}")
    if not os.path.exists(args.checkpoint):
        print(f"错误: 检查点文件不存在: {args.checkpoint}")
        return
    
    model, epoch, metrics = load_checkpoint(model, args.checkpoint, device=device)
    print(f"检查点加载完成 (epoch {epoch})")
    if metrics:
        print(f"训练时指标: {metrics}")
    
    model = model.to(device)
    
    # 打印模型信息
    num_params = count_parameters_in_millions(model)
    print(f"\n模型参数量: {num_params:.2f}M")
    
    if args.model_type == 'moe':
        moe_config = model.get_moe_config()
        print(f"MoE 配置: {moe_config}")
    
    # 评估模型
    print("\n在测试集上评估...")
    print("=" * 60)
    
    test_metrics = evaluate(
        model=model,
        test_loader=dataloaders['test'],
        device=device,
        model_type=args.model_type
    )
    
    print("\n评估结果:")
    print("=" * 60)
    print(f"测试集损失: {test_metrics['loss']:.4f}")
    print(f"测试集准确率: {test_metrics['accuracy']:.2f}%")
    print("=" * 60)
    
    # 测量推理时间
    if args.measure_time:
        print("\n测量推理时间...")
        mean_time, std_time = measure_inference_time(
            model=model,
            input_shape=(args.batch_size, 3, 224, 224),
            device=device,
            num_warmup=10,
            num_iterations=100
        )
        print(f"平均推理时间 (batch_size={args.batch_size}): {mean_time:.2f} ± {std_time:.2f} ms")
        print(f"每张图像推理时间: {mean_time / args.batch_size:.2f} ms")
    
    # 如果是 MoE 模型,打印专家使用统计
    if args.model_type == 'moe':
        print("\n重新评估以获取专家使用统计...")
        model.reset_usage_stats()
        _ = evaluate(model, dataloaders['test'], device, args.model_type)
        
        expert_stats = model.get_expert_usage_stats()
        print("\n专家使用统计:")
        print("=" * 60)
        for k, v in expert_stats.items():
            print(f"{k}: {v:.4f}")
        print("=" * 60)
    
    print("\n评估完成!")


if __name__ == '__main__':
    main()
