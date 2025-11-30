"""
MoE Student 知识蒸馏训练

用法:
    # 基本用法
    python train_kd_moe.py --config configs/kd_moe_sweep.yaml --alpha 0.3 --temperature 4.0
    
    # 带特征蒸馏
    python train_kd_moe.py --config configs/kd_moe_sweep.yaml --alpha 0.3 --temperature 4.0 --lambda_feat 0.01
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
from tqdm import tqdm

from models import create_teacher, create_moe_student
from utils import (
    set_seed, load_config, get_dataloaders,
    get_optimizer, get_scheduler, save_checkpoint,
    get_current_lr, TrainingLogger, count_parameters_in_millions,
    AverageMeter, compute_accuracy
)
from utils.distillation_losses import create_distillation_loss
from utils.train_utils import load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description='MoE Student 知识蒸馏训练')
    parser.add_argument('--config', type=str, default='configs/kd_moe_sweep.yaml',
                        help='配置文件路径')
    parser.add_argument('--teacher_checkpoint', type=str, default=None,
                        help='Teacher 检查点路径')
    parser.add_argument('--temperature', type=float, default=None,
                        help='蒸馏温度 T')
    parser.add_argument('--alpha', type=float, default=None,
                        help='CE 损失权重 α')
    parser.add_argument('--lambda_feat', type=float, default=None,
                        help='特征蒸馏权重 λ')
    parser.add_argument('--resume', type=str, default=None,
                        help='恢复训练的检查点路径')
    return parser.parse_args()


def train_one_epoch_kd_moe(model, teacher, train_loader, distill_criterion, optimizer, device, epoch, use_feat_distill):
    """MoE Student 知识蒸馏训练一个 epoch"""
    model.train()
    teacher.eval()
    
    loss_meter = AverageMeter('Loss', ':.4f')
    acc_meter = AverageMeter('Acc', ':.2f')
    ce_loss_meter = AverageMeter('CE', ':.4f')
    kd_loss_meter = AverageMeter('KD', ':.4f')
    aux_loss_meter = AverageMeter('Aux', ':.6f')
    
    if use_feat_distill:
        feat_loss_meter = AverageMeter('Feat', ':.6f')
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch} [Train KD]', leave=False)
    
    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        
        # Teacher 前向传播
        with torch.no_grad():
            if use_feat_distill:
                teacher_logits, teacher_features = teacher(images)
            else:
                teacher_logits = teacher(images)
                teacher_features = None
        
        # Student 前向传播 (MoE 返回 logits, aux_loss, [features])
        if use_feat_distill:
            student_logits, aux_loss, student_features = model(images)
        else:
            student_logits, aux_loss = model(images)
            student_features = None
        
        # 计算蒸馏损失
        total_loss, loss_dict = distill_criterion(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            targets=targets,
            student_features=student_features,
            teacher_features=teacher_features,
            aux_loss=aux_loss
        )
        
        # 反向传播
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        # 更新指标
        acc = compute_accuracy(student_logits, targets)
        loss_meter.update(total_loss.item(), images.size(0))
        ce_loss_meter.update(loss_dict['ce_loss'], images.size(0))
        kd_loss_meter.update(loss_dict['kd_loss'], images.size(0))
        aux_loss_meter.update(loss_dict.get('aux_loss', 0), images.size(0))
        acc_meter.update(acc, images.size(0))
        
        if use_feat_distill and 'feat_loss' in loss_dict:
            feat_loss_meter.update(loss_dict['feat_loss'], images.size(0))
        
        # 更新进度条
        postfix = {
            'loss': f'{loss_meter.avg:.4f}',
            'ce': f'{ce_loss_meter.avg:.4f}',
            'kd': f'{kd_loss_meter.avg:.4f}',
            'aux': f'{aux_loss_meter.avg:.6f}',
            'acc': f'{acc_meter.avg:.2f}%'
        }
        if use_feat_distill:
            postfix['feat'] = f'{feat_loss_meter.avg:.6f}'
        pbar.set_postfix(postfix)
    
    metrics = {
        'loss': loss_meter.avg,
        'ce_loss': ce_loss_meter.avg,
        'kd_loss': kd_loss_meter.avg,
        'aux_loss': aux_loss_meter.avg,
        'accuracy': acc_meter.avg
    }
    
    if use_feat_distill:
        metrics['feat_loss'] = feat_loss_meter.avg
    
    return metrics


@torch.no_grad()
def validate_moe(model, val_loader, criterion, device, epoch=0):
    """验证 MoE 模型"""
    model.eval()
    
    loss_meter = AverageMeter('Loss', ':.4f')
    acc_meter = AverageMeter('Acc', ':.2f')
    
    pbar = tqdm(val_loader, desc=f'Epoch {epoch} [Val]', leave=False)
    
    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        
        outputs = model(images)
        
        # MoE 返回 (logits, aux_loss) 或 (logits, aux_loss, features)
        if isinstance(outputs, tuple):
            logits = outputs[0]
            aux_loss = outputs[1]
        else:
            logits = outputs
            aux_loss = 0
        
        ce_loss = criterion(logits, targets)
        total_loss = ce_loss + aux_loss
        
        acc = compute_accuracy(logits, targets)
        
        loss_meter.update(total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss, images.size(0))
        acc_meter.update(acc, images.size(0))
        
        pbar.set_postfix({
            'loss': f'{loss_meter.avg:.4f}',
            'acc': f'{acc_meter.avg:.2f}%'
        })
    
    return {
        'loss': loss_meter.avg,
        'accuracy': acc_meter.avg
    }


def main():
    args = parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 命令行参数覆盖配置
    if args.temperature is not None:
        config['distillation']['temperature'] = args.temperature
    if args.alpha is not None:
        config['distillation']['alpha'] = args.alpha
    if args.lambda_feat is not None:
        config['distillation']['lambda_feat'] = args.lambda_feat
    if args.teacher_checkpoint is not None:
        config['model']['teacher']['checkpoint'] = args.teacher_checkpoint
    
    # 提取蒸馏参数
    T = config['distillation']['temperature']
    alpha = config['distillation']['alpha']
    lambda_feat = config['distillation']['lambda_feat']
    use_feat_distill = lambda_feat > 0
    
    # 设置随机种子
    set_seed(config['seed'])
    
    # 设备
    device = config['device'] if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    
    # 创建日志器
    exp_name = f'kd_moe_T{T}_a{alpha}_l{lambda_feat}'
    logger = TrainingLogger(
        log_dir=config['output']['log_dir'],
        experiment_name=exp_name,
        config=config
    )
    
    logger.info(f"蒸馏配置: T={T}, α={alpha}, λ={lambda_feat}")
    
    # 创建数据加载器
    logger.info("加载数据集...")
    dataloaders = get_dataloaders(
        data_dir=config['data']['data_dir'],
        batch_size=config['data']['batch_size'],
        val_split=config['data']['val_split'],
        num_workers=config['data']['num_workers'],
        use_imagenet_stats=True,
        image_size=224,
        seed=config['seed']
    )
    
    # 加载 Teacher 模型
    logger.info("加载 Teacher 模型...")
    teacher = create_teacher(
        num_classes=config['model']['teacher']['num_classes'],
        pretrained=False,
        return_features=use_feat_distill
    )
    teacher_checkpoint_path = config['model']['teacher']['checkpoint']
    if not os.path.exists(teacher_checkpoint_path):
        logger.info(f"警告: Teacher 检查点不存在: {teacher_checkpoint_path}")
        logger.info("将使用随机初始化的 Teacher (仅用于测试)")
    else:
        teacher, _, _ = load_checkpoint(teacher, teacher_checkpoint_path, device=device)
        logger.info(f"Teacher 检查点加载完成: {teacher_checkpoint_path}")
    
    teacher = teacher.to(device)
    teacher.eval()
    
    for param in teacher.parameters():
        param.requires_grad = False
    
    teacher_params = count_parameters_in_millions(teacher, trainable_only=False)
    logger.info(f"Teacher 参数量: {teacher_params:.2f}M")
    
    # 创建 MoE Student 模型
    logger.info("创建 MoE Student 模型...")
    student = create_moe_student(
        num_classes=config['model']['student']['num_classes'],
        pretrained=config['model']['student']['pretrained'],
        num_experts=config['model']['student']['moe']['num_experts'],
        top_k=config['model']['student']['moe']['top_k'],
        hidden_dim=config['model']['student']['moe']['hidden_dim'],
        dropout=config['model']['student']['moe']['dropout'],
        balance_loss_weight=config['training']['balance_loss_weight'],
        return_features=use_feat_distill
    )
    student = student.to(device)
    
    student_params = count_parameters_in_millions(student)
    moe_config = student.get_moe_config()
    logger.info(f"Student 参数量: {student_params:.2f}M")
    logger.info(f"参数量比例: {student_params / teacher_params:.2%}")
    logger.info(f"MoE 配置: {moe_config}")
    
    # 创建优化器
    optimizer = get_optimizer(
        model=student,
        optimizer_name=config['training']['optimizer'],
        lr=config['training']['lr'],
        momentum=config['training']['momentum'],
        weight_decay=config['training']['weight_decay']
    )
    
    # 创建学习率调度器
    main_scheduler, warmup_scheduler = get_scheduler(
        optimizer=optimizer,
        scheduler_name=config['training']['scheduler'],
        epochs=config['training']['epochs'],
        warmup_epochs=config['training']['warmup_epochs'],
        min_lr=config['training']['min_lr']
    )
    
    # 创建蒸馏损失
    student_dim = student.get_feature_dim() if use_feat_distill else 512
    teacher_dim = teacher.get_feature_dim() if use_feat_distill else 2048
    
    distill_criterion = create_distillation_loss(
        temperature=T,
        alpha=alpha,
        lambda_feat=lambda_feat,
        student_dim=student_dim,
        teacher_dim=teacher_dim
    )
    distill_criterion = distill_criterion.to(device)  # 移动到 GPU
    
    val_criterion = nn.CrossEntropyLoss()
    
    # 恢复训练
    start_epoch = 1
    best_acc = 0.0
    if args.resume:
        logger.info(f"从检查点恢复训练: {args.resume}")
        student, start_epoch, metrics = load_checkpoint(
            student, args.resume, optimizer, main_scheduler, device
        )
        start_epoch += 1
        best_acc = metrics.get('accuracy', 0.0)
        logger.info(f"从 epoch {start_epoch} 继续训练, 最佳准确率: {best_acc:.2f}%")
    
    # 训练循环
    logger.info("开始知识蒸馏训练...")
    
    for epoch in range(start_epoch, config['training']['epochs'] + 1):
        # 重置专家使用统计
        student.reset_usage_stats()
        
        # 使用 warmup 或主调度器
        if warmup_scheduler is not None and epoch <= config['training']['warmup_epochs']:
            current_scheduler = warmup_scheduler
        else:
            current_scheduler = main_scheduler
        
        current_lr = get_current_lr(optimizer)
        logger.info(f"\nEpoch {epoch}/{config['training']['epochs']} - LR: {current_lr:.6f}")
        
        # 训练一个 epoch
        train_metrics = train_one_epoch_kd_moe(
            model=student,
            teacher=teacher,
            train_loader=dataloaders['train'],
            distill_criterion=distill_criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            use_feat_distill=use_feat_distill
        )
        
        # 验证
        val_metrics = validate_moe(
            model=student,
            val_loader=dataloaders['val'],
            criterion=val_criterion,
            device=device,
            epoch=epoch
        )
        
        # 获取专家使用统计
        expert_stats = student.get_expert_usage_stats()
        
        # 记录日志
        train_metrics['lr'] = current_lr
        train_metrics.update(expert_stats)
        logger.log_train(epoch, train_metrics)
        logger.log_val(epoch, val_metrics)
        
        # 学习率调度
        if current_scheduler is not None:
            current_scheduler.step()
        
        # 保存检查点
        is_best = val_metrics['accuracy'] > best_acc
        if is_best:
            best_acc = val_metrics['accuracy']
        
        if epoch % config['output']['save_freq'] == 0 or is_best:
            checkpoint_path = os.path.join(
                config['output']['checkpoint_dir'],
                f'moe_kd_T{T}_a{alpha}_l{lambda_feat}_epoch_{epoch}.pth'
            )
            save_checkpoint(
                model=student,
                optimizer=optimizer,
                scheduler=main_scheduler,
                epoch=epoch,
                metrics=val_metrics,
                save_path=checkpoint_path,
                is_best=is_best
            )
            
            if is_best:
                logger.info(f"✓ 保存最佳模型! 验证准确率: {best_acc:.2f}%")
    
    # 在测试集上评估
    logger.info("\n在测试集上评估最佳模型...")
    best_model_path = os.path.join(
        config['output']['checkpoint_dir'],
        f'moe_kd_T{T}_a{alpha}_l{lambda_feat}_epoch_{epoch}_best.pth'
    )
    
    if os.path.exists(best_model_path):
        student, _, _ = load_checkpoint(student, best_model_path, device=device)
    
    test_metrics = validate_moe(
        model=student,
        val_loader=dataloaders['test'],
        criterion=val_criterion,
        device=device,
        epoch=0
    )
    
    logger.log_test(test_metrics)
    logger.info(f"测试集准确率: {test_metrics['accuracy']:.2f}%")
    
    logger.close()
    print("\n训练完成!")


if __name__ == '__main__':
    main()
