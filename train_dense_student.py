"""
训练 Dense Student 模型 (ResNet-18, 无知识蒸馏)

用法:
    python train_dense_student.py --config configs/base_dense_student.yaml
"""

import os
import sys
import argparse
import torch
import torch.nn as nn

from models import create_dense_student
from utils import (
    set_seed, load_config, get_dataloaders,
    get_optimizer, get_scheduler, save_checkpoint,
    train_one_epoch, validate, get_current_lr,
    TrainingLogger, count_parameters_in_millions
)


def parse_args():
    parser = argparse.ArgumentParser(description='训练 Dense Student 模型')
    parser.add_argument('--config', type=str, default='configs/base_dense_student.yaml',
                        help='配置文件路径')
    parser.add_argument('--resume', type=str, default=None,
                        help='恢复训练的检查点路径')
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 设置随机种子
    set_seed(config['seed'])
    
    # 设备
    device = config['device'] if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    
    # 创建日志器
    logger = TrainingLogger(
        log_dir=config['output']['log_dir'],
        experiment_name='dense_student',
        config=config
    )
    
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
    
    # 创建模型
    logger.info("创建 Dense Student 模型 (ResNet-18)...")
    model = create_dense_student(
        num_classes=config['model']['num_classes'],
        pretrained=config['model']['pretrained'],
        return_features=False
    )
    model = model.to(device)
    
    # 打印模型信息
    num_params = count_parameters_in_millions(model)
    logger.info(f"模型参数量: {num_params:.2f}M")
    
    # 创建优化器
    optimizer = get_optimizer(
        model=model,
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
    
    # 损失函数
    criterion = nn.CrossEntropyLoss()
    
    # 恢复训练
    start_epoch = 1
    best_acc = 0.0
    if args.resume:
        logger.info(f"从检查点恢复训练: {args.resume}")
        from utils.train_utils import load_checkpoint
        model, start_epoch, metrics = load_checkpoint(
            model, args.resume, optimizer, main_scheduler, device
        )
        start_epoch += 1
        best_acc = metrics.get('accuracy', 0.0)
        logger.info(f"从 epoch {start_epoch} 继续训练, 最佳准确率: {best_acc:.2f}%")
    
    # 训练循环
    logger.info("开始训练...")
    
    for epoch in range(start_epoch, config['training']['epochs'] + 1):
        # 使用 warmup 或主调度器
        if warmup_scheduler is not None and epoch <= config['training']['warmup_epochs']:
            current_scheduler = warmup_scheduler
        else:
            current_scheduler = main_scheduler
        
        current_lr = get_current_lr(optimizer)
        logger.info(f"\nEpoch {epoch}/{config['training']['epochs']} - LR: {current_lr:.6f}")
        
        # 训练一个 epoch
        train_metrics = train_one_epoch(
            model=model,
            train_loader=dataloaders['train'],
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            log_freq=config['output']['log_freq']
        )
        
        # 验证
        val_metrics = validate(
            model=model,
            val_loader=dataloaders['val'],
            criterion=criterion,
            device=device,
            epoch=epoch
        )
        
        # 记录日志
        train_metrics['lr'] = current_lr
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
                f'dense_student_epoch_{epoch}.pth'
            )
            save_checkpoint(
                model=model,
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
        'dense_student_epoch_' + str(epoch) + '_best.pth'
    )
    
    if os.path.exists(best_model_path):
        from utils.train_utils import load_checkpoint
        model, _, _ = load_checkpoint(model, best_model_path, device=device)
    
    test_metrics = validate(
        model=model,
        val_loader=dataloaders['test'],
        criterion=criterion,
        device=device,
        epoch=0
    )
    
    logger.log_test(test_metrics)
    logger.info(f"测试集准确率: {test_metrics['accuracy']:.2f}%")
    
    logger.close()
    print("\n训练完成!")


if __name__ == '__main__':
    main()
