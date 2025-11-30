"""
测试所有模块是否正常工作

用法:
    python test_modules.py
"""

import sys
import torch

print("=" * 80)
print("测试所有模块")
print("=" * 80)

# 测试 1: 导入检查
print("\n[1/6] 测试模块导入...")
try:
    from models import create_teacher, create_dense_student, create_moe_student
    from utils import get_dataloaders, set_seed, TrainingLogger
    from utils.distillation_losses import create_distillation_loss
    print("✓ 所有模块导入成功")
except Exception as e:
    print(f"✗ 模块导入失败: {e}")
    sys.exit(1)

# 测试 2: 设备检查
print("\n[2/6] 检查 CUDA 可用性...")
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"  设备: {device}")
if device == 'cuda':
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print("✓ CUDA 可用")
else:
    print("⚠ CUDA 不可用,将使用 CPU (速度较慢)")

# 测试 3: 数据加载
print("\n[3/6] 测试数据加载...")
try:
    from utils import get_dataloaders
    dataloaders = get_dataloaders(
        data_dir='./data',
        batch_size=4,
        val_split=0.1,
        num_workers=0,  # Windows 安全设置
        image_size=224,
        seed=42
    )
    
    # 测试一个批次
    for images, labels in dataloaders['train']:
        print(f"  训练批次形状: images={images.shape}, labels={labels.shape}")
        break
    
    print("✓ 数据加载正常")
except Exception as e:
    print(f"✗ 数据加载失败: {e}")
    sys.exit(1)

# 测试 4: 模型创建
print("\n[4/6] 测试模型创建...")
try:
    # Teacher
    teacher = create_teacher(num_classes=10, pretrained=False)
    teacher_params = sum(p.numel() for p in teacher.parameters()) / 1e6
    print(f"  Teacher (ResNet-50): {teacher_params:.2f}M 参数")
    
    # Dense Student
    dense = create_dense_student(num_classes=10, pretrained=False)
    dense_params = sum(p.numel() for p in dense.parameters()) / 1e6
    print(f"  Dense Student (ResNet-18): {dense_params:.2f}M 参数")
    
    # MoE Student
    moe = create_moe_student(
        num_classes=10, 
        pretrained=False,
        num_experts=4,
        top_k=2,
        hidden_dim=256
    )
    moe_params = sum(p.numel() for p in moe.parameters()) / 1e6
    print(f"  MoE Student (ResNet-18 + MoE): {moe_params:.2f}M 参数")
    
    print("✓ 模型创建成功")
except Exception as e:
    print(f"✗ 模型创建失败: {e}")
    sys.exit(1)

# 测试 5: 前向传播
print("\n[5/6] 测试模型前向传播...")
try:
    dummy_input = torch.randn(2, 3, 224, 224).to(device)
    
    # Teacher
    teacher = teacher.to(device)
    with torch.no_grad():
        teacher_out = teacher(dummy_input)
    print(f"  Teacher 输出: {teacher_out.shape}")
    
    # Dense Student
    dense = dense.to(device)
    with torch.no_grad():
        dense_out = dense(dummy_input)
    print(f"  Dense Student 输出: {dense_out.shape}")
    
    # MoE Student
    moe = moe.to(device)
    with torch.no_grad():
        moe_out, aux_loss = moe(dummy_input)
    print(f"  MoE Student 输出: {moe_out.shape}, aux_loss: {aux_loss.item():.6f}")
    
    print("✓ 前向传播正常")
except Exception as e:
    print(f"✗ 前向传播失败: {e}")
    sys.exit(1)

# 测试 6: 蒸馏损失
print("\n[6/6] 测试蒸馏损失...")
try:
    from utils.distillation_losses import create_distillation_loss
    
    criterion = create_distillation_loss(
        temperature=4.0,
        alpha=0.3,
        lambda_feat=0.01,
        student_dim=512,
        teacher_dim=2048
    )
    
    student_logits = torch.randn(2, 10).to(device)
    teacher_logits = torch.randn(2, 10).to(device)
    targets = torch.randint(0, 10, (2,)).to(device)
    student_features = torch.randn(2, 512).to(device)
    teacher_features = torch.randn(2, 2048).to(device)
    
    loss, loss_dict = criterion(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        targets=targets,
        student_features=student_features,
        teacher_features=teacher_features
    )
    
    print(f"  总损失: {loss.item():.4f}")
    print(f"  CE 损失: {loss_dict['ce_loss']:.4f}")
    print(f"  KD 损失: {loss_dict['kd_loss']:.4f}")
    print(f"  特征损失: {loss_dict.get('feat_loss', 0):.6f}")
    
    print("✓ 蒸馏损失正常")
except Exception as e:
    print(f"✗ 蒸馏损失失败: {e}")
    sys.exit(1)

# 完成
print("\n" + "=" * 80)
print("✓ 所有测试通过! 系统可以正常运行")
print("=" * 80)
print("\n下一步:")
print("  1. 运行 'python train_teacher.py --config configs/base_teacher.yaml' 训练 Teacher")
print("  2. 查看 QUICKSTART.md 了解完整实验流程")
print("  3. 或运行 '.\\run_all_experiments.ps1' 自动执行所有实验")
