# MoE Knowledge Distillation on CIFAR-10

基于 Mixture-of-Experts 学生模型的知识蒸馏实证研究 —— 以 CIFAR-10 为例

## 项目结构

```
moe_kd_cifar10/
├── configs/                    # 配置文件
├── models/                     # 模型定义
├── utils/                      # 工具函数
├── checkpoints/               # 模型权重保存目录
├── logs/                      # 训练日志
├── results/                   # 实验结果
├── train_teacher.py           # 训练 Teacher
├── train_dense_student.py     # 训练 Dense Student
├── train_moe_student.py       # 训练 MoE Student
├── train_kd_dense.py          # Dense Student KD 训练
├── train_kd_moe.py            # MoE Student KD 训练
├── eval.py                    # 模型评估
└── plot_results.py            # 结果可视化
```

## 环境安装

```bash
# 创建 conda 环境
conda create -n moe_kd python=3.10 -y
conda activate moe_kd

# 安装 PyTorch (CUDA 11.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 安装其他依赖
pip install -r requirements.txt
```

## 快速开始

### 1. 训练 Teacher (ResNet-50)
```bash
python train_teacher.py --config configs/base_teacher.yaml
```

### 2. 训练 Dense Student (ResNet-18, 无 KD)
```bash
python train_dense_student.py --config configs/base_dense_student.yaml
```

### 3. 训练 MoE Student (ResNet-18 + MoE Head, 无 KD)
```bash
python train_moe_student.py --config configs/base_moe_student.yaml
```

### 4. MoE Student 知识蒸馏 (仅 Logits)
```bash
python train_kd_moe.py --config configs/kd_moe_sweep.yaml --alpha 0.3 --temperature 4.0 --lambda_feat 0.0
```

### 5. MoE Student 知识蒸馏 (Logits + Feature)
```bash
python train_kd_moe.py --config configs/kd_moe_sweep.yaml --alpha 0.3 --temperature 4.0 --lambda_feat 0.01
```

### 6. 模型评估
```bash
python eval.py --model_type teacher --checkpoint checkpoints/teacher_best.pth
python eval.py --model_type dense --checkpoint checkpoints/dense_student_best.pth
python eval.py --model_type moe --checkpoint checkpoints/moe_student_best.pth
```

### 7. 绘制结果
```bash
python plot_results.py --log_dir logs/ --output_dir results/
```

## 实验配置

### 超参数说明
- `T` (temperature): 蒸馏温度, 推荐值 4.0
- `α` (alpha): CE 损失权重, 范围 (0,1), 推荐扫描 {0.1, 0.3, 0.5, 0.7}
- `λ` (lambda_feat): 特征蒸馏权重, 推荐扫描 {0, 0.01, 0.05}
- `β` (beta): 负载均衡权重, 推荐值 0.01
- `N` (num_experts): 专家数量, 推荐 4 或 8
- `k` (top_k): 激活专家数, 推荐 2

## 预期结果

| 模型 | 蒸馏策略 | 预期准确率 | 提升 |
|------|---------|-----------|------|
| Teacher (ResNet-50) | - | ~93% | - |
| Dense Student (ResNet-18) | 无 KD | ~91% | baseline |
| MoE Student (N=4, k=2) | 无 KD | ~91.5% | - |
| MoE Student (N=4, k=2) | Logits KD (λ=0) | ~92.5% | +1.0% |
| MoE Student (N=4, k=2) | Logits + Feature KD (λ=0.01) | ~93.0% | +1.5% |
