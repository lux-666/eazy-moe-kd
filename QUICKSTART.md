# 快速开始指南

本文档提供完整的项目运行流程,从环境配置到实验运行。

## 步骤 0: 环境准备

### 创建 Conda 环境

```powershell
# 创建环境
conda create -n moe_kd python=3.10 -y
conda activate moe_kd

# 安装 PyTorch (CUDA 11.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 安装其他依赖
cd moe_kd_cifar10
pip install -r requirements.txt
```

### 或使用 venv

```powershell
# 创建虚拟环境
python -m venv venv
.\venv\Scripts\Activate.ps1

# 安装依赖
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## 步骤 1: 测试数据加载

```powershell
# 测试数据加载模块 (将自动下载 CIFAR-10)
python -m utils.dataset
```

预期输出:
```
数据集划分完成:
  训练集: 45000 样本
  验证集: 5000 样本
  测试集: 10000 样本
```

## 步骤 2: 训练 Teacher 模型 (ResNet-50)

```powershell
python train_teacher.py --config configs/base_teacher.yaml
```

**预计训练时间**: 
- GPU: ~2-3 小时 (50 epochs, RTX 5060)
- 预期准确率: ~92-93%

**检查点保存位置**: `checkpoints/teacher_best.pth`

## 步骤 3: 训练 Dense Student (无 KD Baseline)

```powershell
python train_dense_student.py --config configs/base_dense_student.yaml
```

**预计训练时间**: ~3-4 小时 (100 epochs)
**预期准确率**: ~90-91%
**检查点**: `checkpoints/dense_student_best.pth`

## 步骤 4: 训练 MoE Student (无 KD Baseline)

```powershell
python train_moe_student.py --config configs/base_moe_student.yaml
```

**预计训练时间**: ~3.5-4.5 小时 (100 epochs)
**预期准确率**: ~90.5-91.5%
**检查点**: `checkpoints/moe_student_best.pth`

## 步骤 5: Dense Student 知识蒸馏实验

### 5.1 基础 KD (不同 alpha 值)

```powershell
# α = 0.1
python train_kd_dense.py --config configs/kd_dense_sweep.yaml --alpha 0.1 --temperature 4.0 --lambda_feat 0.0

# α = 0.3 (推荐)
python train_kd_dense.py --config configs/kd_dense_sweep.yaml --alpha 0.3 --temperature 4.0 --lambda_feat 0.0

# α = 0.5
python train_kd_dense.py --config configs/kd_dense_sweep.yaml --alpha 0.5 --temperature 4.0 --lambda_feat 0.0

# α = 0.7
python train_kd_dense.py --config configs/kd_dense_sweep.yaml --alpha 0.7 --temperature 4.0 --lambda_feat 0.0
```

**预计每个实验**: ~3-4 小时
**预期准确率提升**: +1-2%

### 5.2 带特征蒸馏

```powershell
# 最佳 α + 特征蒸馏
python train_kd_dense.py --config configs/kd_dense_sweep.yaml --alpha 0.3 --temperature 4.0 --lambda_feat 0.01

python train_kd_dense.py --config configs/kd_dense_sweep.yaml --alpha 0.3 --temperature 4.0 --lambda_feat 0.05
```

## 步骤 6: MoE Student 知识蒸馏实验

### 6.1 基础 KD

```powershell
# α = 0.3 (推荐从 Dense 的最佳结果开始)
python train_kd_moe.py --config configs/kd_moe_sweep.yaml --alpha 0.3 --temperature 4.0 --lambda_feat 0.0

# 扫描其他 alpha
python train_kd_moe.py --config configs/kd_moe_sweep.yaml --alpha 0.1 --temperature 4.0 --lambda_feat 0.0
python train_kd_moe.py --config configs/kd_moe_sweep.yaml --alpha 0.5 --temperature 4.0 --lambda_feat 0.0
python train_kd_moe.py --config configs/kd_moe_sweep.yaml --alpha 0.7 --temperature 4.0 --lambda_feat 0.0
```

### 6.2 带特征蒸馏

```powershell
# 最佳 α + 特征蒸馏
python train_kd_moe.py --config configs/kd_moe_sweep.yaml --alpha 0.3 --temperature 4.0 --lambda_feat 0.01

python train_kd_moe.py --config configs/kd_moe_sweep.yaml --alpha 0.3 --temperature 4.0 --lambda_feat 0.05
```

**预期**: MoE + KD + Feat 可能达到 ~92-93% 的准确率

## 步骤 7: 模型评估

```powershell
# 评估 Teacher
python eval.py --model_type teacher --checkpoint checkpoints/teacher_best.pth --measure_time

# 评估 Dense Student (无 KD)
python eval.py --model_type dense --checkpoint checkpoints/dense_student_best.pth --measure_time

# 评估 Dense Student (KD)
python eval.py --model_type dense --checkpoint checkpoints/dense_kd_T4.0_a0.3_l0.0_best.pth --measure_time

# 评估 MoE Student (无 KD)
python eval.py --model_type moe --checkpoint checkpoints/moe_student_best.pth --num_experts 4 --top_k 2 --measure_time

# 评估 MoE Student (KD + Feat)
python eval.py --model_type moe --checkpoint checkpoints/moe_kd_T4.0_a0.3_l0.01_best.pth --num_experts 4 --top_k 2 --measure_time
```

## 步骤 8: 结果可视化

```powershell
# 生成所有可视化图表
python plot_results.py --log_dir logs/ --output_dir results/
```

生成的图表包括:
- 每个实验的训练/验证曲线
- 所有实验的准确率对比条形图
- 超参数扫描结果折线图 (alpha, temperature, lambda)

## 快速测试 (小规模验证)

如果想快速验证代码是否正常工作,可以修改配置文件减少 epoch:

```yaml
# 在配置文件中修改
training:
  epochs: 5  # 改为 5
```

然后运行:

```powershell
# 快速测试 Teacher
python train_teacher.py --config configs/base_teacher.yaml

# 快速测试 Dense Student
python train_dense_student.py --config configs/base_dense_student.yaml

# 快速测试 MoE Student
python train_moe_student.py --config configs/base_moe_student.yaml
```

## 预期实验结果汇总

| 模型 | 配置 | 预期准确率 | 参数量 |
|------|------|-----------|--------|
| Teacher | ResNet-50 | ~93% | 23.5M |
| Dense Student | ResNet-18, 无 KD | ~91% | 11.2M |
| Dense Student | ResNet-18, KD (α=0.3) | ~92% | 11.2M |
| Dense Student | ResNet-18, KD + Feat | ~92.5% | 11.2M |
| MoE Student | N=4, k=2, 无 KD | ~91.5% | ~11.7M |
| MoE Student | N=4, k=2, KD (α=0.3) | ~92.5% | ~11.7M |
| MoE Student | N=4, k=2, KD + Feat | ~93% | ~11.7M |

## 常见问题

### 1. CUDA out of memory

降低 batch_size:

```yaml
# configs/*.yaml
data:
  batch_size: 64  # 从 128 降到 64
```

### 2. num_workers 错误 (Windows)

将 num_workers 设为 0:

```yaml
data:
  num_workers: 0
```

### 3. 训练太慢

- 减少 epochs (测试时用 5-10 epochs)
- 确认使用了 GPU (`device: cuda`)
- 检查 CUDA 是否正确安装: `python -c "import torch; print(torch.cuda.is_available())"`

### 4. 找不到 Teacher 检查点

确保先训练 Teacher 并将检查点路径正确配置在 `configs/kd_*.yaml` 中:

```yaml
model:
  teacher:
    checkpoint: ./checkpoints/teacher_best.pth
```

## 目录结构说明

训练完成后的目录结构:

```
moe_kd_cifar10/
├── checkpoints/           # 模型检查点
│   ├── teacher_best.pth
│   ├── dense_student_best.pth
│   ├── moe_student_best.pth
│   ├── dense_kd_*.pth
│   └── moe_kd_*.pth
├── logs/                  # 训练日志和 CSV
│   ├── teacher_*/
│   ├── dense_student_*/
│   ├── kd_dense_*/
│   └── kd_moe_*/
├── results/               # 可视化结果
│   ├── *_curves.png
│   ├── accuracy_comparison.png
│   └── *_sweep.png
└── data/                  # CIFAR-10 数据 (自动下载)
```

## 技术报告建议内容

完成所有实验后,技术报告可包含:

1. **引言**: 知识蒸馏和 MoE 的背景
2. **方法**: 
   - Teacher/Student 架构设计
   - MoE Head 实现细节
   - 蒸馏损失函数
3. **实验设置**: 超参数、数据集、训练细节
4. **结果**:
   - 表格: 各模型准确率对比
   - 图表: 训练曲线、超参数扫描结果
   - 分析: MoE vs Dense, KD 的影响
5. **结论**: 主要发现和未来工作

祝实验顺利! 🚀
