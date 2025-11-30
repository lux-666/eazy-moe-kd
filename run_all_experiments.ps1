# 批量运行脚本
# 用于自动运行所有实验

# 确保已激活环境
# conda activate moe_kd

Write-Host "========================================" -ForegroundColor Green
Write-Host "MoE Knowledge Distillation 批量实验脚本" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host ""

# 创建必要的目录
Write-Host "创建目录结构..." -ForegroundColor Yellow
New-Item -ItemType Directory -Force -Path "checkpoints" | Out-Null
New-Item -ItemType Directory -Force -Path "logs" | Out-Null
New-Item -ItemType Directory -Force -Path "results" | Out-Null
New-Item -ItemType Directory -Force -Path "data" | Out-Null

# 步骤 1: 训练 Teacher
Write-Host "`n[1/8] 训练 Teacher 模型..." -ForegroundColor Cyan
python train_teacher.py --config configs/base_teacher.yaml
if ($LASTEXITCODE -ne 0) {
    Write-Host "Teacher 训练失败!" -ForegroundColor Red
    exit 1
}

# 步骤 2: 训练 Dense Student (无 KD)
Write-Host "`n[2/8] 训练 Dense Student (无 KD)..." -ForegroundColor Cyan
python train_dense_student.py --config configs/base_dense_student.yaml
if ($LASTEXITCODE -ne 0) {
    Write-Host "Dense Student 训练失败!" -ForegroundColor Red
    exit 1
}

# 步骤 3: 训练 MoE Student (无 KD)
Write-Host "`n[3/8] 训练 MoE Student (无 KD)..." -ForegroundColor Cyan
python train_moe_student.py --config configs/base_moe_student.yaml
if ($LASTEXITCODE -ne 0) {
    Write-Host "MoE Student 训练失败!" -ForegroundColor Red
    exit 1
}

# 步骤 4: Dense Student KD 实验 (不同 alpha)
Write-Host "`n[4/8] Dense Student KD 实验 (扫描 alpha)..." -ForegroundColor Cyan

$alphas = @(0.1, 0.3, 0.5, 0.7)
foreach ($alpha in $alphas) {
    Write-Host "  训练 Dense KD with alpha=$alpha..." -ForegroundColor Yellow
    python train_kd_dense.py --config configs/kd_dense_sweep.yaml --alpha $alpha --temperature 4.0 --lambda_feat 0.0
}

# 步骤 5: Dense Student KD + Feature Distillation
Write-Host "`n[5/8] Dense Student KD + 特征蒸馏..." -ForegroundColor Cyan

$lambda_feats = @(0.01, 0.05)
foreach ($lf in $lambda_feats) {
    Write-Host "  训练 Dense KD with lambda_feat=$lf..." -ForegroundColor Yellow
    python train_kd_dense.py --config configs/kd_dense_sweep.yaml --alpha 0.3 --temperature 4.0 --lambda_feat $lf
}

# 步骤 6: MoE Student KD 实验 (不同 alpha)
Write-Host "`n[6/8] MoE Student KD 实验 (扫描 alpha)..." -ForegroundColor Cyan

foreach ($alpha in $alphas) {
    Write-Host "  训练 MoE KD with alpha=$alpha..." -ForegroundColor Yellow
    python train_kd_moe.py --config configs/kd_moe_sweep.yaml --alpha $alpha --temperature 4.0 --lambda_feat 0.0
}

# 步骤 7: MoE Student KD + Feature Distillation
Write-Host "`n[7/8] MoE Student KD + 特征蒸馏..." -ForegroundColor Cyan

foreach ($lf in $lambda_feats) {
    Write-Host "  训练 MoE KD with lambda_feat=$lf..." -ForegroundColor Yellow
    python train_kd_moe.py --config configs/kd_moe_sweep.yaml --alpha 0.3 --temperature 4.0 --lambda_feat $lf
}

# 步骤 8: 生成可视化结果
Write-Host "`n[8/8] 生成可视化结果..." -ForegroundColor Cyan
python plot_results.py --log_dir logs/ --output_dir results/

Write-Host "`n========================================" -ForegroundColor Green
Write-Host "所有实验完成!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host "检查点保存在: checkpoints/" -ForegroundColor Yellow
Write-Host "日志保存在: logs/" -ForegroundColor Yellow
Write-Host "结果图表保存在: results/" -ForegroundColor Yellow
