"""
结果可视化脚本

用法:
    python plot_results.py --log_dir logs/ --output_dir results/
"""

import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import glob
import json


def parse_args():
    parser = argparse.ArgumentParser(description='绘制实验结果')
    parser.add_argument('--log_dir', type=str, default='./logs',
                        help='日志目录')
    parser.add_argument('--output_dir', type=str, default='./results',
                        help='输出目录')
    parser.add_argument('--dpi', type=int, default=150,
                        help='图像 DPI')
    return parser.parse_args()


def load_metrics_from_csv(csv_path):
    """从 CSV 文件加载指标"""
    try:
        df = pd.read_csv(csv_path)
        return df
    except Exception as e:
        print(f"加载 {csv_path} 失败: {e}")
        return None


def find_experiment_dirs(log_dir):
    """查找所有实验目录"""
    exp_dirs = []
    for d in Path(log_dir).iterdir():
        if d.is_dir():
            exp_dirs.append(d)
    return exp_dirs


def plot_training_curves(exp_dir, output_dir, dpi=150):
    """绘制训练曲线"""
    exp_name = exp_dir.name
    
    # 读取训练和验证指标
    train_csv = exp_dir / 'train_metrics.csv'
    val_csv = exp_dir / 'val_metrics.csv'
    
    if not train_csv.exists() or not val_csv.exists():
        print(f"跳过 {exp_name}: 缺少 CSV 文件")
        return
    
    train_df = load_metrics_from_csv(train_csv)
    val_df = load_metrics_from_csv(val_csv)
    
    if train_df is None or val_df is None:
        return
    
    # 创建图形
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 绘制损失曲线
    axes[0].plot(train_df['epoch'], train_df['loss'], label='Train Loss', linewidth=2)
    axes[0].plot(val_df['epoch'], val_df['loss'], label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title(f'{exp_name} - Loss', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # 绘制准确率曲线
    axes[1].plot(train_df['epoch'], train_df['accuracy'], label='Train Acc', linewidth=2)
    axes[1].plot(val_df['epoch'], val_df['accuracy'], label='Val Acc', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1].set_title(f'{exp_name} - Accuracy', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图像
    output_path = Path(output_dir) / f'{exp_name}_curves.png'
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close()
    
    print(f"✓ 保存训练曲线: {output_path}")


def plot_comparison(log_dir, output_dir, dpi=150):
    """绘制多个实验的比较图"""
    exp_dirs = find_experiment_dirs(log_dir)
    
    if not exp_dirs:
        print("未找到实验目录")
        return
    
    # 收集所有实验的最终测试结果
    results = []
    
    for exp_dir in exp_dirs:
        test_json = exp_dir / 'test_metrics.json'
        if test_json.exists():
            with open(test_json, 'r') as f:
                test_metrics = json.load(f)
                results.append({
                    'experiment': exp_dir.name,
                    'accuracy': test_metrics.get('accuracy', 0),
                    'loss': test_metrics.get('loss', 0)
                })
    
    if not results:
        print("未找到测试结果")
        return
    
    # 创建 DataFrame
    df = pd.DataFrame(results)
    df = df.sort_values('accuracy', ascending=False)
    
    # 绘制准确率对比
    fig, ax = plt.subplots(figsize=(12, 6))
    
    bars = ax.barh(df['experiment'], df['accuracy'])
    
    # 为每个条形添加数值标签
    for i, (bar, acc) in enumerate(zip(bars, df['accuracy'])):
        ax.text(acc + 0.5, bar.get_y() + bar.get_height() / 2, 
                f'{acc:.2f}%', 
                va='center', fontsize=10, fontweight='bold')
    
    ax.set_xlabel('Test Accuracy (%)', fontsize=12)
    ax.set_title('实验准确率对比', fontsize=14, fontweight='bold')
    ax.grid(True, axis='x', alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图像
    output_path = Path(output_dir) / 'accuracy_comparison.png'
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close()
    
    print(f"✓ 保存准确率对比图: {output_path}")
    
    # 打印结果表格
    print("\n实验结果汇总:")
    print("=" * 80)
    print(df.to_string(index=False))
    print("=" * 80)


def plot_hyperparameter_sweep(log_dir, output_dir, param_name='alpha', dpi=150):
    """绘制超参数扫描结果"""
    exp_dirs = find_experiment_dirs(log_dir)
    
    # 筛选包含特定超参数的实验
    results = []
    for exp_dir in exp_dirs:
        exp_name = exp_dir.name
        
        # 从实验名称解析超参数
        if param_name in exp_name.lower() or f'{param_name[0]}' in exp_name:
            test_json = exp_dir / 'test_metrics.json'
            if test_json.exists():
                # 尝试从名称解析参数值
                try:
                    # 例如: kd_dense_T4.0_a0.3_l0.0
                    parts = exp_name.split('_')
                    param_value = None
                    for part in parts:
                        if part.startswith(param_name[0]) or part.startswith(param_name):
                            param_value = float(part[1:] if len(part) > 1 else part[len(param_name):])
                            break
                    
                    if param_value is not None:
                        with open(test_json, 'r') as f:
                            test_metrics = json.load(f)
                            results.append({
                                'param_value': param_value,
                                'accuracy': test_metrics.get('accuracy', 0),
                                'experiment': exp_name
                            })
                except:
                    continue
    
    if not results:
        print(f"未找到包含超参数 '{param_name}' 的实验")
        return
    
    # 创建 DataFrame 并排序
    df = pd.DataFrame(results)
    df = df.sort_values('param_value')
    
    # 绘制曲线
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(df['param_value'], df['accuracy'], marker='o', linewidth=2, markersize=8)
    
    # 添加数值标签
    for x, y in zip(df['param_value'], df['accuracy']):
        ax.text(x, y + 0.3, f'{y:.2f}', ha='center', fontsize=9)
    
    ax.set_xlabel(f'{param_name.capitalize()}', fontsize=12)
    ax.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax.set_title(f'{param_name.capitalize()} vs Accuracy', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图像
    output_path = Path(output_dir) / f'{param_name}_sweep.png'
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close()
    
    print(f"✓ 保存超参数扫描图: {output_path}")


def main():
    args = parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("=" * 80)
    print("实验结果可视化")
    print("=" * 80)
    
    # 查找所有实验
    exp_dirs = find_experiment_dirs(args.log_dir)
    print(f"\n找到 {len(exp_dirs)} 个实验目录")
    
    # 为每个实验绘制训练曲线
    print("\n绘制训练曲线...")
    for exp_dir in exp_dirs:
        plot_training_curves(exp_dir, args.output_dir, args.dpi)
    
    # 绘制实验对比图
    print("\n绘制实验对比...")
    plot_comparison(args.log_dir, args.output_dir, args.dpi)
    
    # 绘制超参数扫描结果
    print("\n绘制超参数扫描结果...")
    for param in ['alpha', 'temperature', 'lambda']:
        plot_hyperparameter_sweep(args.log_dir, args.output_dir, param, args.dpi)
    
    print(f"\n所有图像已保存到: {args.output_dir}")
    print("=" * 80)


if __name__ == '__main__':
    # 设置绘图风格
    sns.set_style('whitegrid')
    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['font.size'] = 10
    
    main()
