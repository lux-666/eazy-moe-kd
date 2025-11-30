"""
日志记录模块
包含控制台日志、CSV 日志、TensorBoard 日志
"""

import os
import csv
import json
import logging
from datetime import datetime
from typing import Dict, Any, Optional, List
from pathlib import Path


def setup_logger(
    name: str,
    log_dir: str,
    level: int = logging.INFO,
    console: bool = True
) -> logging.Logger:
    """
    设置日志记录器
    
    Args:
        name: 日志器名称
        log_dir: 日志目录
        level: 日志级别
        console: 是否输出到控制台
    
    Returns:
        logging.Logger: 配置好的日志器
    """
    os.makedirs(log_dir, exist_ok=True)
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 避免重复添加 handler
    if logger.handlers:
        logger.handlers.clear()
    
    # 文件处理器
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'{name}_{timestamp}.log')
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(level)
    
    # 格式器
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # 控制台处理器
    if console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    return logger


class CSVLogger:
    """
    CSV 日志记录器
    用于记录训练过程中的指标
    """
    
    def __init__(self, log_dir: str, filename: str = 'metrics.csv'):
        """
        初始化 CSV 日志器
        
        Args:
            log_dir: 日志目录
            filename: CSV 文件名
        """
        os.makedirs(log_dir, exist_ok=True)
        self.log_path = os.path.join(log_dir, filename)
        self.file = None
        self.writer = None
        self.fieldnames = None
    
    def log(self, metrics: Dict[str, Any]):
        """
        记录一行指标
        
        Args:
            metrics: 指标字典
        """
        if self.file is None:
            # 首次写入，创建文件和写入表头
            self.fieldnames = list(metrics.keys())
            self.file = open(self.log_path, 'w', newline='', encoding='utf-8')
            self.writer = csv.DictWriter(self.file, fieldnames=self.fieldnames)
            self.writer.writeheader()
        
        self.writer.writerow(metrics)
        self.file.flush()
    
    def close(self):
        """关闭文件"""
        if self.file is not None:
            self.file.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class TrainingLogger:
    """
    综合训练日志器
    整合控制台日志和 CSV 日志
    """
    
    def __init__(
        self,
        log_dir: str,
        experiment_name: str,
        config: Optional[Dict] = None
    ):
        """
        初始化训练日志器
        
        Args:
            log_dir: 日志目录
            experiment_name: 实验名称
            config: 实验配置 (可选)
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.log_dir = os.path.join(log_dir, f'{experiment_name}_{timestamp}')
        os.makedirs(self.log_dir, exist_ok=True)
        
        self.experiment_name = experiment_name
        
        # 设置控制台日志
        self.logger = setup_logger(
            name=experiment_name,
            log_dir=self.log_dir
        )
        
        # 设置 CSV 日志
        self.train_csv = CSVLogger(self.log_dir, 'train_metrics.csv')
        self.val_csv = CSVLogger(self.log_dir, 'val_metrics.csv')
        
        # 保存配置
        if config is not None:
            self.save_config(config)
    
    def save_config(self, config: Dict):
        """保存实验配置"""
        config_path = os.path.join(self.log_dir, 'config.json')
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
    
    def info(self, message: str):
        """记录信息日志"""
        self.logger.info(message)
    
    def log_train(self, epoch: int, metrics: Dict[str, float]):
        """
        记录训练指标
        
        Args:
            epoch: 当前 epoch
            metrics: 指标字典
        """
        metrics['epoch'] = epoch
        self.train_csv.log(metrics)
        
        # 格式化输出
        msg = f"[Train] Epoch {epoch}"
        for k, v in metrics.items():
            if k != 'epoch':
                if isinstance(v, float):
                    msg += f" | {k}: {v:.4f}"
                else:
                    msg += f" | {k}: {v}"
        self.logger.info(msg)
    
    def log_val(self, epoch: int, metrics: Dict[str, float]):
        """
        记录验证指标
        
        Args:
            epoch: 当前 epoch
            metrics: 指标字典
        """
        metrics['epoch'] = epoch
        self.val_csv.log(metrics)
        
        # 格式化输出
        msg = f"[Val] Epoch {epoch}"
        for k, v in metrics.items():
            if k != 'epoch':
                if isinstance(v, float):
                    msg += f" | {k}: {v:.4f}"
                else:
                    msg += f" | {k}: {v}"
        self.logger.info(msg)
    
    def log_test(self, metrics: Dict[str, float]):
        """记录测试指标"""
        msg = "[Test]"
        for k, v in metrics.items():
            if isinstance(v, float):
                msg += f" | {k}: {v:.4f}"
            else:
                msg += f" | {k}: {v}"
        self.logger.info(msg)
        
        # 保存到单独的文件
        test_path = os.path.join(self.log_dir, 'test_metrics.json')
        with open(test_path, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2)
    
    def close(self):
        """关闭所有日志器"""
        self.train_csv.close()
        self.val_csv.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def load_csv_log(log_path: str) -> List[Dict]:
    """
    加载 CSV 日志文件
    
    Args:
        log_path: CSV 文件路径
    
    Returns:
        List[Dict]: 日志记录列表
    """
    records = []
    with open(log_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # 尝试转换数值
            record = {}
            for k, v in row.items():
                try:
                    record[k] = float(v)
                except ValueError:
                    record[k] = v
            records.append(record)
    return records


if __name__ == '__main__':
    # 测试日志模块
    print("=" * 50)
    print("测试日志记录模块")
    print("=" * 50)
    
    # 测试 TrainingLogger
    with TrainingLogger(
        log_dir='./logs',
        experiment_name='test_experiment',
        config={'lr': 0.1, 'batch_size': 128}
    ) as logger:
        for epoch in range(1, 4):
            # 模拟训练指标
            train_metrics = {
                'loss': 2.0 - epoch * 0.3,
                'accuracy': 50 + epoch * 10
            }
            logger.log_train(epoch, train_metrics)
            
            # 模拟验证指标
            val_metrics = {
                'loss': 2.1 - epoch * 0.25,
                'accuracy': 48 + epoch * 9
            }
            logger.log_val(epoch, val_metrics)
        
        # 测试指标
        logger.log_test({'accuracy': 85.5, 'loss': 0.45})
    
    print("\n日志记录测试完成!")
