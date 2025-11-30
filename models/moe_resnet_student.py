"""
MoE Student 模型: ResNet-18 + MoE Head
将 ResNet-18 的分类头替换为稀疏 MoE Head
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Tuple, Union, Optional

from .moe_head import MoEHead, create_moe_head


class MoEResNetStudent(nn.Module):
    """
    ResNet-18 + MoE Head Student 模型
    
    结构:
    - Backbone: ResNet-18 (去掉最后的 FC 层)
    - Head: MoE Head (N 个专家 + Router + Top-k routing)
    
    特点:
    - 保持 ResNet-18 的特征提取能力
    - 使用稀疏 MoE Head 增加模型容量,同时控制计算量
    - 可返回特征向量用于特征蒸馏
    """
    
    def __init__(
        self,
        num_classes: int = 10,
        pretrained: bool = False,
        num_experts: int = 4,
        top_k: int = 2,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        balance_loss_weight: float = 0.01,
        return_features: bool = False
    ):
        """
        初始化 MoE Student 模型
        
        Args:
            num_classes: 类别数
            pretrained: 是否使用 ImageNet 预训练权重
            num_experts: 专家数量 (N)
            top_k: 每个样本激活的专家数 (k)
            hidden_dim: 专家隐藏层维度
            dropout: Dropout 概率
            balance_loss_weight: 负载均衡损失权重 (β)
            return_features: 是否返回特征向量
        """
        super().__init__()
        
        self.return_features = return_features
        self.num_experts = num_experts
        self.top_k = top_k
        
        # 加载 ResNet-18 backbone
        if pretrained:
            weights = models.ResNet18_Weights.IMAGENET1K_V1
            resnet = models.resnet18(weights=weights)
        else:
            resnet = models.resnet18(weights=None)
        
        # 获取特征维度
        self.feature_dim = resnet.fc.in_features  # 512
        
        # 构建 backbone (去掉最后的 FC 层)
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.avgpool = resnet.avgpool
        
        # MoE Head
        self.moe_head = MoEHead(
            input_dim=self.feature_dim,
            num_classes=num_classes,
            num_experts=num_experts,
            top_k=top_k,
            hidden_dim=hidden_dim,
            dropout=dropout,
            balance_loss_weight=balance_loss_weight
        )
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        提取特征向量 (backbone 输出)
        
        Args:
            x: 输入图像, shape (B, 3, H, W)
        
        Returns:
            特征向量, shape (B, feature_dim)
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        features = torch.flatten(x, 1)
        
        return features
    
    def forward(
        self, x: torch.Tensor
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        前向传播
        
        Args:
            x: 输入图像, shape (B, 3, H, W)
        
        Returns:
            如果 return_features=False: (logits, aux_loss)
                logits shape (B, num_classes)
                aux_loss: 负载均衡辅助损失
            如果 return_features=True: (logits, aux_loss, features)
                features shape (B, feature_dim)
        """
        # 提取特征
        features = self.extract_features(x)
        
        # MoE Head
        logits, aux_loss = self.moe_head(features)
        
        if self.return_features:
            return logits, aux_loss, features
        else:
            return logits, aux_loss
    
    def get_feature_dim(self) -> int:
        """获取特征维度"""
        return self.feature_dim
    
    def get_moe_config(self) -> dict:
        """获取 MoE 配置"""
        return {
            'num_experts': self.num_experts,
            'top_k': self.top_k,
            'feature_dim': self.feature_dim
        }
    
    def get_expert_usage_stats(self) -> dict:
        """获取专家使用统计"""
        return self.moe_head.get_expert_usage_stats()
    
    def reset_usage_stats(self):
        """重置专家使用统计"""
        self.moe_head.reset_usage_stats()


def create_moe_student(
    num_classes: int = 10,
    pretrained: bool = False,
    num_experts: int = 4,
    top_k: int = 2,
    hidden_dim: int = 256,
    dropout: float = 0.1,
    balance_loss_weight: float = 0.01,
    return_features: bool = False
) -> MoEResNetStudent:
    """
    创建 MoE Student 模型的工厂函数
    
    Args:
        num_classes: 类别数
        pretrained: 是否使用预训练权重
        num_experts: 专家数量
        top_k: 激活的专家数
        hidden_dim: 专家隐藏层维度
        dropout: Dropout 概率
        balance_loss_weight: 负载均衡损失权重
        return_features: 是否返回特征
    
    Returns:
        MoEResNetStudent 模型
    """
    return MoEResNetStudent(
        num_classes=num_classes,
        pretrained=pretrained,
        num_experts=num_experts,
        top_k=top_k,
        hidden_dim=hidden_dim,
        dropout=dropout,
        balance_loss_weight=balance_loss_weight,
        return_features=return_features
    )


if __name__ == '__main__':
    # 测试 MoE Student 模型
    print("=" * 50)
    print("测试 MoE ResNet-18 Student 模型")
    print("=" * 50)
    
    # 创建模型
    model = create_moe_student(
        num_classes=10,
        pretrained=False,
        num_experts=4,
        top_k=2,
        hidden_dim=256,
        balance_loss_weight=0.01,
        return_features=True
    )
    
    # 统计参数量
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {num_params:,} ({num_params / 1e6:.2f}M)")
    print(f"可训练参数量: {num_trainable:,} ({num_trainable / 1e6:.2f}M)")
    
    # 与 Dense Student 比较
    from .resnet_dense_student import create_dense_student
    dense_model = create_dense_student(num_classes=10)
    dense_params = sum(p.numel() for p in dense_model.parameters())
    print(f"Dense Student 参数量: {dense_params:,} ({dense_params / 1e6:.2f}M)")
    print(f"MoE 额外参数: {(num_params - dense_params):,} ({(num_params - dense_params) / 1e6:.2f}M)")
    
    # 打印 MoE 配置
    print(f"\nMoE 配置: {model.get_moe_config()}")
    
    # 测试前向传播
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    model.train()
    
    dummy_input = torch.randn(4, 3, 224, 224).to(device)
    
    logits, aux_loss, features = model(dummy_input)
    
    print(f"\n输入形状: {dummy_input.shape}")
    print(f"输出 logits 形状: {logits.shape}")
    print(f"输出 features 形状: {features.shape}")
    print(f"负载均衡损失: {aux_loss.item():.6f}")
    print(f"特征维度: {model.get_feature_dim()}")
    
    # 测试不返回特征的情况
    model.return_features = False
    logits, aux_loss = model(dummy_input)
    print(f"\n不返回特征时:")
    print(f"输出 logits 形状: {logits.shape}")
    print(f"负载均衡损失: {aux_loss.item():.6f}")
    
    # 测试推理时间
    print("\n测试推理时间...")
    model.eval()
    
    import time
    
    # Warmup
    for _ in range(10):
        with torch.no_grad():
            _ = model(dummy_input)
    
    if device == 'cuda':
        torch.cuda.synchronize()
    
    # 计时
    times = []
    for _ in range(100):
        start = time.time()
        with torch.no_grad():
            _ = model(dummy_input)
        if device == 'cuda':
            torch.cuda.synchronize()
        times.append((time.time() - start) * 1000)
    
    print(f"平均推理时间: {sum(times) / len(times):.2f} ms")
    
    print("\nMoE Student 模型测试完成!")
