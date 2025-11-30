"""
Dense Student 模型: ResNet-18
封装 torchvision 提供的 ResNet-18,作为普通 Student baseline
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Optional, Tuple, Union


class ResNetDenseStudent(nn.Module):
    """
    ResNet-18 Dense Student 模型
    
    特点:
    - 轻量级架构,参数量约为 ResNet-50 的 1/4
    - 可选返回特征向量 (用于特征蒸馏)
    """
    
    def __init__(
        self,
        num_classes: int = 10,
        pretrained: bool = False,
        return_features: bool = False
    ):
        """
        初始化 Dense Student 模型
        
        Args:
            num_classes: 类别数
            pretrained: 是否使用 ImageNet 预训练权重
            return_features: 是否返回特征向量
        """
        super().__init__()
        
        self.return_features = return_features
        
        # 加载 ResNet-18
        if pretrained:
            weights = models.ResNet18_Weights.IMAGENET1K_V1
            self.backbone = models.resnet18(weights=weights)
        else:
            self.backbone = models.resnet18(weights=None)
        
        # 获取特征维度
        self.feature_dim = self.backbone.fc.in_features  # 512
        
        # 替换分类头
        self.backbone.fc = nn.Linear(self.feature_dim, num_classes)
    
    def forward(self, x: torch.Tensor) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        前向传播
        
        Args:
            x: 输入图像, shape (B, 3, H, W)
        
        Returns:
            如果 return_features=False: logits, shape (B, num_classes)
            如果 return_features=True: (logits, features), features shape (B, feature_dim)
        """
        if not self.return_features:
            return self.backbone(x)
        
        # 提取特征
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        
        x = self.backbone.avgpool(x)
        features = torch.flatten(x, 1)  # (B, 512)
        
        logits = self.backbone.fc(features)
        
        return logits, features
    
    def get_feature_dim(self) -> int:
        """获取特征维度"""
        return self.feature_dim
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        仅提取特征向量 (不经过分类头)
        
        Args:
            x: 输入图像
        
        Returns:
            特征向量, shape (B, feature_dim)
        """
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        
        x = self.backbone.avgpool(x)
        features = torch.flatten(x, 1)
        
        return features


def create_dense_student(
    num_classes: int = 10,
    pretrained: bool = False,
    return_features: bool = False
) -> ResNetDenseStudent:
    """
    创建 Dense Student 模型的工厂函数
    
    Args:
        num_classes: 类别数
        pretrained: 是否使用预训练权重
        return_features: 是否返回特征
    
    Returns:
        ResNetDenseStudent 模型
    """
    return ResNetDenseStudent(
        num_classes=num_classes,
        pretrained=pretrained,
        return_features=return_features
    )


if __name__ == '__main__':
    # 测试 Dense Student 模型
    print("=" * 50)
    print("测试 ResNet-18 Dense Student 模型")
    print("=" * 50)
    
    # 创建模型
    model = create_dense_student(num_classes=10, pretrained=False, return_features=True)
    
    # 统计参数量
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {num_params:,} ({num_params / 1e6:.2f}M)")
    print(f"可训练参数量: {num_trainable:,} ({num_trainable / 1e6:.2f}M)")
    
    # 测试前向传播
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    
    dummy_input = torch.randn(4, 3, 224, 224).to(device)
    
    with torch.no_grad():
        logits, features = model(dummy_input)
    
    print(f"\n输入形状: {dummy_input.shape}")
    print(f"输出 logits 形状: {logits.shape}")
    print(f"输出 features 形状: {features.shape}")
    print(f"特征维度: {model.get_feature_dim()}")
    
    # 测试不返回特征的情况
    model.return_features = False
    with torch.no_grad():
        logits_only = model(dummy_input)
    print(f"仅输出 logits 形状: {logits_only.shape}")
    
    # 测试特征提取
    with torch.no_grad():
        feats = model.extract_features(dummy_input)
    print(f"extract_features 输出形状: {feats.shape}")
    
    print("\nDense Student 模型测试完成!")
