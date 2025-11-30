"""
蒸馏损失函数模块

包含:
- Logit 蒸馏 (Hinton KD)
- 特征蒸馏 (Feature Distillation)
- 负载均衡损失 (Load Balancing Loss)
- 组合损失函数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class KLDivLossWithTemperature(nn.Module):
    """
    带温度的 KL 散度损失
    
    用于 Logit 蒸馏:
    L_KD = T^2 * KL(softmax(z_t/T) || softmax(z_s/T))
    """
    
    def __init__(self, temperature: float = 4.0, reduction: str = 'batchmean'):
        """
        初始化
        
        Args:
            temperature: 蒸馏温度 T
            reduction: 损失归约方式
        """
        super().__init__()
        self.temperature = temperature
        self.reduction = reduction
    
    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor
    ) -> torch.Tensor:
        """
        计算 KL 散度损失
        
        Args:
            student_logits: Student 输出, shape (B, C)
            teacher_logits: Teacher 输出, shape (B, C)
        
        Returns:
            KL 散度损失
        """
        # 软化概率分布
        student_probs = F.log_softmax(student_logits / self.temperature, dim=-1)
        teacher_probs = F.softmax(teacher_logits / self.temperature, dim=-1)
        
        # KL 散度 (注意: PyTorch 的 kl_div 需要 log_probs 在前)
        kl_loss = F.kl_div(student_probs, teacher_probs, reduction=self.reduction)
        
        # 乘以 T^2 以保持梯度量级
        return kl_loss * (self.temperature ** 2)


class FeatureDistillationLoss(nn.Module):
    """
    特征蒸馏损失
    
    L_feat = ||f_t - f_s||_2^2
    
    可选: 使用投影层将 Student 特征投影到 Teacher 特征空间
    """
    
    def __init__(
        self,
        student_dim: int,
        teacher_dim: int,
        use_projection: bool = True,
        normalize: bool = False
    ):
        """
        初始化
        
        Args:
            student_dim: Student 特征维度
            teacher_dim: Teacher 特征维度
            use_projection: 是否使用投影层
            normalize: 是否对特征进行 L2 归一化
        """
        super().__init__()
        
        self.normalize = normalize
        
        # 如果维度不同,需要投影层
        if use_projection and student_dim != teacher_dim:
            self.projection = nn.Linear(student_dim, teacher_dim)
        else:
            self.projection = None
    
    def forward(
        self,
        student_features: torch.Tensor,
        teacher_features: torch.Tensor
    ) -> torch.Tensor:
        """
        计算特征蒸馏损失
        
        Args:
            student_features: Student 特征, shape (B, D_s)
            teacher_features: Teacher 特征, shape (B, D_t)
        
        Returns:
            特征蒸馏损失
        """
        # 投影 (如果需要)
        if self.projection is not None:
            student_features = self.projection(student_features)
        
        # 归一化 (如果需要)
        if self.normalize:
            student_features = F.normalize(student_features, p=2, dim=-1)
            teacher_features = F.normalize(teacher_features, p=2, dim=-1)
        
        # MSE 损失
        loss = F.mse_loss(student_features, teacher_features)
        
        return loss


class DistillationLoss(nn.Module):
    """
    综合蒸馏损失
    
    L = α * L_CE + (1-α) * L_KD + λ * L_feat + β * L_balance
    
    其中:
    - L_CE: 交叉熵损失 (硬标签)
    - L_KD: KL 散度损失 (软标签)
    - L_feat: 特征蒸馏损失
    - L_balance: 负载均衡损失 (MoE 专用,由模型返回)
    """
    
    def __init__(
        self,
        temperature: float = 4.0,
        alpha: float = 0.3,
        lambda_feat: float = 0.0,
        student_dim: int = 512,
        teacher_dim: int = 2048,
        use_feature_distillation: bool = False
    ):
        """
        初始化
        
        Args:
            temperature: 蒸馏温度 T
            alpha: CE 损失权重 α (KD 损失权重为 1-α)
            lambda_feat: 特征蒸馏损失权重 λ
            student_dim: Student 特征维度
            teacher_dim: Teacher 特征维度
            use_feature_distillation: 是否使用特征蒸馏
        """
        super().__init__()
        
        self.alpha = alpha
        self.lambda_feat = lambda_feat
        self.use_feature_distillation = use_feature_distillation
        
        # CE 损失
        self.ce_loss = nn.CrossEntropyLoss()
        
        # KL 散度损失
        self.kl_loss = KLDivLossWithTemperature(temperature=temperature)
        
        # 特征蒸馏损失 (可选)
        if use_feature_distillation and lambda_feat > 0:
            self.feat_loss = FeatureDistillationLoss(
                student_dim=student_dim,
                teacher_dim=teacher_dim,
                use_projection=True
            )
        else:
            self.feat_loss = None
    
    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        targets: torch.Tensor,
        student_features: Optional[torch.Tensor] = None,
        teacher_features: Optional[torch.Tensor] = None,
        aux_loss: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, dict]:
        """
        计算综合蒸馏损失
        
        Args:
            student_logits: Student 输出 logits
            teacher_logits: Teacher 输出 logits
            targets: 真实标签
            student_features: Student 特征 (特征蒸馏用)
            teacher_features: Teacher 特征 (特征蒸馏用)
            aux_loss: 辅助损失 (如 MoE 的负载均衡损失)
        
        Returns:
            (total_loss, loss_dict): 总损失和各项损失的字典
        """
        loss_dict = {}
        
        # 1. CE 损失 (硬标签)
        ce_loss = self.ce_loss(student_logits, targets)
        loss_dict['ce_loss'] = ce_loss.item()
        
        # 2. KL 散度损失 (软标签)
        kd_loss = self.kl_loss(student_logits, teacher_logits)
        loss_dict['kd_loss'] = kd_loss.item()
        
        # 组合 CE 和 KD
        total_loss = self.alpha * ce_loss + (1 - self.alpha) * kd_loss
        
        # 3. 特征蒸馏损失 (可选)
        if self.feat_loss is not None and student_features is not None and teacher_features is not None:
            feat_loss = self.feat_loss(student_features, teacher_features)
            loss_dict['feat_loss'] = feat_loss.item()
            total_loss = total_loss + self.lambda_feat * feat_loss
        
        # 4. 辅助损失 (如负载均衡)
        if aux_loss is not None:
            loss_dict['aux_loss'] = aux_loss.item()
            total_loss = total_loss + aux_loss
        
        loss_dict['total_loss'] = total_loss.item()
        
        return total_loss, loss_dict


def create_distillation_loss(
    temperature: float = 4.0,
    alpha: float = 0.3,
    lambda_feat: float = 0.0,
    student_dim: int = 512,
    teacher_dim: int = 2048
) -> DistillationLoss:
    """
    创建蒸馏损失函数的工厂函数
    
    Args:
        temperature: 蒸馏温度 T
        alpha: CE 损失权重 α
        lambda_feat: 特征蒸馏损失权重 λ
        student_dim: Student 特征维度
        teacher_dim: Teacher 特征维度
    
    Returns:
        DistillationLoss 实例
    """
    use_feature_distillation = lambda_feat > 0
    
    return DistillationLoss(
        temperature=temperature,
        alpha=alpha,
        lambda_feat=lambda_feat,
        student_dim=student_dim,
        teacher_dim=teacher_dim,
        use_feature_distillation=use_feature_distillation
    )


if __name__ == '__main__':
    # 测试蒸馏损失模块
    print("=" * 50)
    print("测试蒸馏损失模块")
    print("=" * 50)
    
    batch_size = 8
    num_classes = 10
    student_dim = 512
    teacher_dim = 2048
    
    # 创建模拟数据
    student_logits = torch.randn(batch_size, num_classes)
    teacher_logits = torch.randn(batch_size, num_classes)
    targets = torch.randint(0, num_classes, (batch_size,))
    student_features = torch.randn(batch_size, student_dim)
    teacher_features = torch.randn(batch_size, teacher_dim)
    aux_loss = torch.tensor(0.05)
    
    # 测试 KL 散度损失
    print("\n1. 测试 KL 散度损失:")
    kl_loss_fn = KLDivLossWithTemperature(temperature=4.0)
    kl_loss = kl_loss_fn(student_logits, teacher_logits)
    print(f"   KL 散度损失: {kl_loss.item():.6f}")
    
    # 测试特征蒸馏损失
    print("\n2. 测试特征蒸馏损失:")
    feat_loss_fn = FeatureDistillationLoss(
        student_dim=student_dim,
        teacher_dim=teacher_dim,
        use_projection=True
    )
    feat_loss = feat_loss_fn(student_features, teacher_features)
    print(f"   特征蒸馏损失: {feat_loss.item():.6f}")
    
    # 测试综合蒸馏损失 (不含特征蒸馏)
    print("\n3. 测试综合蒸馏损失 (不含特征蒸馏):")
    distill_loss_fn = create_distillation_loss(
        temperature=4.0,
        alpha=0.3,
        lambda_feat=0.0
    )
    total_loss, loss_dict = distill_loss_fn(
        student_logits, teacher_logits, targets,
        aux_loss=aux_loss
    )
    print(f"   总损失: {total_loss.item():.6f}")
    for k, v in loss_dict.items():
        print(f"   {k}: {v:.6f}")
    
    # 测试综合蒸馏损失 (含特征蒸馏)
    print("\n4. 测试综合蒸馏损失 (含特征蒸馏):")
    distill_loss_fn = create_distillation_loss(
        temperature=4.0,
        alpha=0.3,
        lambda_feat=0.01,
        student_dim=student_dim,
        teacher_dim=teacher_dim
    )
    total_loss, loss_dict = distill_loss_fn(
        student_logits, teacher_logits, targets,
        student_features=student_features,
        teacher_features=teacher_features,
        aux_loss=aux_loss
    )
    print(f"   总损失: {total_loss.item():.6f}")
    for k, v in loss_dict.items():
        print(f"   {k}: {v:.6f}")
    
    print("\n蒸馏损失测试完成!")
