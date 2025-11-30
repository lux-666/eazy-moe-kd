"""
Mixture-of-Experts (MoE) Head 模块

实现一个轻量级的稀疏 MoE 分类头:
- N 个 Expert (每个是小 MLP)
- 1 个 Router/Gate 网络
- Top-k 路由策略
- 负载均衡损失
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class Expert(nn.Module):
    """
    单个专家网络
    
    结构: Linear -> ReLU -> Dropout -> Linear
    输入维度: input_dim
    输出维度: output_dim (num_classes)
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        dropout: float = 0.1
    ):
        """
        初始化专家网络
        
        Args:
            input_dim: 输入特征维度
            hidden_dim: 隐藏层维度
            output_dim: 输出维度 (类别数)
            dropout: Dropout 概率
        """
        super().__init__()
        
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入特征, shape (B, input_dim)
        
        Returns:
            输出 logits, shape (B, output_dim)
        """
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class Router(nn.Module):
    """
    路由器 (Gate) 网络
    
    计算每个样本分配给各个专家的概率
    """
    
    def __init__(
        self,
        input_dim: int,
        num_experts: int,
        noise_std: float = 0.1
    ):
        """
        初始化路由器
        
        Args:
            input_dim: 输入特征维度
            num_experts: 专家数量
            noise_std: 训练时添加的噪声标准差 (用于探索)
        """
        super().__init__()
        
        self.num_experts = num_experts
        self.noise_std = noise_std
        
        self.gate = nn.Linear(input_dim, num_experts)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        计算路由概率
        
        Args:
            x: 输入特征, shape (B, input_dim)
        
        Returns:
            路由概率, shape (B, num_experts)
        """
        logits = self.gate(x)
        
        # 训练时添加噪声以鼓励探索
        if self.training and self.noise_std > 0:
            noise = torch.randn_like(logits) * self.noise_std
            logits = logits + noise
        
        # Softmax 得到概率
        probs = F.softmax(logits, dim=-1)
        
        return probs


class MoEHead(nn.Module):
    """
    Mixture-of-Experts 分类头
    
    结构:
    - Router: 计算每个样本分配给各专家的概率
    - Experts: N 个专家网络
    - Top-k Routing: 只激活 top-k 个专家
    - 输出: 加权求和的 logits
    """
    
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        num_experts: int = 4,
        top_k: int = 2,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        noise_std: float = 0.1,
        balance_loss_weight: float = 0.01
    ):
        """
        初始化 MoE Head
        
        Args:
            input_dim: 输入特征维度 (backbone 输出维度)
            num_classes: 类别数
            num_experts: 专家数量 (N)
            top_k: 每个样本激活的专家数 (k)
            hidden_dim: 专家隐藏层维度
            dropout: Dropout 概率
            noise_std: 路由噪声标准差
            balance_loss_weight: 负载均衡损失权重 (β)
        """
        super().__init__()
        
        self.num_experts = num_experts
        self.top_k = top_k
        self.balance_loss_weight = balance_loss_weight
        
        # 路由器
        self.router = Router(input_dim, num_experts, noise_std)
        
        # 专家网络
        self.experts = nn.ModuleList([
            Expert(input_dim, hidden_dim, num_classes, dropout)
            for _ in range(num_experts)
        ])
        
        # 用于记录负载均衡统计
        self.register_buffer('expert_usage', torch.zeros(num_experts))
        self.register_buffer('total_samples', torch.tensor(0.0))
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入特征, shape (B, input_dim)
        
        Returns:
            (logits, aux_loss): 
                logits shape (B, num_classes)
                aux_loss: 负载均衡辅助损失 (标量)
        """
        batch_size = x.size(0)
        
        # 1. 计算路由概率
        router_probs = self.router(x)  # (B, N)
        
        # 2. 选择 top-k 专家
        topk_probs, topk_indices = torch.topk(router_probs, self.top_k, dim=-1)  # (B, k)
        
        # 重新归一化 top-k 概率
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)  # (B, k)
        
        # 3. 计算所有专家的输出
        # 为了简单和效率,我们计算所有专家的输出,然后用 mask 选择
        expert_outputs = torch.stack(
            [expert(x) for expert in self.experts], dim=1
        )  # (B, N, num_classes)
        
        # 4. 根据 top-k 选择并加权
        # 创建 mask: 只保留 top-k 的专家
        mask = torch.zeros(batch_size, self.num_experts, device=x.device)
        mask.scatter_(1, topk_indices, 1.0)  # (B, N)
        
        # 将未选中专家的概率置零
        masked_probs = router_probs * mask  # (B, N)
        # 重新归一化
        masked_probs = masked_probs / masked_probs.sum(dim=-1, keepdim=True)  # (B, N)
        
        # 加权求和
        logits = torch.einsum('bn,bnc->bc', masked_probs, expert_outputs)  # (B, num_classes)
        
        # 5. 计算负载均衡损失
        aux_loss = self._compute_balance_loss(router_probs)
        
        # 6. 更新专家使用统计 (用于监控)
        if self.training:
            with torch.no_grad():
                self.expert_usage += mask.sum(dim=0)
                self.total_samples += batch_size
        
        return logits, aux_loss * self.balance_loss_weight
    
    def _compute_balance_loss(self, router_probs: torch.Tensor) -> torch.Tensor:
        """
        计算负载均衡损失
        
        目标: 让每个专家被使用的概率趋于均匀
        
        L_balance = N * sum(u_i^2), where u_i = mean(router_probs[:, i])
        
        Args:
            router_probs: 路由概率, shape (B, N)
        
        Returns:
            负载均衡损失 (标量)
        """
        # 计算每个专家的平均使用概率
        avg_probs = router_probs.mean(dim=0)  # (N,)
        
        # 计算负载均衡损失
        # 当所有专家使用均匀时 (avg_probs = 1/N), 此损失最小
        balance_loss = self.num_experts * (avg_probs ** 2).sum()
        
        return balance_loss
    
    def get_expert_usage_stats(self) -> dict:
        """
        获取专家使用统计
        
        Returns:
            包含每个专家使用比例的字典
        """
        if self.total_samples > 0:
            usage = self.expert_usage / self.total_samples
            return {
                f'expert_{i}_usage': usage[i].item()
                for i in range(self.num_experts)
            }
        return {}
    
    def reset_usage_stats(self):
        """重置专家使用统计"""
        self.expert_usage.zero_()
        self.total_samples.zero_()


class MoEHeadV2(nn.Module):
    """
    MoE Head 的优化版本
    
    使用更高效的实现:
    - 只计算被选中专家的输出 (节省计算)
    - 适用于专家数量较多的情况
    """
    
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        num_experts: int = 4,
        top_k: int = 2,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        noise_std: float = 0.1,
        balance_loss_weight: float = 0.01
    ):
        super().__init__()
        
        self.num_experts = num_experts
        self.top_k = top_k
        self.balance_loss_weight = balance_loss_weight
        
        self.router = Router(input_dim, num_experts, noise_std)
        
        self.experts = nn.ModuleList([
            Expert(input_dim, hidden_dim, num_classes, dropout)
            for _ in range(num_experts)
        ])
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = x.size(0)
        num_classes = self.experts[0].fc2.out_features
        
        # 计算路由概率
        router_probs = self.router(x)
        
        # 选择 top-k
        topk_probs, topk_indices = torch.topk(router_probs, self.top_k, dim=-1)
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)
        
        # 初始化输出
        final_output = torch.zeros(batch_size, num_classes, device=x.device)
        
        # 只计算被选中的专家
        for k in range(self.top_k):
            expert_idx = topk_indices[:, k]  # (B,)
            expert_weight = topk_probs[:, k:k+1]  # (B, 1)
            
            # 按专家分组处理
            for i in range(self.num_experts):
                mask = (expert_idx == i)
                if mask.any():
                    expert_input = x[mask]
                    expert_output = self.experts[i](expert_input)
                    final_output[mask] += expert_weight[mask] * expert_output
        
        # 计算负载均衡损失
        aux_loss = self._compute_balance_loss(router_probs)
        
        return final_output, aux_loss * self.balance_loss_weight
    
    def _compute_balance_loss(self, router_probs: torch.Tensor) -> torch.Tensor:
        avg_probs = router_probs.mean(dim=0)
        balance_loss = self.num_experts * (avg_probs ** 2).sum()
        return balance_loss


def create_moe_head(
    input_dim: int = 512,
    num_classes: int = 10,
    num_experts: int = 4,
    top_k: int = 2,
    hidden_dim: int = 256,
    dropout: float = 0.1,
    balance_loss_weight: float = 0.01,
    use_efficient: bool = False
) -> nn.Module:
    """
    创建 MoE Head 的工厂函数
    
    Args:
        input_dim: 输入特征维度
        num_classes: 类别数
        num_experts: 专家数量
        top_k: 激活的专家数
        hidden_dim: 专家隐藏层维度
        dropout: Dropout 概率
        balance_loss_weight: 负载均衡损失权重
        use_efficient: 是否使用高效版本
    
    Returns:
        MoE Head 模块
    """
    if use_efficient:
        return MoEHeadV2(
            input_dim=input_dim,
            num_classes=num_classes,
            num_experts=num_experts,
            top_k=top_k,
            hidden_dim=hidden_dim,
            dropout=dropout,
            balance_loss_weight=balance_loss_weight
        )
    else:
        return MoEHead(
            input_dim=input_dim,
            num_classes=num_classes,
            num_experts=num_experts,
            top_k=top_k,
            hidden_dim=hidden_dim,
            dropout=dropout,
            balance_loss_weight=balance_loss_weight
        )


if __name__ == '__main__':
    # 测试 MoE Head
    print("=" * 50)
    print("测试 MoE Head 模块")
    print("=" * 50)
    
    # 参数配置
    batch_size = 8
    input_dim = 512
    num_classes = 10
    num_experts = 4
    top_k = 2
    
    # 创建 MoE Head
    moe_head = MoEHead(
        input_dim=input_dim,
        num_classes=num_classes,
        num_experts=num_experts,
        top_k=top_k,
        hidden_dim=256,
        balance_loss_weight=0.01
    )
    
    # 统计参数量
    num_params = sum(p.numel() for p in moe_head.parameters())
    print(f"MoE Head 参数量: {num_params:,}")
    
    # 测试前向传播
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    moe_head = moe_head.to(device)
    moe_head.train()
    
    dummy_input = torch.randn(batch_size, input_dim).to(device)
    
    logits, aux_loss = moe_head(dummy_input)
    
    print(f"\n输入形状: {dummy_input.shape}")
    print(f"输出 logits 形状: {logits.shape}")
    print(f"负载均衡损失: {aux_loss.item():.6f}")
    
    # 打印专家使用统计
    print("\n专家使用统计:")
    stats = moe_head.get_expert_usage_stats()
    for k, v in stats.items():
        print(f"  {k}: {v:.4f}")
    
    # 测试多个 batch
    print("\n测试多个 batch 后的专家使用统计:")
    for _ in range(10):
        dummy_input = torch.randn(batch_size, input_dim).to(device)
        _ = moe_head(dummy_input)
    
    stats = moe_head.get_expert_usage_stats()
    for k, v in stats.items():
        print(f"  {k}: {v:.4f}")
    
    print("\nMoE Head 测试完成!")
