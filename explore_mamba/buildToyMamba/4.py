import math
import numpy as np
import torch
from mpmath import eps
from torch import nn
import torch.nn.functional as F
from torch.nn import RMSNorm


class MambaCoreStage2(nn.Module):
    def __init__(self, d):
        super().__init__()
        # 1. 高效参数投影：一个线性层同时产生∆, B, C的“原始值”
        self.x_proj = nn.Linear(d, 3 * d, bias=False)
        # 2. 状态衰减速率参数（保持对角A矩阵的简化假设）
        self.log_lambda = nn.Parameter(torch.zeros(d))
        # 3. 跳跃连接参数：允许输入信号绕过SSM直接到达输出
        self.D = nn.Parameter(torch.ones(d))

    def forward(self, u):  # u: [T, D]
        dt_b_c = self.x_proj(u)  # [B, T, 3D]
        dt_raw, B_raw, C_raw = dt_b_c.chunk(3, dim=-1)

        dt = F.softplus(dt_raw)
        lambda_ = torch.exp(self.log_lambda)

        # 自动 broadcast 到 [B, T, D]
        a = torch.exp(-dt * lambda_)  # [B, T, D]
        b = 1.0 - a
        d = b * (B_raw * u)

        x = selective_scan(a, d)  # [B, T, D]
        y = C_raw * x + self.D * u  # [B, T, D]

        return y

class MambaBlockStage3(nn.Module):
    def __init__(self, d, kernel_size=4):
        super().__init__()

        # ⭐ 新增：Norm（论文是 RMSNorm，这里用 LayerNorm）
        self.norm = nn.LayerNorm(d)

        # 1. 输入投影（特征混合）
        self.in_proj = nn.Linear(d, d)


        # 2. gate 分支（z）
        self.gate_proj = nn.Linear(d, d)

        # 3. SSM Core（Stage 2）
        self.ssm = MambaCoreStage2(d)

        # 4. 输出投影
        self.out_proj = nn.Linear(d, d)

    def forward(self, x):  # x: [T, D]
        # 1. Norm（非常关键）
        x_norm = self.norm(x)
        u = self.in_proj(x_norm)          # [B，T, D]
        z = torch.sigmoid(self.gate_proj(x))  # [B，T, D]

        # 3. Conv1D（注意维度）
        u = u.transpose(1, 2)  # [B, D, T]
        u = self.conv(u)
        u = u[..., :x.shape[1]]  # ⭐ 裁掉多出来的 padding（causal）
        u = u.transpose(1, 2)  # [B, T, D]

        # Gate + 输出投影 + 残差
        y = self.ssm(u)              # [B，T, D]
        y = y * z                    # gate

        return x + self.out_proj(y)  # residual

def selective_scan(a, d):
    """
    a: [B, T, D]
    d: [B, T, D]
    """
    P = torch.cumprod(a, dim=1)
    eps = torch.finfo(P.dtype).eps
    d_div_P = d / (P + eps)
    S = torch.cumsum(d_div_P, dim=1)
    x = P * S
    return x

B, T, D = 2, 16, 32
x = torch.randn(B, T, D)

block = MambaBlockStage3(D)
y = block(x)

print(y.shape)  # 应该是 [2, 16, 32]

