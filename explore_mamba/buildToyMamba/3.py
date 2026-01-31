import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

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
        dt_b_c = self.x_proj(u)  # [T, 3D]
        dt_raw, B_raw, C_raw = dt_b_c.chunk(3, dim=-1)

        dt = F.softplus(dt_raw)
        lambda_ = torch.exp(self.log_lambda)

        a = torch.exp(-dt * lambda_)    # [T, D]
        b = 1.0 - a                     # [T, D]
        d = b * (B_raw * u)             # [T, D]

        x = selective_scan(a, d)            # [T, D]
        y = C_raw * x + self.D * u          # [T, D]

        # T, D = u.shape
        # # 4. 初始化状态x为全零向量
        # x = torch.zeros(D, device=u.device)
        # ys = []
        # # 5. 将对数参数转换回正数λ
        # lambda_ = torch.exp(self.log_lambda)
        # for t in range(T):
        #     # 1. 核心：单次投影，同时生成∆、B、C的“原始”张量
        #     xbc = self.x_proj(u[t])
        #     # 2. 将投影结果沿最后一个维度均匀切分为三份
        #     # 此时 dt_raw, B_raw, C_raw 形状均为 [D]
        #     dt_raw, B_raw, C_raw = xbc.chunk(3, dim=-1)
        #     # 3. 离散化步长∆（时间间隔）的处理
        #     # 使用softplus确保 dt > 0
        #     dt = F.softplus(dt_raw)
        #     # 4. 计算状态保留系数a和输入混合系数b
        #     a = torch.exp(-dt * lambda_) # 状态衰减因子 (0 < a < 1]
        #     b = 1.0 - a  # 输入注入因子 (0 < b < 1)
        #     # 5. 状态更新方程（SSM核心递归）
        #     # a * x: 保留部分旧状态
        #     # b * (B_raw * u[t]): 注入经B权重调制后的新输入
        #     # 注意：这里B_raw作为权重，直接与输入u[t]逐元素相乘
        #     x = a * x + b * (B_raw * u[t])
        #     # 6. 输出方程（生成该时间步的最终输出）
        #     # C_raw * x: 状态x经过输出权重C调制
        #     # self.D * u[t]: 跳跃连接，输入直接绕开SSM影响输出
        #     # 两者相加形成完整输出
        #     y = C_raw * x + self.D * u[t]
        #     ys.append(y)
        return y

class MambaBlockStage3(nn.Module):
    def __init__(self, d):
        super().__init__()

        # 1. 输入投影（特征混合）
        self.in_proj = nn.Linear(d, d)

        # 2. gate 分支（z）
        self.gate_proj = nn.Linear(d, d)

        # 3. SSM Core（Stage 2）
        self.ssm = MambaCoreStage2(d)

        # 4. 输出投影
        self.out_proj = nn.Linear(d, d)

    def forward(self, x):  # x: [T, D]
        u = self.in_proj(x)          # [T, D]
        z = torch.sigmoid(self.gate_proj(x))  # [T, D]

        y = self.ssm(u)              # [T, D]
        y = y * z                    # gate

        return x + self.out_proj(y)  # residual



def selective_scan(a, d):
    """
    a: [T, D]
    d: [T, D]
    returns x: [T, D]
    x_t = a_t * x_{t-1} + d_t
    """
    # prefix product: P_t = a_t * a_{t-1} * ... * a_1
    P = torch.cumprod(a, dim=0)  # [T, D]

    # compute prefix sums of (d_t / P_t)
    # because:
    # x_t = P_t * sum_{k=1..t} (d_k / P_k)
    d_div_P = d / (P + 1e-8)
    S = torch.cumsum(d_div_P, dim=0)

    x = P * S
    return x
#
# # ===== 实验数据生成 =====
# torch.manual_seed(42)
#
# T = 64
# D = 16
#
# # a 要在 (0, 1) 内，否则递推可能爆
# a = torch.rand(T, D) * 0.9 + 0.05   # (0.05, 0.95)
# d = torch.randn(T, D)
#
# a = a.double()
# d = d.double()
#
# # ===== 计算 =====
# x_loop = for_loop(a, d)
# x_scan = selective_scan(a, d)
#
# # ===== 验证 =====
# print("max abs diff:", (x_loop - x_scan).abs().max().item())
# print("allclose:", torch.allclose(x_loop, x_scan, atol=1e-5))

