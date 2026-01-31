# 典型初始化方式
import math
import numpy as np
import torch
from torch import nn


# d_state = 16
# A = -torch.exp(torch.linspace(
#     math.log(0.001),  # 较小值，确保初始稳定性
#     math.log(0.1),    # 不太小的值，允许学习
#     d_state           # 状态维度
# ))
#
# print(A)
#
# # 基于HiPPO理论的初始化
# def make_HiPPO(N):
#     # 构造HiPPO矩阵（近似Legendre多项式投影）
#     A = np.zeros((N, N))
#     for n in range(N):
#         for m in range(N):
#             if n > m:
#                 A[n, m] = (2*n+1)**0.5 * (2*m+1)**0.5
#             elif n == m:
#                 A[n, m] = n + 1
#     return -A  # 取负确保稳定
#
# B = make_HiPPO(d_state)
#
# # 确保对角占优的初始化
# B = -torch.eye(d_state) * 0.1  # 主对角
# B += torch.randn(d_state, d_state) * 0.01  # 小扰动


# x = 0.0
# a = 0.9
# b = 1.0
#
# xs = []
# for t in range(T):
#     x = a * x + b * u[t]
#     xs.append(x)


class SimpleMambaCore(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.Wa = nn.Linear(d, d)
        self.Wb = nn.Linear(d, d)
        self.Wg = nn.Linear(d, d)

    def forward(self, u):  # u: [T, D]
        T, D = u.shape
        x = torch.zeros(D, device=u.device)
        xs = []

        for t in range(T):
            a = torch.sigmoid(self.Wa(u[t]))
            b = self.Wb(u[t])
            x = a * x + b * u[t]
            xs.append(x)
        return torch.stack(xs)

class ToyMambaBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.in_proj = nn.Linear(d, d)
        self.core = SimpleMambaCore(d)
        self.gate = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, d)

    def forward(self, x):  # x: [T, D]
        u = self.in_proj(x)
        h = self.core(u)
        g = torch.sigmoid(self.gate(u))
        y = h * g
        return x + self.out_proj(y)

