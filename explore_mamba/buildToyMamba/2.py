# 典型初始化方式
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class MambaCoreStage1(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.log_lambda = nn.Parameter(torch.zeros(d))
        # λ的对数参数（对数域参数化保证正性）
        # λ控制状态衰减的时间常数，初始为1（因为exp(0)=1）
        # 形状：[D]
        self.dt_proj = nn.Linear(d, d)
        # 时间步长∆的投影层
        # 将输入u[t]映射为时间步长dt
        # 形状：[D] → [D]
        self.B = nn.Linear(d, d, bias=False)
        # B矩阵的投影层（无偏置）
        # 将输入u[t]映射为输入权重B
        # 形状：[D] → [D]

    def forward(self, u):  # u: [T, D]
        T, D = u.shape
        # 获取序列长度T和特征维度D

        x = torch.zeros(D, device=u.device)
        # 初始化状态x为全零向量
        # 形状：[D]，与输入u在同一设备上
        xs = []
        # 创建空列表，用于存储每个时间步的状态

        lambda_ = torch.exp(self.log_lambda)
        # 将log_lambda转换回λ：λ = exp(log_lambda)
        # 保证λ始终为正数（稳定性要求）
        # 形状：[D]

        for t in range(T):
            dt = F.softplus(self.dt_proj(u[t]))
            # 1. 计算当前时间步的离散化步长dt
            #    - self.dt_proj(u[t]): 线性投影，形状[D]
            #    - F.softplus(): 激活函数，保证dt > 0
            #    dt形状：[D]
            a = torch.exp(-dt * lambda_)
            # 2. 计算状态衰减系数a
            #    - dt * lambda_: 离散化因子，形状[D]
            #    - exp(-dt * lambda_): 状态保留比例
            #    a ∈ (0, 1]，表示状态保留的比例
            #    形状：[D]
            b = 1.0 - a
            # 3. 计算输入混合系数b
            #    b = 1 - a，保证a + b = 1的简化设计
            #    表示新输入的比例
            #    形状：[D]
            x = a * x + b * self.B(u[t])
            # 4. 更新状态方程
            #    x_new = a * x_old + b * B(u_t)
            #    维度：[D] = [D]*[D] + [D]*[D]
            #    物理意义：
            #    - a * x: 保留部分旧状态（衰减）
            #    - b * B(u[t]): 加入新输入信息
            xs.append(x)

        return torch.stack(xs)