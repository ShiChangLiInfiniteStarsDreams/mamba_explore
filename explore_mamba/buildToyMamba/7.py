import torch
from torch import nn
import torch.nn.functional as F

# --------------------------------------------------
# Mamba SSM Core
# --------------------------------------------------
class MambaCore(nn.Module):
    def __init__(self, d):
        super().__init__()
        # 1. 高效参数投影：一个线性层同时产生∆, B, C的“原始值”
        self.x_proj = nn.Linear(d, 3 * d, bias=False)
        # 2. 状态衰减速率参数（保持对角A矩阵的简化假设）
        self.log_lambda = nn.Parameter(torch.zeros(d))

        # 3. 跳跃连接参数：允许输入信号绕过SSM直接到达输出
        self.D = nn.Parameter(torch.ones(d))

    # ---------- 训练用 ----------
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

    # ---------- 推理用 ----------
    def init_state(self, batch_size, device):
        return torch.zeros(batch_size, self.log_lambda.numel(), device=device)

    def forward_step(self, u_t, x_prev):
        """
        u_t: [B, D]
        x_prev: [B, D]
        """
        dt_raw, B_raw, C_raw = self.x_proj(u_t).chunk(3, dim=-1)

        dt = F.softplus(dt_raw)
        lambda_ = torch.exp(self.log_lambda)

        a = torch.exp(-dt * lambda_)
        b = 1.0 - a

        x_t = a * x_prev + b * (B_raw * u_t)
        y_t = C_raw * x_t + self.D * u_t
        return y_t, x_t

# --------------------------------------------------
# Mamba Block (Conv + SiLU + SSM + Gate)
# --------------------------------------------------
class MambaBlock(nn.Module):
    def __init__(self, d, kernel_size=4):
        super().__init__()

        # ⭐ 新增：Norm（论文是 RMSNorm，这里用 LayerNorm）
        self.norm = nn.LayerNorm(d)

        # 1. 输入投影（特征混合）
        # 用于后续的x输入和z门控，所以2*d
        self.in_proj = nn.Linear(d, d * 2)
        # 一维因果时间方向卷积
        self.conv = nn.Conv1d(
            d, d,
            kernel_size=kernel_size,
            groups=d,
            padding=kernel_size - 1
        )
        # 2. gate 分支（z）
        # self.gate_proj = nn.Linear(d, d)

        # 3. SSM Core（Stage 2）
        self.ssm = MambaCore(d)

        # 4. 输出投影
        self.out_proj = nn.Linear(d, d)
        # 推理时的卷积
        self.conv_stream = StreamingDepthwiseConv1D(self.conv)
        # self.conv_stream.weight = self.conv.weight.squeeze(1)
        # self.conv_stream.bias = self.conv.bias
    # ---------- 训练用 ----------

    def forward(self, x):  # x: [T, D]
        # 1. Norm（非常关键）
        x_norm = self.norm(x)
        # u = self.in_proj(x_norm)          # [B，T, D]
        # # 作为gate后面与y相乘
        # z = torch.sigmoid(self.gate_proj(x))  # [B，T, D]

        # ✅ 修改2：一次投影，分割得到 u 和 z
        combined = self.in_proj(x_norm)  # [B, T, 2*D]
        u, z = combined.chunk(2, dim=-1)  # 各为 [B, T, D]
        z = F.silu(z)  # 对 z 应用 sigmoid

        # u, z = self.in_proj(x_norm).chunk(2, dim=-1)
        # z是门控
        # z = F.silu(z)

        # 3. Conv1D（注意维度）
        u = u.transpose(1, 2)  # [B, D, T]
        u = self.conv(u)
        u = u[..., :x.shape[1]]  # ⭐ 裁掉多出来的 padding（causal）
        u = u.transpose(1, 2)  # [B, T, D]
        # ✅ 原文：Conv 后 SiLU
        u = F.silu(u)

        # Gate + 输出投影 + 残差
        y = self.ssm(u)              # [B，T, D]
        y = y * z                    # gate

        return x + self.out_proj(y)  # residual

    # ---------- 推理用 ----------

    def init_state(self, batch_size, device):
        self.conv_stream.reset(batch_size, device)
        return self.ssm.init_state(batch_size, device)

    def forward_step(self, x_t, state):
        x_norm = self.norm(x_t)

        # ✅ 修改3：推理时也使用相同的分割逻辑
        combined = self.in_proj(x_norm)  # [B, 2*D]
        u, z = combined.chunk(2, dim=-1)  # 各为 [B, D]
        z = F.silu(z)

        # 加入卷积
        u = self.conv_stream.forward_step(u)
        u = F.silu(u)

        y, new_state = self.ssm.forward_step(u, state)

        out = x_t + self.out_proj(y * z)
        return out, new_state


# 设定一个cache空间，维度为Batch_size d_model K
# 在所有d维度上对时间维度K进行卷积
# 现在修改，让其维度参数继承自训练时的Conv1D网络的参数
# 推理时卷积处理
class StreamingDepthwiseConv1D(nn.Module):
    def __init__(self, conv: nn.Conv1d):
        # 验证卷积配置
        assert conv.groups == conv.in_channels, "必须是深度可分离卷积"
        assert conv.in_channels == conv.out_channels, "输入输出通道必须相同"
        super().__init__()
        self.conv = conv
        self.k = conv.kernel_size[0]
        self.register_buffer('cache', None)


    def reset(self, batch_size, device):
        self.cache = torch.zeros(
                        batch_size,
                        self.conv.weight.size(0),
                        self.k - 1,
                        device=device)

    def forward_step(self, x_t):  # [B, D]
        if self.cache is None:
            self.reset(x_t.size(0), x_t.device)
        w = self.conv.weight.squeeze(1)
        b = self.conv.bias
        # 拼接历史 + 当前
        # 数据形状变化：cache B D K-1； x_t为1，D，
        # 通过x_t.unsqueeze(-1)变为1 D 1，做拼接后x_cat为 B D K
        x_cat = torch.cat([self.cache, x_t.unsqueeze(-1)], dim=-1)  # [B, D, k]

        # depthwise conv
        # weight为 D K，unsqueeze(0)后变为 1 D K
        # 通过广播机制与x_cat(B D K)相乘，在K时间维度上相加，再加上偏置
        y = (x_cat * w.unsqueeze(0)).sum(dim=-1) + b

        # 更新 cache，只要x_cat 1:K的K-个数据，丢弃最老的，相当于滑动窗口右移
        self.cache = x_cat[:, :, 1:].detach()
        return y


# --------------------------------------------------
# Selective Scan (Batch, Time)
# --------------------------------------------------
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

# --------------------------------------------------
# Mamba Language Model
# --------------------------------------------------
class MambaLM(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers):
        super().__init__()

        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [MambaBlock(d_model) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, tokens):  # [B, T]
        x = self.embed(tokens)  # [B, T, D]

        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)
        logits = self.lm_head(x)  # [B, T, V]
        return logits

# --------------------------------------------------
# Toy Character Dataset
# --------------------------------------------------
#     构造toy dataset
text = "hello mamba " * 1000
chars = sorted(list(set(text)))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}

def encode(s):
    return torch.tensor([stoi[c] for c in s], dtype=torch.long)

def get_batch(batch_size, seq_len, device):
    ix = torch.randint(0, len(text) - seq_len - 1, (batch_size,))
    x = torch.stack([encode(text[i:i+seq_len]) for i in ix]).to(device)
    y = torch.stack([encode(text[i+1:i+seq_len+1]) for i in ix]).to(device)
    return x, y

# --------------------------------------------------
# Training Loop (Mac-friendly)
# --------------------------------------------------
def train():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("Using device:", device)

    model = MambaLM(
        vocab_size=len(chars),
        d_model=64,
        n_layers=2
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    loss_fn = nn.CrossEntropyLoss()

    batch_size = 16
    seq_len = 64

    for step in range(1000):
        x, y = get_batch(batch_size, seq_len, device)
        logits = model(x)
        loss = loss_fn(
            logits.view(-1, logits.size(-1)),
            y.view(-1)
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 100 == 0:
            print(f"step {step:04d} | loss {loss.item():.4f}")

    return model

@torch.no_grad()
def generate_sample(model, prompt, max_new_tokens,  temperature, device):
    model.eval()
    # 把提示词转为tokens，放到device上
    tokens = torch.tensor(
        [[stoi[c] for c in prompt]],
        device=device
    )
    states = [
        blk.init_state(1, device)
        for blk in model.blocks
    ]
    # warm-up
    # 读取已有的tokens，对每一个block都进行顺序的推理
    # 其中，states是为每一个block都生成一个维度为 [Batch_size,d_model]的张量，使用
    # batch_size的原因是为了灵活处理，当有多个batch同时推理时也可以处理。之前的疑问是
    # 为什么用的batch，一个batch中有很多数据，现在反应过来了，一个batch在mamba中就是一串相关的序列，因此要这么做。
    # 生成state后，每个block的ssm模块的x_{t-1}隐藏状态都可以保存了。
    for t in range(tokens.size(1) - 1):
        x = model.embed(tokens[:, t])
        for i, blk in enumerate(model.blocks):
            x, states[i] = blk.forward_step(x, states[i])

    # 为什么用 - 1: 而不是 - 1？
    # 能保证cur是[[]]形状的二维张量
    cur = tokens[:, -1:]

    # 开始生成新的tokens，借助的是之前预热好的隐藏状态
    # 对每一个block遍历后将生成的打分logits转换为概率分布，连接到已有的tokens中
    for _ in range(max_new_tokens):
        x = model.embed(cur.squeeze(1))
        for i, blk in enumerate(model.blocks):
            x, states[i] = blk.forward_step(x, states[i])
        logits = model.lm_head(model.norm(x))
        # 加温度 T<1 更确定 T>1更有创造力
        logits = logits / temperature
        probs = torch.softmax(logits, dim=-1)
        # 生成当前token
        cur = torch.multinomial(probs, num_samples=1)
        tokens = torch.cat([tokens, cur], dim=1)

    # 转换为结果输出
    return "".join(itos[i.item()] for i in tokens[0])


if __name__ == "__main__":
    model = train()  # 或 load
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    print(generate_sample(model, "bmol", 50, 1 ,device))


