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

# --------------------------------------------------
# Mamba Block (Conv + SiLU + SSM + Gate)
# --------------------------------------------------
class MambaBlock(nn.Module):
    def __init__(self, d, kernel_size=4):
        super().__init__()

        # ⭐ 新增：Norm（论文是 RMSNorm，这里用 LayerNorm）
        self.norm = nn.LayerNorm(d)

        # 1. 输入投影（特征混合）
        self.in_proj = nn.Linear(d, d)
        # 一维因果时间方向卷积
        self.conv = nn.Conv1d(
            d, d,
            kernel_size=kernel_size,
            groups=d,
            padding=kernel_size - 1
        )
        # 2. gate 分支（z）
        self.gate_proj = nn.Linear(d, d)

        # 3. SSM Core（Stage 2）
        self.ssm = MambaCore(d)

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
        # ✅ 原文：Conv 后 SiLU
        u = F.silu(u)

        # Gate + 输出投影 + 残差
        y = self.ssm(u)              # [B，T, D]
        y = y * z                    # gate

        return x + self.out_proj(y)  # residual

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
def generate_sample(
    model,
    prompt,
    max_new_tokens=100,
    temperature=1.0,
    device="mps" if torch.backends.mps.is_available() else "cpu",
):
    # 评估模式
    model.eval()
    # 把文字的提示词转换为tokens
    tokens = torch.tensor(
        [[stoi[c] for c in prompt]],
        dtype=torch.long,
        device=device
    )
    # 自回归循环生成max_new_tokens个字符
    for _ in range(max_new_tokens):
        # 获取模型的预测结果，模型为tokens序列中的每一个token都预测了一个结果，我们只要最后一个。
        # logits输出的是三维的B T vocab_size vocab_size代表的是词典大小，输出的是每个位置的得分
        logits = model(tokens)
        print(logits.shape)
        logits = logits[:, -1, :] / temperature
        print(logits.shape)
        # F.softmax：将logits转换为概率分布probs，所有词汇的概率之和为1。
        # torch.multinomial：这是随机采样的关键函数。它根据给定的概率分布probs
        # 随机抽取一个样本。概率高的字符被抽中的机会更大，但低概率字符也有机会。这避免了每次都只选最高概率的“贪婪”策略，让生成文本更有趣。
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        # 更新序列，把预测出的结果拼接到末尾
        tokens = torch.cat([tokens, next_token], dim=1)
        if tokens.size(1) > 256:
            tokens = tokens[:, -256:]

    # 转换为字符
    return "".join(itos[i.item()] for i in tokens[0])

if __name__ == "__main__":
    model = train()  # 或 load
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    print(generate_sample(model, "hello ", 50, 1 ,device))
