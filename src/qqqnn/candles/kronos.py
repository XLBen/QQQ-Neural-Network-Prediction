"""Kronos 的精简实现，供微调与逐根生成使用。

网络结构与权重名称取自 https://github.com/shiyu-coder/Kronos （MIT License, Copyright (c) 2025 ShiYu），
固定版本见 configs/candles.yaml。与原版的差别：
- 生成时缓存已算过的注意力，不再每根重算整段历史，结果与原版一致；
- aligned=True 时，第二级编码的交叉注意力在生成阶段也带位置，与训练阶段一致（原版生成时丢掉了位置）。

本文件会原样打包进 Kaggle Notebook，只能依赖 numpy 和 torch。
"""

from __future__ import annotations

import functools
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

FIELDS = 6  # 开、高、低、收、成交量、成交额
IGNORED = ("rotary.inv_freq", "bsq.basis", "bsq.group_basis")  # 可由结构重新算出的常量


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-5)).type_as(x) * self.weight


class FeedForward(nn.Module):
    def __init__(self, dim: int, inner: int, dropout: float):
        super().__init__()
        self.w1, self.w3 = nn.Linear(dim, inner, bias=False), nn.Linear(dim, inner, bias=False)
        self.w2, self.dropout = nn.Linear(inner, dim, bias=False), nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


def rotate(x, start: int):
    """从第 start 个位置起的旋转位置编码。"""
    half = x.shape[-1] // 2
    freq = 1.0 / (10000 ** (torch.arange(0, 2 * half, 2, device=x.device).float() / (2 * half)))
    angle = torch.arange(start, start + x.shape[-2], device=x.device).float()[:, None] * freq
    cos, sin = (torch.cat([f(angle)] * 2, -1) for f in (torch.cos, torch.sin))
    a, b = x.chunk(2, -1)
    return (x * cos + torch.cat([-b, a], -1) * sin).type_as(x)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, attention: float, residual: float):
        super().__init__()
        self.heads, self.attention = heads, attention
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (nn.Linear(dim, dim) for _ in range(4))
        self.dropout = nn.Dropout(residual)

    def split(self, x):
        return x.view(*x.shape[:2], self.heads, -1).transpose(1, 2)

    def forward(self, query, source, cache=None, at=0, aligned=True):
        """cache 为 (k, v) 缓冲区，at 为本次输入的起始位置。aligned=False 复现原版生成时的无位置写法。"""
        q, k, v = self.split(self.q_proj(query)), self.split(self.k_proj(source)), self.split(self.v_proj(source))
        if aligned:
            q, k = rotate(q, at), rotate(k, at)
        n = q.shape[2]
        if cache is not None:
            cache[0][:, :, at : at + n], cache[1][:, :, at : at + n] = k, v
            k, v = cache[0][:, :, : at + n], cache[1][:, :, : at + n]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=n > 1, dropout_p=self.attention if self.training else 0.0)
        return self.dropout(self.out_proj(y.transpose(1, 2).reshape(query.shape)))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, inner: int, ffn: float, attention: float, residual: float):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.self_attn = Attention(dim, heads, attention, residual)
        self.ffn = FeedForward(dim, inner, ffn)

    def forward(self, x, cache=None, at=0):
        y = self.norm1(x)
        x = x + self.self_attn(y, y, cache, at)
        return x + self.ffn(self.norm2(x))


def full_precision(method):
    """编码器内部有 20 多万的中间值，半精度会溢出，所以一律关掉自动半精度。"""

    @functools.wraps(method)
    def run(self, *args):
        with torch.autocast(self.embed.weight.device.type, enabled=False):
            return method(self, *args)

    return run


class Tokenizer(nn.Module):
    """把一根 K 线压成 s1、s2 两级编码，再还原。"""

    def __init__(self, c: dict):
        super().__init__()
        self.c, dim = c, c["d_model"]
        self.bits = c["s1_bits"] + c["s2_bits"]

        def stack(n):
            block = (dim, c["n_heads"], c["ff_dim"], c["ffn_dropout_p"], c["attn_dropout_p"], c["resid_dropout_p"])
            return nn.ModuleList(Block(*block) for _ in range(n - 1))

        self.embed, self.head = nn.Linear(c["d_in"], dim), nn.Linear(dim, c["d_in"])
        self.encoder, self.decoder = stack(c["n_enc_layers"]), stack(c["n_dec_layers"])
        self.quant_embed = nn.Linear(dim, self.bits)
        self.post_quant_embed_pre = nn.Linear(c["s1_bits"], dim)
        self.post_quant_embed = nn.Linear(self.bits, dim)

    def latent(self, x):
        x = self.embed(x)
        for layer in self.encoder:
            x = layer(x)
        return F.normalize(self.quant_embed(x), dim=-1)

    def expand(self, x, project):
        x = project(x)
        for layer in self.decoder:
            x = layer(x)
        return self.head(x)

    @torch.no_grad()
    @full_precision
    def encode(self, x):
        bits, weight = (self.latent(x) > 0).long(), 2 ** torch.arange(self.bits, device=x.device)
        s1 = self.c["s1_bits"]
        return (bits[..., :s1] * weight[:s1]).sum(-1), (bits[..., s1:] * weight[: self.bits - s1]).sum(-1)

    @torch.no_grad()
    @full_precision
    def decode(self, s1, s2):
        bits = [
            (ids[..., None] & 2 ** torch.arange(n, device=ids.device)) != 0
            for ids, n in ((s1, self.c["s1_bits"]), (s2, self.c["s2_bits"]))
        ]
        return self.expand((torch.cat(bits, -1).float() * 2 - 1) / math.sqrt(self.bits), self.post_quant_embed)

    @full_precision
    def loss(self, x):
        """官方训练目标：两级还原误差 + 二值量化的承诺项与熵项。返回 (训练损失, 完整编码的还原误差)。"""
        c, z = self.c, self.latent(x).float()
        scale = 1 / math.sqrt(self.bits)
        hard = torch.where(z > 0, 1.0, -1.0)
        code = (z + (hard - z).detach()) * scale
        p = torch.sigmoid(-4 * z * scale)

        def entropy(q):
            return -(q * torch.log(q + 1e-8) + (1 - q) * torch.log(1 - q + 1e-8))

        each, overall = entropy(p).sum(-1).mean(), entropy(p.mean((0, 1))).sum()
        commit = c["beta"] * (code.detach() - z).pow(2).sum(-1).mean()
        extra = commit + c["zeta"] * (c["gamma0"] * each - c["gamma"] * overall)
        coarse = F.mse_loss(self.expand(code[..., : c["s1_bits"]], self.post_quant_embed_pre).float(), x)
        full = F.mse_loss(self.expand(code, self.post_quant_embed).float(), x)
        return (coarse + full + extra) / 2, full


class Embedding(nn.Module):
    def __init__(self, s1: int, s2: int, dim: int):
        super().__init__()
        self.emb_s1, self.emb_s2 = nn.Embedding(2**s1, dim), nn.Embedding(2**s2, dim)
        self.fusion_proj = nn.Linear(2 * dim, dim)

    def forward(self, s1, s2):
        scale = math.sqrt(self.emb_s1.embedding_dim)
        return self.fusion_proj(torch.cat([self.emb_s1(s1) * scale, self.emb_s2(s2) * scale], -1))


class Clock(nn.Module):
    SIZES = dict(minute=60, hour=24, weekday=7, day=32, month=13)

    def __init__(self, dim: int):
        super().__init__()
        for name, size in self.SIZES.items():
            setattr(self, f"{name}_embed", nn.Embedding(size, dim))

    def forward(self, stamp):
        return sum(getattr(self, f"{n}_embed")(stamp[..., i]) for i, n in enumerate(self.SIZES))


class Dependency(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.cross_attn, self.norm = Attention(dim, 4, 0.0, 0.0), RMSNorm(dim)

    def forward(self, x, sibling, **options):
        return self.norm(x + self.cross_attn(sibling, x, **options))


class Kronos(nn.Module):
    def __init__(self, c: dict):
        super().__init__()
        dim = c["d_model"]
        if not c["learn_te"]:
            raise ValueError("只支持可学习的时间编码")
        self.c, self.heads = c, c["n_heads"]
        self.embedding, self.time_emb = Embedding(c["s1_bits"], c["s2_bits"], dim), Clock(dim)
        self.token_drop = nn.Dropout(c["token_dropout_p"])
        block = (dim, c["n_heads"], c["ff_dim"], c["ffn_dropout_p"], c["attn_dropout_p"], c["resid_dropout_p"])
        self.transformer = nn.ModuleList(Block(*block) for _ in range(c["n_layers"]))
        self.norm, self.dep_layer = RMSNorm(dim), Dependency(dim)
        self.head = nn.ModuleDict(
            dict(proj_s1=nn.Linear(dim, 2 ** c["s1_bits"]), proj_s2=nn.Linear(dim, 2 ** c["s2_bits"]))
        )

    def hidden(self, s1, s2, stamp, cache=None, at=0):
        x = self.token_drop(self.embedding(s1, s2) + self.time_emb(stamp))
        for i, layer in enumerate(self.transformer):
            x = layer(x, None if cache is None else cache[i], at)
        return self.norm(x)

    def loss(self, s1, s2, stamp):
        """逐根预测下一根的两级编码。第二级以真实的第一级为条件。返回 (平均, 第一级, 第二级)。"""
        x = self.hidden(s1[:, :-1], s2[:, :-1], stamp[:, :-1])
        y = self.dep_layer(x, self.embedding.emb_s1(s1[:, 1:]))
        a = F.cross_entropy(self.head["proj_s1"](x).float().flatten(0, 1), s1[:, 1:].flatten())
        b = F.cross_entropy(self.head["proj_s2"](y).float().flatten(0, 1), s2[:, 1:].flatten())
        return (a + b) / 2, a, b


def draw(logits, temperature: float, top_p: float):
    """核采样：只在累计概率达到 top_p 的最可能编码里抽。"""
    p = F.softmax(logits.float() / temperature, -1)
    value, index = p.sort(-1, descending=True)
    value = value.masked_fill(value.cumsum(-1) - value > top_p, 0.0)
    return index.gather(-1, torch.multinomial(value, 1))


def normalize(bars, past: int, clip: float):
    """按输入段（前 past 根）的均值和标准差缩放。未来段不参与统计量。"""
    mean = bars[..., :past, :].mean(-2, keepdim=True)
    std = bars[..., :past, :].std(-2, keepdim=True, correction=0) + 1e-5
    return ((bars - mean) / std).clamp(-clip, clip).float(), mean, std


@torch.no_grad()
def rollout(tokenizer: Tokenizer, net: Kronos, bars, stamp, samples: int, seed: int, options: dict, aligned: bool):
    """bars 为 [输入根数, 6]，stamp 为 [输入 + 预测根数, 5]。返回 [samples, 5, 预测根数] 的开高低收量。"""
    tokenizer.eval()
    net.eval()
    device, past = bars.device, len(bars)
    steps = len(stamp) - past
    if len(stamp) > options["max_context"]:
        raise ValueError("输入加预测超出模型上下文")
    x, mean, std = normalize(bars, past, options["clip"])
    a, b = tokenizer.encode(x[None])

    def buffers(heads):
        shape = (samples, heads, len(stamp), net.c["d_model"] // heads)
        return torch.zeros(shape, device=device), torch.zeros(shape, device=device)

    layers, cross = [buffers(net.heads) for _ in net.transformer], buffers(net.dep_layer.cross_attn.heads)

    def second(h, s1, at):
        y = net.dep_layer.cross_attn
        # 交叉注意力的键值来自主干输出，查询来自刚抽到的第一级编码。
        k, v = y.split(y.k_proj(h)), y.split(y.v_proj(h))
        n = h.shape[1]
        cross[0][:, :, at : at + n] = rotate(k, at) if aligned else k
        cross[1][:, :, at : at + n] = v
        q = y.split(y.q_proj(net.embedding.emb_s1(s1)))
        q = rotate(q, at + n - 1) if aligned else q
        z = F.scaled_dot_product_attention(q, cross[0][:, :, : at + n], cross[1][:, :, : at + n])
        z = y.out_proj(z.transpose(1, 2).reshape(len(s1), 1, -1))
        return net.head["proj_s2"](net.dep_layer.norm(h[:, -1:] + z))[:, -1]

    made = []
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        seeded = [(k[:1], v[:1]) for k, v in layers]
        h = net.hidden(a, b, stamp[None, :past], seeded, 0)
        for k, v in layers:
            k[:, :, :past], v[:, :, :past] = k[:1, :, :past].clone(), v[:1, :, :past].clone()
        h, at = h.expand(samples, -1, -1), 0
        for i in range(steps):
            s1 = draw(net.head["proj_s1"](h[:, -1]), options["temperature"], options["top_p"])
            s2 = draw(second(h, s1, at), options["temperature"], options["top_p"])
            made.append((s1, s2))
            at = past + i
            if i + 1 < steps:
                h = net.hidden(s1, s2, stamp[None, at : at + 1].expand(samples, -1, -1), layers, at)
    s1, s2 = (torch.cat([old.expand(samples, -1), *(m[j] for m in made)], 1) for j, old in enumerate((a, b)))
    out = torch.cat([tokenizer.decode(s1[i : i + 64], s2[i : i + 64])[:, past:] for i in range(0, samples, 64)])
    out = (out.to(mean.dtype) * std + mean)[..., :5].transpose(1, 2).cpu().numpy().astype(float)
    out[:, 1], out[:, 2] = out[:, :4].max(1), out[:, :4].min(1)
    out[:, 4] = out[:, 4].clip(1)
    return out


class Windows:
    """固定长度的训练窗口：输入段 + 预测段连续取，全部落在训练截止日及以前。"""

    def __init__(self, raw: dict, past: int, steps: int, clip: float, device: str = "cpu"):
        values = np.asarray(raw["values"], float)
        close = values[:, 3]
        seen = np.where(np.isfinite(close), np.arange(close.shape[1]), 0)
        close = np.take_along_axis(close, np.maximum.accumulate(seen, 1), 1)
        # 没有成交的 K 线用最近收盘画成横线，成交量记 0。
        prices = [np.where(np.isfinite(values[:, i]), values[:, i], close) for i in range(4)]
        volume = np.nan_to_num(values[:, 4])
        bars = np.stack([*prices, volume, volume * np.mean(prices, 0)], -1)
        time = np.asarray(raw["time"]).astype("datetime64[s]")
        day = time.astype("datetime64[D]")
        minute = (time - day).astype(int) // 60
        month = day.astype("datetime64[M]")
        stamp = [
            minute % 60,
            minute // 60,
            (day.astype(int) + 3) % 7,
            (day - month).astype(int) + 1,
            month.astype(int) % 12 + 1,
        ]
        self.end = np.searchsorted(np.asarray(raw["day"]), np.arange(len(raw["date"])), side="right")
        self.date = np.asarray(raw["date"])
        self.known = np.isfinite(bars).all(-1)
        self.bars = torch.as_tensor(np.nan_to_num(bars), device=device)
        self.stamp = torch.as_tensor(np.stack(stamp, -1), dtype=torch.long, device=device)
        self.past, self.steps, self.clip, self.device = past, steps, clip, device

    def pairs(self, train_end: int, first: int | None = None) -> np.ndarray:
        """[资产, 截止位置]。最后一根不晚于 train_end 当日；first 限定截止日的最早日期。"""
        ends = self.end[(self.end >= self.past)]
        days = np.flatnonzero(self.end >= self.past)
        limit = self.end[np.searchsorted(self.date, train_end, side="right") - 1]
        keep = ends + self.steps <= limit
        if first is not None:
            keep &= self.date[days] >= first
        out = [(a, e) for a in range(len(self.bars)) for e in ends[keep] if self.known[a, e - self.past : e + self.steps].all()]
        return np.array(out, dtype=np.int64).reshape(-1, 2)

    def batch(self, pairs):
        pairs = torch.as_tensor(pairs, device=self.device)
        at = pairs[:, 1:] + torch.arange(-self.past, self.steps, device=self.device)
        x, _, _ = normalize(self.bars[pairs[:, :1], at], self.past, self.clip)
        return x, self.stamp[at]

    def anchor(self, position: int, steps: int):
        """预测用输入：截止位置以前的 K 线，以及覆盖目标周的时间标记。"""
        return self.bars[0, position - self.past : position], self.stamp[position - self.past : position + steps]


def train(net: nn.Module, objective, pairs: np.ndarray, valid, c: dict, epochs: int, seed: int, log=print) -> list[dict]:
    """单阶段训练。学习率按 max_epochs 的 OneCycle 走，重训时只是提前停下。objective 返回 (训练损失, 验证指标)。"""
    device = next(net.parameters()).device.type
    amp = dict(device_type=device, dtype=torch.float16, enabled=device == "cuda")
    torch.manual_seed(seed)
    order = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=c["learning_rate"], betas=tuple(c["betas"]), weight_decay=c["weight_decay"])
    per = len(pairs) // c["batch"]
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, c["learning_rate"], total_steps=per * c["max_epochs"], pct_start=c["warmup"], div_factor=10
    )
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        running, shuffled = 0.0, pairs[order.permutation(len(pairs))]
        for i in range(per):
            with torch.autocast(**amp):
                loss = objective(shuffled[i * c["batch"] : (i + 1) * c["batch"]])[0]
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), c["clip_norm"])
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= before:  # 半精度溢出时这一步被跳过，学习率也不前进
                schedule.step()
            running += loss.item() / per
        if not math.isfinite(running):
            raise ValueError("训练损失无效")
        row = dict(epoch=epoch, train=running)
        if valid is not None:
            net.eval()
            with torch.no_grad(), torch.autocast(**amp):
                row["valid"] = float(np.mean([objective(valid[i : i + 64])[1].item() for i in range(0, len(valid), 64)]))
        history.append(row)
        log(row)
    return history


def stages(load, windows: Windows, pairs, valid, c: dict, epochs: tuple[int, int], log=print):
    """先微调编码器，再冻结它微调主模型。load 每次给出一份全新的公开权重。"""
    tokenizer, net = load()
    first = train(tokenizer, lambda p: tokenizer.loss(windows.batch(p)[0]), pairs, valid, c["tokenizer"], epochs[0], c["seed"], log)
    if valid is not None:  # 选轮数时，主模型要接在选中的那一轮编码器之后
        best = min(first, key=lambda r: r["valid"])["epoch"]
        if best != epochs[0]:
            tokenizer, _ = load()
            train(tokenizer, lambda p: tokenizer.loss(windows.batch(p)[0]), pairs, None, c["tokenizer"], best, c["seed"], lambda row: None)
    tokenizer.eval().requires_grad_(False)

    def objective(p):
        x, stamp = windows.batch(p)
        loss = net.loss(*tokenizer.encode(x), stamp)[0]
        return loss, loss

    second = train(net, objective, pairs, valid, c["predictor"], epochs[1], c["seed"], log)
    return tokenizer, net, first, second


def fit(load, windows: Windows, train_end: int, c: dict, log=print):
    """末尾 52 周选两个阶段各训练几轮，再用全部训练段从公开权重重新微调。"""
    border = train_end - 7 * c["validation_weeks"]
    inner, valid, full = windows.pairs(border), windows.pairs(train_end, first=border), windows.pairs(train_end)
    if not len(inner) or not len(valid):
        raise ValueError("训练历史不足")
    limits = c["tokenizer"]["max_epochs"], c["predictor"]["max_epochs"]
    log(f"选轮数：训练 {len(inner)} 窗口，验证 {len(valid)} 窗口")
    *_, first, second = stages(load, windows, inner, valid, c, limits, log)
    epochs = tuple(min(h, key=lambda r: r["valid"])["epoch"] for h in (first, second))
    log(f"选定编码器 {epochs[0]} 轮、主模型 {epochs[1]} 轮，用 {len(full)} 窗口重训")
    tokenizer, net, again, final = stages(load, windows, full, None, c, epochs, log)
    info = dict(epochs=list(epochs), windows=len(full), select=dict(tokenizer=first, predictor=second), refit=dict(tokenizer=again, predictor=final))
    return tokenizer, net, info


def load_state(net: nn.Module, arrays: dict) -> nn.Module:
    """按名称和形状严格加载。只忽略可重新算出的常量。"""
    expected = net.state_dict()
    arrays = {k: v for k, v in arrays.items() if not k.endswith(IGNORED)}
    if set(arrays) != set(expected):
        raise ValueError(f"权重名称与网络结构不符：{sorted(set(arrays) ^ set(expected))[:5]}")
    state = {}
    for k, v in expected.items():
        x = torch.as_tensor(np.asarray(arrays[k])).float()
        if x.shape != v.shape or not torch.isfinite(x).all():
            raise ValueError(f"权重 {k} 的形状或数值无效")
        state[k] = x
    net.load_state_dict(state)
    return net.eval()


def export(tokenizer: Tokenizer, net: Kronos) -> dict[str, np.ndarray]:
    """主模型用半精度保存，文件减半；编码器小而敏感，保留单精度。"""
    out = {}
    for name, part, kind in (("tokenizer", tokenizer, np.float32), ("predictor", net, np.float16)):
        out |= {f"{name}/{k}": v.detach().cpu().numpy().astype(kind) for k, v in part.state_dict().items()}
    return out


def restore(arrays: dict, shapes: dict) -> tuple[Tokenizer, Kronos]:
    """shapes 为两个网络的结构参数。"""
    groups = {n: {k[len(n) + 1 :]: v for k, v in arrays.items() if k.startswith(n + "/")} for n in ("tokenizer", "predictor")}
    return load_state(Tokenizer(shapes["tokenizer"]), groups["tokenizer"]), load_state(Kronos(shapes["predictor"]), groups["predictor"])
