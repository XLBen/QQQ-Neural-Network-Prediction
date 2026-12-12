"""CandleNet：因果 Transformer 逐根生成 K 线。

本文件会原样打包进 Kaggle Notebook，只能依赖 numpy 和 torch，不得引用项目内其他模块。
每根 K 线拆成 5 个量，顺序固定：跳空、实体、上影、下影、成交量。前四项除以窗口尺度。
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SLOTS = 26
PARTS = 5
COVARIATES = SLOTS + 13


def day_number(text: str) -> int:
    return int(np.datetime64(text, "D").astype("int64"))


class Panel:
    """把 [资产, K 线] 的行情变成可向量化取窗的张量。每个「日」的统计量只用当日及以前的数据。"""

    def __init__(self, raw: dict, cfg: dict, device: str = "cpu"):
        self.cfg, self.raw, self.device = cfg, raw, device
        values = np.asarray(raw["values"], float)
        self.day, self.slot = np.asarray(raw["day"]), np.asarray(raw["slot"])
        self.date = np.asarray(raw["date"])
        n_assets, _, self.n = values.shape
        days = len(self.date)
        self.end = np.searchsorted(self.day, np.arange(days), side="right")
        o, h, lo, c, v = (values[:, i] for i in range(5))
        ok = np.isfinite(c) & (v > 0)
        # 无成交的 K 线沿用前收盘画成横线，只作占位。
        last = np.where(ok, np.arange(self.n), 0)
        last = np.maximum.accumulate(last, axis=1)
        close = np.take_along_axis(c, last, axis=1)
        before = np.concatenate([o[:, :1], close[:, :-1]], axis=1)
        o, h, lo = (np.where(ok, x, before) for x in (o, h, lo))
        c = np.where(ok, c, before)
        with np.errstate(divide="ignore", invalid="ignore"):
            logs = np.stack(
                [
                    np.log(o / before),
                    np.log(c / o),
                    np.log(h / np.maximum(o, c)),
                    np.log(np.minimum(o, c) / lo),
                    np.where(ok, np.log(np.where(ok, v, 1.0)), np.nan),
                ],
                axis=-1,
            )
        self.close, self.ok, self.logs = close, ok, logs
        ctx, look = cfg["context_bars"], cfg["slot_lookback_days"]
        shape = (n_assets, days)
        self.sigma = np.full(shape, np.nan)
        self.recent = np.zeros(shape)
        self.range_base = np.full((*shape, SLOTS), np.nan)
        self.volume_base = np.full((*shape, SLOTS), np.nan)
        self.valid = np.zeros(days, bool)
        spread = np.where(ok, np.log(h / lo), np.nan)
        tables = np.full((2, n_assets, days, SLOTS), np.nan)
        tables[0][:, self.day, self.slot] = np.where(ok, np.log(np.maximum(spread, 1e-5)), np.nan)
        tables[1][:, self.day, self.slot] = logs[..., 4]
        for d in range(look, days):
            e = self.end[d]
            if e < ctx or not ok[:, self.day == d].any(axis=1).all():
                continue
            body = np.where(ok[:, e - ctx : e], logs[:, e - ctx : e, 1], np.nan)
            self.sigma[:, d] = np.sqrt(np.nanmean(body**2, axis=1))
            near = np.sqrt(np.nanmean(body[:, -5 * SLOTS :] ** 2, axis=1))
            self.recent[:, d] = np.log(near / self.sigma[:, d])
            self.range_base[:, d] = np.nanmean(tables[0][:, d - look + 1 : d + 1], axis=1)
            self.volume_base[:, d] = np.nanmean(tables[1][:, d - look + 1 : d + 1], axis=1)
            self.valid[d] = True
        half, gap = np.asarray(raw["half"]), np.asarray(raw["gap"])
        first = self.slot == 0
        calendar = np.zeros((self.n, COVARIATES), np.float32)
        calendar[np.arange(self.n), self.slot] = 1
        calendar[np.arange(self.n), SLOTS + np.asarray(raw["weekday"])[self.day]] = 1
        calendar[:, SLOTS + 5] = first
        calendar[:, SLOTS + 6] = half[self.day]
        calendar[:, SLOTS + 7] = np.where(first, np.log(gap[self.day]), 0)

        def put(x, kind=torch.float32):
            return torch.as_tensor(np.nan_to_num(x), dtype=kind, device=device)

        self.t = dict(
            logs=put(logs),
            ok=torch.as_tensor(ok, device=device),
            calendar=put(calendar),
            day=put(self.day, torch.long),
            slot=put(self.slot, torch.long),
            sigma=put(self.sigma),
            recent=put(self.recent),
            range_base=put(self.range_base),
            volume_base=put(self.volume_base),
            end=put(self.end, torch.long),
        )

    def windows(self, train_end: int) -> np.ndarray:
        """目标期在 train_end 或之前结束的全部训练窗口，列为 [资产, 截止日序号]。"""
        h = self.cfg["horizon_days"]
        days = np.flatnonzero(self.valid[:-h] & (self.date[h:] <= train_end))
        assets = np.arange(len(self.close))
        return np.stack(np.meshgrid(assets, days, indexing="ij"), -1).reshape(-1, 2)

    def batch(self, pairs, horizon: int | None = None) -> tuple[torch.Tensor, ...]:
        """返回 (上一根的 5 个量 + 日历输入, 本根的 5 个量, 计分掩码)。"""
        cfg, t = self.cfg, self.t
        horizon = horizon or cfg["horizon_days"]
        ctx, steps = cfg["context_bars"], horizon * SLOTS
        pairs = torch.as_tensor(pairs, device=self.device)
        a, d = pairs[:, 0], pairs[:, 1]
        pos = t["end"][d][:, None] + torch.arange(-ctx, steps, device=self.device)
        inside = pos < self.n
        pos = pos.clamp(max=self.n - 1)
        ahead = t["day"][pos] - d[:, None]
        inside &= ahead <= horizon
        logs, ok = t["logs"][a[:, None], pos], t["ok"][a[:, None], pos]
        slot = t["slot"][pos]
        sigma = t["sigma"][a, d][:, None]
        volume = torch.gather(t["volume_base"][a, d], 1, slot)
        eps = cfg["model"]["wick_eps"]
        parts = torch.stack(
            [
                logs[..., 0] / sigma,
                logs[..., 1] / sigma,
                torch.log(logs[..., 2].clamp(min=0) / sigma + eps),
                torch.log(logs[..., 3].clamp(min=0) / sigma + eps),
                torch.where(ok, logs[..., 4] - volume, 0.0),
            ],
            -1,
        )
        x = t["calendar"][pos].clone()
        k = SLOTS + 8
        x[..., k] = ahead.clamp(min=0) / cfg["horizon_days"]
        x[..., k + 1] = torch.gather(t["range_base"][a, d], 1, slot) - torch.log(sigma)
        x[..., k + 2] = volume - t["volume_base"][a, d].mean(1, keepdim=True)
        x[..., k + 3] = torch.log(sigma) + 6.5
        x[..., k + 4] = t["recent"][a, d][:, None]
        return parts, x, ok & inside & (ahead > 0)


def feed(parts: torch.Tensor) -> torch.Tensor:
    """肥尾量先压缩再喂给网络。"""
    return torch.cat([torch.asinh(parts[..., :2]), parts[..., 2:]], -1)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim), nn.Dropout(dropout)
        )

    def forward(self, x, cache=None, at=0):
        b, n, dim = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        if cache is not None:
            cache[0][:, :, at : at + n], cache[1][:, :, at : at + n] = k, v
            k, v = cache[0][:, :, : at + n], cache[1][:, :, : at + n]
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=n > 1, dropout_p=self.dropout if self.training else 0.0
        )
        x = x + self.out(y.transpose(1, 2).reshape(b, n, dim))
        return x + self.mlp(self.norm2(x))


class CandleNet(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        m = cfg["model"]
        self.length = cfg["context_bars"] + cfg["horizon_days"] * SLOTS
        self.dim, self.heads, self.clip, self.eps = m["dim"], m["heads"], m["clip"], m["wick_eps"]
        self.inputs = nn.Linear(PARTS + COVARIATES, self.dim)
        self.position = nn.Parameter(torch.zeros(self.length, self.dim))
        self.blocks = nn.ModuleList(Block(self.dim, m["heads"], m["dropout"]) for _ in range(m["layers"]))
        self.norm = nn.LayerNorm(self.dim)
        # 第 i 个头看得到同一根 K 线里排在前面的 i 个量。
        self.heads_out = nn.ModuleList(
            nn.Sequential(nn.Linear(self.dim + i, 64), nn.GELU(), nn.Linear(64, 3)) for i in range(PARTS)
        )

    def hidden(self, x, cache=None, at=0):
        x = self.inputs(x) + self.position[at : at + x.shape[1]]
        for i, block in enumerate(self.blocks):
            x = block(x, None if cache is None else cache[i], at)
        return self.norm(x)

    def law(self, i, h, earlier):
        loc, log_scale, tail = self.heads_out[i](torch.cat([h, feed(earlier)], -1)).unbind(-1)
        scale = torch.exp(log_scale.clamp(-6, 4))
        if i < 2:
            return torch.distributions.StudentT(2.1 + F.softplus(tail), loc, scale)
        return torch.distributions.Normal(loc, scale)

    def loss(self, parts, x, mask):
        shifted = torch.cat([torch.zeros_like(parts[:, :1]), parts[:, :-1]], 1)
        h = self.hidden(torch.cat([feed(shifted), x], -1))[mask]
        y = parts[mask]
        total = sum(-self.law(i, h, y[:, :i]).log_prob(y[:, i]).mean() for i in range(PARTS))
        return total / PARTS

    def draw(self, h):
        done = h.new_zeros(len(h), 0)
        for i in range(PARTS):
            y = self.law(i, h, done).sample()
            high = self.clip if i < 2 else math.log(self.clip + self.eps)
            low = math.log(self.eps) if i in (2, 3) else -high  # 影线最短为 0
            done = torch.cat([done, y.clamp(low, high)[:, None]], 1)
        return done




@torch.no_grad()
def rollout(net: CandleNet, panel: Panel, asset: int, day: int, days: int, samples: int, seed: int) -> np.ndarray:
    """从截止日 day 起逐根抽样，返回 [samples, 根数, 5]。只读取截止日及以前的行情。"""
    net.eval()
    device = panel.device
    parts, x, _ = panel.batch(np.array([[asset, day]]), days)
    ctx = net.length - panel.cfg["horizon_days"] * SLOTS
    steps = int((np.flatnonzero(panel.day <= day + days)[-1] + 1) - panel.end[day])
    # 明确切断未来：目标期的行情部分从不进入输入。
    past = torch.cat([torch.zeros_like(parts[:, :1]), parts[:, : ctx - 1]], 1)
    size = net.dim // net.heads
    shape = (samples, net.heads, ctx + steps, size)
    cache = [(torch.zeros(shape, device=device), torch.zeros(shape, device=device)) for _ in net.blocks]
    seeded = [(k[:1], v[:1]) for k, v in cache]
    net.hidden(torch.cat([feed(past), x[:, :ctx]], -1), seeded, 0)
    for k, v in cache:
        k[:, :, :ctx], v[:, :, :ctx] = k[:1, :, :ctx].clone(), v[:1, :, :ctx].clone()
    out = torch.empty(samples, steps, PARTS, device=device)
    last = parts[:, ctx - 1].expand(samples, -1)
    with torch.random.fork_rng(devices=[0] if device == "cuda" else []):
        torch.manual_seed(seed)
        for s in range(steps):
            token = torch.cat([feed(last), x[:, ctx + s].expand(samples, -1)], -1)[:, None]
            last = net.draw(net.hidden(token, cache, ctx + s)[:, 0])
            out[:, s] = last
    return out.cpu().numpy().astype(float)


def train(panel: Panel, pairs: np.ndarray, cfg: dict, epochs: int, valid: np.ndarray | None = None, log=print):
    """训练 epochs 轮。学习率按 max_epochs 的同一条曲线走，重训只是在选定轮数提前停下。"""
    c = cfg["train"]
    torch.manual_seed(c["seed"])
    order = np.random.default_rng(c["seed"])
    net = CandleNet(cfg).to(panel.device)
    nn.init.normal_(net.position, std=0.02)
    opt = torch.optim.AdamW(net.parameters(), lr=c["learning_rate"], weight_decay=c["weight_decay"])
    per = math.ceil(len(pairs) / c["batch"])
    total = per * c["max_epochs"]
    warm = max(1, int(total * c["warmup"]))

    def rate(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    schedule = torch.optim.lr_scheduler.LambdaLR(opt, rate)
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        running = 0.0
        shuffled = pairs[order.permutation(len(pairs))]
        for i in range(0, len(pairs), c["batch"]):
            loss = net.loss(*panel.batch(shuffled[i : i + c["batch"]]))
            if not torch.isfinite(loss):
                raise ValueError("训练损失无效")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            schedule.step()
            running += loss.item() / per
        row = dict(epoch=epoch, train=running)
        if valid is not None:
            net.eval()
            with torch.no_grad():
                parts = [net.loss(*panel.batch(valid[i : i + 256])).item() for i in range(0, len(valid), 256)]
            row["valid"] = float(np.mean(parts))
        history.append(row)
        log(row)
    return net, history


def fit(panel: Panel, train_end: int, cfg: dict, log=print):
    """先用末尾若干周选轮数，再用全部训练段从头重训。验证段与训练段按目标期清除重叠。"""
    pairs = panel.windows(train_end)
    ends = panel.date[pairs[:, 1] + cfg["horizon_days"]]
    border = train_end - 7 * cfg["train"]["validation_weeks"]
    cutoffs = panel.date[pairs[:, 1]]
    inner, valid = pairs[ends <= border], pairs[cutoffs >= border]
    if not len(inner) or not len(valid):
        raise ValueError("训练历史不足")
    _, history = train(panel, inner, cfg, cfg["train"]["max_epochs"], valid, log)
    epochs = min(history, key=lambda r: r["valid"])["epoch"]
    log(f"选定 {epochs} 轮，训练窗口 {len(pairs)}")
    net, refit = train(panel, pairs, cfg, epochs, None, log)
    return net, dict(epochs=epochs, windows=len(pairs), select=history, refit=refit)


def weights(net: CandleNet) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}


def restore(arrays, cfg: dict) -> CandleNet:
    net = CandleNet(cfg)
    expected = net.state_dict()
    if set(arrays) != set(expected):
        raise ValueError("权重名称与网络结构不符")
    state = {}
    for k, v in expected.items():
        x = np.asarray(arrays[k])
        if x.shape != tuple(v.shape) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f"权重 {k} 的形状或数值无效")
        state[k] = torch.from_numpy(x.copy())
    net.load_state_dict(state)
    return net.eval()
