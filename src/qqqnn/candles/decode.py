"""从几百条生成的走势里选出唯一一组 K 线。规则在训练前固定，不看真值。

本文件会原样打包进 Kaggle Notebook，只能依赖 numpy。
"""

from __future__ import annotations

import numpy as np


def rebuild(parts: np.ndarray, spot: float, sigma: float, volume_base: np.ndarray, eps: float) -> np.ndarray:
    """[样本, 根数, 5 个量] → [样本, 5, 根数] 的开高低收量。"""
    gap, body = parts[..., 0] * sigma, parts[..., 1] * sigma
    up, down = ((np.exp(parts[..., i]) - eps).clip(0) * sigma for i in (2, 3))
    close = np.cumsum(gap + body, axis=1)
    opened = close - body
    top, bottom = np.maximum(opened, close) + up, np.minimum(opened, close) - down
    prices = [spot * np.exp(x) for x in (opened, top, bottom, close)]
    return np.stack([*prices, np.exp(parts[..., 4] + volume_base)], axis=1)


def medoid(paths: np.ndarray) -> int:
    """与其余走势平均绝对差最小的一条。并列时取编号最小者。"""
    distance = [np.abs(paths - p).mean(axis=1).mean() for p in paths]
    return int(np.argmin(distance))


def choose(bars: np.ndarray) -> dict:
    """收盘路径取中心走势，振幅与成交量取中位数，影线按中心走势自己的上下比例分配。"""
    if bars.ndim != 3 or bars.shape[1] != 5 or not np.isfinite(bars).all() or bars.min() <= 0:
        raise ValueError("生成的 K 线无效")
    logs = np.log(bars[:, :4])
    pick = medoid(logs[:, 3])
    o, h, lo, c = logs[pick]
    spread = np.median(logs[:, 1] - logs[:, 2], axis=0)
    body = np.abs(c - o)
    extra = (spread - body).clip(0)
    up, down = h - np.maximum(o, c), np.minimum(o, c) - lo
    total = up + down
    share = np.divide(up, total, out=np.full_like(up, 0.5), where=total > 1e-12)
    top, bottom = np.maximum(o, c) + extra * share, np.minimum(o, c) - extra * (1 - share)
    band = np.quantile(bars[:, 3], [0.1, 0.9], axis=0)
    return dict(
        Open=np.exp(o).tolist(),
        High=np.exp(top).tolist(),
        Low=np.exp(bottom).tolist(),
        Close=np.exp(c).tolist(),
        Volume=np.median(bars[:, 4], axis=0).tolist(),
        band80=band.tolist(),
        samples=len(bars),
        picked=pick,
    )
