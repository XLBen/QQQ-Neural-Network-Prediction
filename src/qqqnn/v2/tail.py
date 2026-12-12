"""POT 研究对照。用矩估计避免在线数值优化；不足时拒绝外推。"""

import numpy as np

from .paths import eligible_records


def pot(records, cutoff, variance, center, cfg):
    eligible = eligible_records(records, cutoff)
    rows = [r for r in eligible if r["week_end"] and "variance" in r]
    if len({r["target_end"] for r in rows}) != len(rows):
        raise ValueError("每个目标周只能有一份尾部记录")
    if variance <= 0 or any(r["variance"] <= 0 for r in rows):
        raise ValueError("方差无效")
    losses = np.array(
        [(r["center"] - r["actual_log_return"]) / np.sqrt(r["variance"]) for r in rows]
    )
    if not np.isfinite(losses).all():
        raise ValueError("尾部损失无效")
    result = dict(n=len(rows), p_crash=None, excess=0)
    if not rows:
        return result | dict(status="无整周复盘")
    u = float(np.quantile(losses, cfg["evt_threshold"]))
    excess = losses[losses > u] - u
    result.update(excess=len(excess), threshold=u)
    if len(excess) < cfg["evt_min_excess"] or u <= 0:
        return result | dict(status="超阈样本不足或阈值无效")
    mean, var = excess.mean(), excess.var(ddof=1)
    if var <= 0 or not np.isfinite(var):
        return result | dict(status="超额方差无效")
    xi = float(0.5 * (1 - mean**2 / var))
    beta = float(mean * (1 - xi))
    if not -0.5 < xi < 0.5 or beta <= 0 or (1 + xi * excess.max() / beta) <= 0:
        return result | dict(status="形状或支撑域不稳")
    rate = len(excess) / len(rows)
    tail = 1 - cfg["evt_quantile"]
    if not 0 < tail < rate:
        return result | dict(status="目标分位不在尾部")
    z = np.log(rate / tail)
    q = u + beta * (z if abs(xi) < 1e-8 else np.expm1(xi * z) / xi)
    es = q + (beta + xi * (q - u)) / (1 - xi)
    sd = np.sqrt(variance)
    result.update(
        shape=xi,
        scale=beta,
        var_loss=float(sd * q - center),
        es_loss=float(sd * es - center),
        status="下跌阈值未进入尾部",
    )
    x = (center - np.log1p(cfg["crash"])) / sd - u
    if x >= 0 and 1 + xi * x / beta > 0:
        survival = np.exp(-x / beta) if abs(xi) < 1e-8 else np.exp(-np.log1p(xi * x / beta) / xi)
        result.update(status="研究对照", p_crash=float(rate * survival))
    elif x >= 0:
        result.update(status="下跌阈值超出支撑域")
    return result
