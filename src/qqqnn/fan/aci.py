"""自适应共形预测（ACI，Gibbs & Candès 2021）：让扇面宽度根据实际命中情况自我校正。

规则：α_{t+1} = α_t + γ·(α_target − err_t)，err_t = 1 表示实际值跑出了 (1−α_t) 区间。
跑出去太频繁 → α 变小 → 区间变宽；一直落在里面 → α 变大 → 区间变窄。
最终把 α 换算成宽度系数 κ，作用在扇面的波动率上。
只调一个参数，几乎没有过拟合空间。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qqqnn.fan.simulate import drift


def band(p_up: float, sigma: float, alpha: float, M_sorted: np.ndarray, kappa: float = 1.0):
    """周度对数收益的 (α/2, 1−α/2) 区间。"""
    scale = kappa * sigma
    mu = drift(p_up, scale)
    lo, hi = np.quantile(M_sorted, [alpha / 2, 1 - alpha / 2])
    return mu + scale * lo, mu + scale * hi


def run_aci(records: pd.DataFrame, target: float, gamma: float, M: np.ndarray,
            bounds: tuple[float, float], alpha0: float | None = None) -> pd.DataFrame:
    """bounds：α 的上下限（configs/base.yaml 的 fan.aci_alpha_bounds）。"""
    """records：按时间排序，含 p_up、vol（σ）、actual（实际周度对数收益）。返回每周的 α 轨迹。"""
    a_target = 1 - target
    alpha = a_target if alpha0 is None else alpha0
    rows = []
    for idx, r in records.iterrows():
        lo, hi = band(r["p_up"], r["vol"], alpha, M)
        err = float(not (lo <= r["actual"] <= hi))
        raw_lo, raw_hi = band(r["p_up"], r["vol"], a_target, M)
        rows.append({"anchor": idx, "alpha": alpha, "lo": lo, "hi": hi, "actual": r["actual"],
                     "miss": err, "raw_miss": float(not (raw_lo <= r["actual"] <= raw_hi))})
        alpha = float(np.clip(alpha + gamma * (a_target - err), *bounds))
    out = pd.DataFrame(rows).set_index("anchor")
    out.attrs["next_alpha"] = alpha
    return out


def kappa_from_alpha(alpha: float, target: float, M: np.ndarray) -> float:
    """把 ACI 的 α 换算成宽度系数：用 κ 放大后的名义 target 区间 = 原始的 (1−α) 区间。"""
    a_t = 1 - target
    num = np.quantile(M, 1 - alpha / 2) - np.quantile(M, alpha / 2)
    den = np.quantile(M, 1 - a_t / 2) - np.quantile(M, a_t / 2)
    return float(np.clip(num / den, 0.5, 2.5))
