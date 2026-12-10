"""条件蒙特卡洛：生成下一周的 5 分钟价格路径，汇总成扇面。

一周的对数收益 r 的模型（事件：FOMC 决议 14:00–15:00 放大、CPI 发布日开盘跳空放大）：
    r = μ + κ·σ·M，  M = exp(s·ε − s²/2)·Z
- σ：神经网络预测的下周波动率；κ：ACI 校准出的宽度系数
- exp(s·ε − s²/2)：波动率本身的不确定性（s = 波动率预测的样本外误差标准差）
- Z：由各 5 分钟步的 Student-t 噪声累加而来（肥尾）
- μ = κ·σ·Φ⁻¹(p_up)，使得模拟出的上涨概率与模型给出的 p_up 一致
每一步的方差按「日内 U 型占比 + 隔夜跳空 + FOMC 尖峰」分配，总和等于一周。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from qqqnn.data import calendar
from qqqnn.fan.intraday import BUCKETS, N_SLOTS


def days_grid(days: list[pd.Timestamp]) -> pd.DatetimeIndex:
    """这些交易日所有 5 分钟 K 线的起始时间（美东）。"""
    return pd.DatetimeIndex([t for day in days for t in calendar.session_slots(day)])


def week_grid(monday: pd.Timestamp) -> pd.DatetimeIndex:
    """目标周所有 5 分钟 K 线的起始时间（美东）。"""
    times = []
    for day in calendar.trading_days_of_week(monday):
        times += calendar.session_slots(day)
    return pd.DatetimeIndex(times)


def step_shares(grid: pd.DatetimeIndex, slot_share: np.ndarray, s_on: float, fomc_mult: float,
                cpi_mult: float = 1.0) -> np.ndarray:
    """每一步占一周总方差的比例。"""
    fomc, cpi = calendar.fomc_days(), calendar.cpi_days()
    slot = ((grid.hour * 60 + grid.minute) - 570) // 5
    v = (1 - s_on) * slot_share[np.clip(slot, 0, N_SLOTS - 1)]
    first = np.r_[True, grid.normalize()[1:] != grid.normalize()[:-1]]
    is_cpi = np.array([d in cpi for d in grid.normalize()])
    v = v + first * s_on * np.where(is_cpi, cpi_mult, 1.0)  # 每天第一根 K 线承担隔夜跳空；CPI 日放大
    is_fomc = np.array([d in fomc for d in grid.normalize()])
    v = v * np.where(is_fomc & (slot >= 54) & (slot < 66), fomc_mult, 1.0)  # 14:00 至 15:00
    return v / v.sum()


def mixing_draws(s_res: float, n: int, seed: int = 0) -> np.ndarray:
    """M = exp(s·ε − s²/2)·Z 的样本，用于周度分位数计算与 ACI。"""
    rng = np.random.default_rng(seed)
    return np.exp(s_res * rng.standard_normal(n) - s_res**2 / 2) * rng.standard_normal(n)


def drift(p_up: float, scale: float) -> float:
    return float(scale * norm.ppf(np.clip(p_up, 0.05, 0.95)))


def base_drift(grid: pd.DatetimeIndex, profile: dict) -> np.ndarray:
    """每一步的「历史平均收益」（已收缩），由 intraday.drift_profile 的各成分拼出来。"""
    fomc, cpi = calendar.fomc_days(), calendar.cpi_days()
    slot = np.asarray(((grid.hour * 60 + grid.minute) - 570) // 5)
    days = grid.normalize()
    first = np.r_[True, days[1:] != days[:-1]]
    base = np.zeros(len(grid))
    for name, (lo, hi) in BUCKETS.items():
        if name in profile["buckets"]:
            n_slots = N_SLOTS if len(profile["buckets"]) == 1 else hi - lo
            sel = (slot >= lo) & (slot < hi) if len(profile["buckets"]) > 1 else np.ones(len(grid), bool)
            base[sel] += profile["buckets"][name]["kept"] / n_slots
    base[first] += profile["overnight"]["kept"]
    for k, w in enumerate(profile["weekday"]):  # 星期几的偏差平摊到当天盘中
        base[np.asarray(days.weekday == k)] += w["kept"] / N_SLOTS
    is_cpi = np.array([d in cpi for d in days])
    base[first & is_cpi] += profile["cpi_gap"]["kept"]
    is_fomc = np.array([d in fomc for d in days])
    pre = is_fomc & (slot < 54)
    if pre.any():
        base[pre] += profile["fomc_pre"]["kept"] / 54
    return base


def simulate_paths(S0: float, p_up: float, sigma: float, kappa: float, s_res: float,
                   shares: np.ndarray, df: float, n: int, seed: int = 0, base: np.ndarray | None = None,
                   mu: float | None = None) -> np.ndarray:
    """返回价格路径矩阵 [n, 步数]，第 j 列是第 j 根 5 分钟 K 线收盘时的价格。

    base：每一步的历史平均收益（base_drift）。给了它，一周的总漂移仍是 μ，只是先按 base 的形状分配，
    剩下的 μ − Σbase 再按方差占比分配；不给时与旧版完全相同。mu：直接指定总漂移（周中更新时用）。
    """
    rng = np.random.default_rng(seed)
    scale = kappa * sigma
    mu = drift(p_up, scale) if mu is None else mu
    path_scale = scale * np.exp(s_res * rng.standard_normal(n) - s_res**2 / 2)  # 每条路径一个波动水平
    t = rng.standard_t(df, size=(n, len(shares))) * np.sqrt((df - 2) / df)  # 单位方差的肥尾噪声
    det = mu * shares if base is None else base + (mu - base.sum()) * shares
    steps = det + path_scale[:, None] * np.sqrt(shares) * t
    return S0 * np.exp(np.cumsum(steps, axis=1))


def expected_path(S0: float, p_up: float, sigma: float, kappa: float, shares: np.ndarray,
                  base: np.ndarray | None = None, mu: float | None = None) -> np.ndarray:
    """不含噪声的中线：每一步的确定性漂移累加（模型认为「平均会怎么走」）。"""
    mu = drift(p_up, kappa * sigma) if mu is None else mu
    det = mu * shares if base is None else base + (mu - base.sum()) * shares
    return S0 * np.exp(np.cumsum(det))


def typical_path(paths: np.ndarray) -> np.ndarray:
    """「典型走法」：终点收益与路径波动都最接近中位数的那一条模拟路径（示意，不是预测）。"""
    lr = np.diff(np.log(paths), axis=1)
    feats = np.column_stack([np.log(paths[:, -1] / paths[:, 0]), lr.std(axis=1)])
    z = (feats - np.median(feats, axis=0)) / (feats.std(axis=0) + 1e-12)
    return paths[int(np.argmin((z**2).sum(axis=1)))]


def fan_summary(grid: pd.DatetimeIndex, paths: np.ndarray, quantiles: list[float], n_samples: int) -> dict:
    qs = np.quantile(paths, quantiles, axis=0)
    final = paths[:, -1]
    return {
        "times": [t.isoformat() for t in grid],
        "quantiles": {f"{q:.2f}": np.round(qs[i], 3).tolist() for i, q in enumerate(quantiles)},
        "samples": np.round(paths[:n_samples], 3).tolist(),
        "final_close_quantiles": {f"{q:.2f}": round(float(np.quantile(final, q)), 3) for q in quantiles},
    }


WEAK_STRENGTH = 0.03  # |P(上涨) − 0.5| 小于此值时，主情景标为「弱」（接近五五开）


def scenarios(paths: np.ndarray, S0: float) -> dict:
    """情景收束：按周五收盘高于/低于 S0 把路径分成「偏涨」「偏跌」两组。

    概率较高的一组是主情景，它的逐点中位数就是「明确走势」，组内 25–75% 是大致区间。
    这只是把同一个分布换一种读法，不增加任何方向信息。
    """
    final = paths[:, -1]
    out: dict = {}
    for name, mask in (("up", final > S0), ("down", final <= S0)):
        g = paths[mask] if mask.any() else paths
        q = np.quantile(g, [0.25, 0.5, 0.75], axis=0)
        out[name] = {
            "prob": float(mask.mean()),
            "median": np.round(q[1], 3).tolist(),
            "q25": np.round(q[0], 3).tolist(),
            "q75": np.round(q[2], 3).tolist(),
            "final_median": round(float(q[1, -1]), 3),
            "final_q25": round(float(q[0, -1]), 3),
            "final_q75": round(float(q[2, -1]), 3),
            "final_return": float(q[1, -1] / S0 - 1),
        }
    p_up = out["up"]["prob"]
    out["main"] = "up" if p_up >= 0.5 else "down"
    out["strength"] = abs(p_up - 0.5)
    out["weak"] = out["strength"] < WEAK_STRENGTH
    return out
