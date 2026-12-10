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
from qqqnn.fan.intraday import N_SLOTS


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


def simulate_paths(S0: float, p_up: float, sigma: float, kappa: float, s_res: float,
                   shares: np.ndarray, df: float, n: int, seed: int = 0) -> np.ndarray:
    """返回价格路径矩阵 [n, 步数]，第 j 列是第 j 根 5 分钟 K 线收盘时的价格。"""
    rng = np.random.default_rng(seed)
    scale = kappa * sigma
    mu = drift(p_up, scale)
    path_scale = scale * np.exp(s_res * rng.standard_normal(n) - s_res**2 / 2)  # 每条路径一个波动水平
    t = rng.standard_t(df, size=(n, len(shares))) * np.sqrt((df - 2) / df)  # 单位方差的肥尾噪声
    steps = mu * shares + path_scale[:, None] * np.sqrt(shares) * t
    return S0 * np.exp(np.cumsum(steps, axis=1))


def fan_summary(grid: pd.DatetimeIndex, paths: np.ndarray, quantiles: list[float], n_samples: int) -> dict:
    qs = np.quantile(paths, quantiles, axis=0)
    final = paths[:, -1]
    return {
        "times": [t.isoformat() for t in grid],
        "quantiles": {f"{q:.2f}": np.round(qs[i], 3).tolist() for i, q in enumerate(quantiles)},
        "samples": np.round(paths[:n_samples], 3).tolist(),
        "final_close_quantiles": {f"{q:.2f}": round(float(np.quantile(final, q)), 3) for q in quantiles},
    }
