"""日内波动形状：一天里每个 5 分钟时段占当天波动的比例（U 型），以及隔夜跳空的占比。

只使用 cutoff（训练截止日）当天及以前的数据。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

N_SLOTS = 78  # 09:30 到 15:55，每 5 分钟一根


def slot_shares(bars: pd.DataFrame, cutoff: pd.Timestamp) -> np.ndarray:
    """每个时段的方差占比（和为 1）。bars：美东时间索引的 5 分钟 K 线。"""
    bars = bars[bars.index.normalize() <= cutoff]
    t = bars.index
    slot = ((t.hour * 60 + t.minute) - 570) // 5
    df = pd.DataFrame({"day": t.normalize(), "slot": slot, "o": bars["Open"], "c": bars["Close"]})
    full = df.groupby("day")["slot"].transform("size") == N_SLOTS  # 只用完整交易日
    df = df[full].copy()
    prev = df.groupby("day")["c"].shift(1)
    df["r"] = np.log(df["c"] / prev.fillna(df["o"]))  # 第一根用开盘价，隔夜跳空另算
    r2 = df["r"] ** 2
    df["r2"] = r2.clip(upper=r2.quantile(0.995))  # 压制极端值
    if df.empty:
        shares = np.ones(N_SLOTS)
    else:
        shares = df.groupby("slot")["r2"].mean().reindex(range(N_SLOTS)).fillna(0).to_numpy()
        shares = pd.Series(shares).rolling(3, center=True, min_periods=1).mean().to_numpy()  # 轻度平滑
    return shares / shares.sum()


def overnight_share(daily: pd.DataFrame, cutoff: pd.Timestamp, years: int) -> float:
    """隔夜跳空方差占全天（收盘到收盘）方差的比例。daily：未复权的 Open/Close。"""
    d = daily[(daily.index <= cutoff) & (daily.index > cutoff - pd.DateOffset(years=years))]
    gap = np.log(d["Open"] / d["Close"].shift(1))
    total = np.log(d["Close"] / d["Close"].shift(1))
    return float(np.clip((gap**2).mean() / (total**2).mean(), 0.05, 0.6))
