"""日内波动形状：一天里每个 5 分钟时段占当天波动的比例（U 型），以及隔夜跳空的占比。

只使用 cutoff（训练截止日）当天及以前的数据。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

N_SLOTS = 78  # 09:30 到 15:55，每 5 分钟一根


def bar_returns(bars: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """完整交易日（78 根）的 5 分钟对数收益，列：day, slot, r。第一根用开盘价，隔夜跳空另算。"""
    bars = bars[bars.index.normalize() <= cutoff]
    t = bars.index
    slot = ((t.hour * 60 + t.minute) - 570) // 5
    df = pd.DataFrame({"day": t.normalize(), "slot": slot, "o": bars["Open"], "c": bars["Close"]})
    full = df.groupby("day")["slot"].transform("size") == N_SLOTS  # 只用完整交易日
    df = df[full].copy()
    prev = df.groupby("day")["c"].shift(1)
    df["r"] = np.log(df["c"] / prev.fillna(df["o"]))
    return df[["day", "slot", "r"]]


def slot_shares(bars: pd.DataFrame, cutoff: pd.Timestamp, lookback_years: int = 3,
                exclude_days: set | None = None) -> np.ndarray:
    """每个时段的方差占比（和为 1），用 cutoff 之前 lookback_years 年的普通交易日（排除 FOMC 日）。"""
    df = bar_returns(bars, cutoff)
    df = df[df["day"] > cutoff - pd.DateOffset(years=lookback_years)]
    if exclude_days:
        df = df[~df["day"].isin(exclude_days)]
    r2 = df["r"] ** 2
    df = df.assign(r2=r2.clip(upper=r2.quantile(0.995)) if len(df) else r2)  # 压制极端值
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


def fomc_multiplier(bars: pd.DataFrame, cutoff: pd.Timestamp, fomc: set, first_slot: int = 54,
                    last_slot: int = 66, fallback: float = 3.0, min_events: int = 16) -> tuple[float, int]:
    """FOMC 决议日 14:00–15:00 的方差，相对普通交易日同一时段方差的倍数（用全部可得历史）。

    返回 (倍数, 使用的 FOMC 日数)。样本不足时返回 fallback。
    """
    df = bar_returns(bars, cutoff)
    window = df[(df["slot"] >= first_slot) & (df["slot"] < last_slot)]
    is_fomc = window["day"].isin(fomc)
    n = int(window.loc[is_fomc, "day"].nunique())
    if n < min_events:
        return fallback, n
    # 用中位数日方差的比值，避免个别极端日（如 2020 年）主导
    daily_var = window.assign(r2=window["r"] ** 2).groupby("day")["r2"].sum()
    ratio = daily_var[daily_var.index.isin(fomc)].median() / daily_var[~daily_var.index.isin(fomc)].median()
    return float(np.clip(ratio, 1.0, 10.0)), n


def gap_multiplier(daily: pd.DataFrame, cutoff: pd.Timestamp, event_days: set, fallback: float = 1.5,
                   lookback_years: int = 5, min_events: int = 24) -> tuple[float, int]:
    """事件日（如 CPI，开盘前公布）隔夜跳空方差相对普通日的倍数（中位数比值）。

    只用最近 lookback_years 年：CPI 的影响随通胀环境变化很大（2021 年后明显变强）。
    """
    d = daily[(daily.index <= cutoff) & (daily.index > cutoff - pd.DateOffset(years=lookback_years))]
    gap2 = np.log(d["Open"] / d["Close"].shift(1)) ** 2
    is_ev = gap2.index.isin(event_days)
    n = int(is_ev.sum())
    if n < min_events:
        return fallback, n
    return float(np.clip(gap2[is_ev].median() / gap2[~is_ev].median(), 1.0, 10.0)), n
