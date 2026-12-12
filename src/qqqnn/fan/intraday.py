"""日内波动形状：一天里每个 5 分钟时段占当天波动的比例（U 型），以及隔夜跳空的占比。

只使用 cutoff（训练截止日）当天及以前的数据。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qqqnn.data import calendar

N_SLOTS = calendar.N_SLOTS  # 一个完整交易日的 K 线根数（由 configs/base.yaml 的 market 推出）


def bar_returns(bars: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """完整交易日（N_SLOTS 根）的 K 线对数收益，列：day, slot, r。第一根用开盘价，隔夜跳空另算。"""
    bars = bars[bars.index.normalize() <= cutoff]
    t = bars.index
    slot = calendar.slot_of(t)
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


def fomc_multiplier(bars: pd.DataFrame, cutoff: pd.Timestamp, fomc: set, fallback: float, min_events: int,
                    first_slot: int = calendar.FOMC_SLOTS[0],
                    last_slot: int = calendar.FOMC_SLOTS[1]) -> tuple[float, int]:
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


# —— 平均收益的时间分布（让中线带上历史上验证过的日内规律）——
# 每个成分都做收缩：均值 × max(0, 1 − 1/t²)；前后两半历史符号不一致的直接归零，所以不显著的规律不会画进图里。

_E = calendar.EDGE_SLOTS
BUCKETS = {"open30": (0, _E), "mid": (_E, N_SLOTS - _E), "close30": (N_SLOTS - _E, N_SLOTS)}


def _shrunk(x: pd.Series, center: float = 0.0) -> dict:
    """x 的均值（相对 center）及其收缩后的值。"""
    x = x.dropna()
    n = len(x)
    if n < 20 or x.std() == 0:
        return {"mean": 0.0, "t": 0.0, "kept": 0.0, "n": n}
    dev = x - center
    m, t = float(dev.mean()), float(dev.mean() / (dev.std() / np.sqrt(n)))
    h = n // 2
    same = np.sign(dev.iloc[:h].mean()) == np.sign(dev.iloc[h:].mean())
    k = max(0.0, 1 - 1 / t**2) if same and t != 0 else 0.0
    return {"mean": m, "t": t, "kept": m * k, "n": n}


def drift_profile(bars: pd.DataFrame | None, daily: pd.DataFrame, cutoff: pd.Timestamp, fomc: set, cpi: set) -> dict:
    """历史上各时间成分的平均对数收益（已收缩），只用 cutoff 及以前的数据。

    成分：隔夜跳空、盘中三段（开盘 30 分钟 / 中段 / 收盘 30 分钟）、星期几相对平均日的偏差、
    FOMC 日开盘到 14:00 相对普通日同段的偏差、CPI 日跳空相对普通跳空的偏差。
    """
    d = daily[daily.index <= cutoff]
    gap = np.log(d["Open"] / d["Close"].shift(1))
    intra = np.log(d["Close"] / d["Open"])
    cc = np.log(d["Close"] / d["Close"].shift(1))
    out: dict = {"overnight": _shrunk(gap)}
    day_mean = float(cc.mean())
    out["weekday"] = [_shrunk(cc[cc.index.weekday == k], day_mean) for k in range(5)]
    out["cpi_gap"] = _shrunk(gap[gap.index.isin(cpi)], float(gap.mean()))
    if bars is not None and len(bars):
        r = bar_returns(bars, cutoff)
        out["buckets"] = {k: _shrunk(r[(r["slot"] >= lo) & (r["slot"] < hi)].groupby("day")["r"].sum())
                          for k, (lo, hi) in BUCKETS.items()}
        pre = r[r["slot"] < calendar.FOMC_SLOTS[0]].groupby("day")["r"].sum()
        out["fomc_pre"] = _shrunk(pre[pre.index.isin(fomc)], float(pre[~pre.index.isin(fomc)].mean()))
    else:  # 没有 5 分钟数据：盘中只用日线的总均值，平均摊开
        out["buckets"] = {"mid": _shrunk(intra)}
        out["fomc_pre"] = {"mean": 0.0, "t": 0.0, "kept": 0.0, "n": 0}
    return out


# —— 周中更新：本周已实现波动比预期大/小，剩下几天的波动跟着调多少 ——

def daily_var(daily: pd.DataFrame) -> pd.Series:
    """每日已实现方差的日线估计：隔夜跳空² + Garman-Klass 盘中方差。"""
    hl = np.log(daily["High"] / daily["Low"]) ** 2
    co = np.log(daily["Close"] / daily["Open"]) ** 2
    gk = (0.5 * hl - (2 * np.log(2) - 1) * co).clip(lower=0)
    return gk + np.log(daily["Open"] / daily["Close"].shift(1)) ** 2


def update_beta(daily: pd.DataFrame, cutoff: pd.Timestamp) -> tuple[float, int]:
    """log(剩余方差/预期) 对 log(已实现方差/预期) 的回归斜率 β（只用 cutoff 以前完整的 5 天周）。

    「预期」用上一周的日均方差代替（历史上没有存档的预测）；周中更新时把预期换成模型的预测，只用 β。
    """
    v = daily_var(daily[daily.index <= cutoff]).dropna()
    wk = v.groupby(v.index.to_period("W-FRI"))
    full = [g.to_numpy() for _, g in wk if len(g) == 5]
    xs, ys = [], []
    for prev, cur in zip(full[:-1], full[1:], strict=True):
        ref = prev.mean()
        for k in range(1, 5):
            so_far, rest = cur[:k].mean(), cur[k:].mean()
            if ref > 0 and so_far > 0 and rest > 0:
                xs.append(np.log(so_far / ref))
                ys.append(np.log(rest / ref))
    if len(xs) < 100:
        return 0.5, len(xs)
    x, y = np.array(xs), np.array(ys)
    return float(np.clip(np.cov(x, y)[0, 1] / x.var(ddof=1), 0.0, 1.0)), len(xs)
