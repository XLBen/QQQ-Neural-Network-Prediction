"""所有时间为纽约本地交易时钟。分钟索引为开盘时刻。"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from qqqnn.data import calendar


@dataclass(frozen=True)
class Day:
    date: pd.Timestamp
    steps: np.ndarray
    event: str = ""
    issue: str = ""
    halted: tuple[int, ...] = ()
    reviewed: bool = False
    missing: tuple[str, ...] = ()

    @property
    def variance(self):
        return float("nan") if self.issue else float(self.steps @ self.steps)


def asof(records, cutoff):
    """修订序列只取已发布版本；事件日程的 event_at 可以晚于 cutoff。"""
    if records.empty:
        return records.copy()
    if not {"symbol", "event_at", "available_at", "source", "revision", "hash"} <= set(records):
        raise ValueError("缺少数据版本信息")
    published = pd.to_datetime(records.available_at, utc=True)
    clock = pd.Timestamp(cutoff)
    if clock.tzinfo is None:
        clock = clock.tz_localize("America/New_York")
    return (
        records.assign(available_at=published)
        .loc[published <= clock]
        .sort_values("available_at")
        .drop_duplicates(["symbol", "event_at", "source"], keep="last")
    )


@lru_cache(maxsize=8192)
def _slots(d):
    return tuple(calendar.session_slots(d))


def session(day, bars, previous, close, tolerance, event="", *, halt=None, reviewed=None):
    day = pd.Timestamp(day)
    slots = pd.DatetimeIndex(_slots(day))
    if (
        not bars.index.is_unique
        or not bars.index.is_monotonic_increasing
        or not bars.index.isin(slots).all()
    ):
        raise ValueError("盘中网格重复或错位")
    missing = slots.difference(bars.index)
    halted = ()
    if len(missing):
        if not halt:
            raise ValueError("盘中网格缺失")
        start, end = (day + pd.Timedelta(t) for t in halt)
        allowed = slots[(slots >= start) & (slots + pd.Timedelta(minutes=5) <= end)]
        if not missing.isin(allowed).all() or slots[0] in missing:
            raise ValueError("缺口超出已核实的全市场停牌区间")
        halted = tuple(int(i) for i in slots.get_indexer(missing))
    # 只延用上次成交标记，不创造交易、复牌前价格或成交量。已有 NaN 不填。
    marks = bars.Close.reindex(slots, method="ffill").to_numpy(float)
    prices = np.r_[previous, bars.Open.iloc[0], marks]
    if not np.isfinite(np.r_[prices, close]).all() or min(prices.min(), close) <= 0:
        raise ValueError("价格无效")
    conflict = bool(abs(prices[-1] / close - 1) > tolerance)
    if conflict:
        if (
            not reviewed
            or not np.allclose([close, prices[-1]], reviewed, atol=0.0001, rtol=0)
            or not bars.Low.iloc[-1] <= close <= bars.High.iloc[-1]
        ):
            raise ValueError("日线与分钟收盘偏差超限或行情已修订")
    # 所有交易日统一使用同一未复权日线终点，下一日从该终点继续。
    prices[-1] = close
    steps = np.diff(np.log(prices))
    if not np.any(steps):
        raise ValueError("全日零方差")
    return Day(day, steps, event, halted=halted, reviewed=conflict)


def sessions(daily, bars, start, cutoff, cfg):
    """传入同一快照的未复权常规交易数据，缺口直接阻断。"""
    cal = calendar.rule_trading_days()
    dates = cal[(cal >= pd.Timestamp(start)) & (cal <= pd.Timestamp(cutoff))]
    if dates.empty or dates[-1] != pd.Timestamp(cutoff):
        raise ValueError("截止日必须为交易日")
    groups = bars.groupby(bars.index.normalize())
    days = []
    for d in dates:
        prev = cal[cal.get_loc(d) - 1]
        if d not in groups.groups or d not in daily.index or prev not in daily.index:
            raise ValueError(f"{d.date()} 数据不完整")
        bars_d = groups.get_group(d)
        bars_d = bars_d.loc[: _slots(d)[-1]]
        try:
            current = session(
                d,
                bars_d,
                daily.at[prev, "Close"],
                daily.at[d, "Close"],
                cfg["close_tolerance"],
                halt=cfg.get("market_halts", {}).get(str(d.date())),
                reviewed=cfg.get("reviewed_close", {})
                .get(cfg.get("symbol"), {})
                .get(str(d.date())),
            )
        except ValueError as exc:
            # 仅隔离已复核的历史缺口，未知问题和截止日仍阻断。
            if str(d.date()) not in cfg.get("quarantine", []) or d == dates[-1]:
                raise ValueError(f"{d.date()} {exc}") from exc
            if str(exc) != "盘中网格缺失":
                raise
            missing = pd.DatetimeIndex(_slots(d)).difference(bars_d.index)
            current = Day(d, np.empty(0), issue=str(exc), missing=tuple(missing.strftime("%H:%M")))
        days.append(current)
    return days


def schedule(cutoff):
    cal = calendar.rule_trading_days()
    cutoff = pd.Timestamp(cutoff)
    if cutoff not in cal:
        raise ValueError("非交易日")
    end = calendar.target_ends(pd.DatetimeIndex([cutoff])).iloc[0]
    if pd.isna(end):
        raise ValueError("交易日历未覆盖预测期")
    return cal[(cal > cutoff) & (cal <= end)]


@lru_cache(maxsize=1)
def _early():
    return calendar.early_closes()


def features(history, future, cfg):
    w = cfg["windows"]
    if len(history) < max(w) or not len(future) or future[0] <= history[-1].date:
        raise ValueError("历史或预测窗口无效")
    rv = np.array([d.variance for d in history[-max(w) :]])
    if not np.isfinite(rv).all():
        raise ValueError("近期特征窗口含隔离日")
    last = history[-1]
    ret = last.steps[1:]
    # 只用已结束的盘中曲线。半日盘等比例映射到相同的 26 个位置。
    curve = np.interp(np.linspace(0, 1, 26), np.linspace(0, 1, len(ret)), ret.cumsum()) / np.sqrt(
        last.variance
    )
    return dict(
        cutoff=last.date,
        target_end=future[-1],
        h=len(future),
        week_end=last.date.to_period("W-FRI") != future[0].to_period("W-FRI"),
        har=[
            *[float(np.log(rv[-n:].mean())) for n in w],
            len(future),
            sum(d in _early() for d in future),
        ],
        extra=[
            last.steps[0] ** 2 / last.variance,
            *[float(x @ x) / last.variance for x in np.array_split(ret, 3)],
            float(last.date in _early()),
        ],
        curve=curve,
    )


def samples(days, cfg):
    dates = pd.DatetimeIndex([d.date for d in days])
    if dates.empty or not dates.equals(
        calendar.rule_trading_days(str(dates[0].date()), str(dates[-1].date()))
    ):
        raise ValueError("交易日不连续")
    endpoints = calendar.target_ends(dates)
    rows = []
    for i in range(max(cfg["windows"]) - 1, len(days)):
        end = endpoints.iloc[i]
        if pd.isna(end) or end > dates[-1] or end >= pd.Timestamp(cfg["holdout"]):
            continue
        j = dates.get_loc(end)
        if any(d.issue for d in days[i - max(cfg["windows"]) + 1 : j + 1]):
            continue
        row = features(days[i - max(cfg["windows"]) + 1 : i + 1], dates[i + 1 : j + 1], cfg)
        row["variance"] = sum(d.variance for d in days[i + 1 : j + 1])
        rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("没有完整开发周")
    return frame[frame.target_end.isin(frame.loc[frame.week_end, "target_end"])].reset_index(
        drop=True
    )
