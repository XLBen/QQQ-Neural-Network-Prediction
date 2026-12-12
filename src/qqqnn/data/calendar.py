"""交易日历与事件日历：周度锚点、未来一周的交易日、休市与提前收盘、FOMC 日期。"""

from __future__ import annotations

from datetime import datetime, time
from functools import lru_cache
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from qqqnn.config import CONFIG_DIR, load_config

# 交易时段来自 configs/base.yaml 的 market（导入时读一次）
_MARKET = load_config()["market"]


def _minutes(hhmm: str) -> int:
    h, m = map(int, hhmm.split(":"))
    return h * 60 + m


NY = ZoneInfo(_MARKET["tz"])
OPEN_MIN, CLOSE_MIN = _minutes(_MARKET["open"]), _minutes(_MARKET["close"])
EARLY_CLOSE_MIN = _minutes(_MARKET["early_close"])
BAR_MIN = int(_MARKET["bar_minutes"])
N_SLOTS = (CLOSE_MIN - OPEN_MIN) // BAR_MIN            # 一个完整交易日的 K 线根数
EDGE_SLOTS = int(_MARKET["edge_minutes"]) // BAR_MIN   # 开盘后 / 收盘前各几根
FOMC_SLOTS = tuple((_minutes(t) - OPEN_MIN) // BAR_MIN for t in _MARKET["fomc_window"])  # [起, 止)
DATA_READY = time.fromisoformat(_MARKET["data_ready"])
CAL_START, CAL_END = _MARKET["calendar_start"], _MARKET["calendar_end"]


def slot_of(t: pd.DatetimeIndex) -> np.ndarray:
    """K 线起始时刻 → 当天第几根（开盘第一根 = 0）。"""
    return np.asarray(((t.hour * 60 + t.minute) - OPEN_MIN) // BAR_MIN)


def now_ny() -> datetime:
    return datetime.now(NY).replace(tzinfo=None)


def _events(name: str) -> pd.DataFrame:
    return pd.read_csv(CONFIG_DIR / "events" / f"{name}.csv", comment="#", parse_dates=["date"])


def holidays() -> set[pd.Timestamp]:
    df = _events("holidays")
    return set(df.loc[df["type"] == "closed", "date"])


def nyse_holidays(start: str = CAL_START, end: str = CAL_END) -> set[pd.Timestamp]:
    """按交易所规则推算的整日休市日（日程提前公布，可用于历史周的「下周是否缩短」）。

    规则：元旦、马丁路德金日、总统日、耶稣受难日、阵亡将士纪念日、六月节（2022 起）、
    独立日、劳动节、感恩节、圣诞节；周末顺延到最近的工作日（元旦落在周六时不提前）。
    另加 configs/events/holidays.csv 里登记的日期（含历史上的临时休市）。
    """
    from pandas.tseries.holiday import (
        AbstractHolidayCalendar,
        GoodFriday,
        Holiday,
        USLaborDay,
        USMartinLutherKingJr,
        USMemorialDay,
        USPresidentsDay,
        USThanksgivingDay,
        nearest_workday,
        sunday_to_monday,
    )

    class NYSE(AbstractHolidayCalendar):
        rules = [
            Holiday("元旦", month=1, day=1, observance=sunday_to_monday),
            USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
            Holiday("六月节", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
            Holiday("独立日", month=7, day=4, observance=nearest_workday),
            USLaborDay, USThanksgivingDay,
            Holiday("圣诞节", month=12, day=25, observance=nearest_workday),
        ]

    return set(NYSE().holidays(start, end)) | holidays()


@lru_cache(maxsize=4)
def rule_trading_days(start: str = CAL_START, end: str = CAL_END) -> pd.DatetimeIndex:
    """按交易所规则推算的交易日（工作日去掉 nyse_holidays）。只依赖提前公布的日程，不依赖已下载的数据。"""
    hol = nyse_holidays(start, end)
    return pd.DatetimeIndex([d for d in pd.bdate_range(start, end) if d not in hol])


def target_ends(idx: pd.DatetimeIndex) -> pd.Series:
    """每个交易日 d 的预测目标日（「自然周」的最后一个交易日）。

    d 所在周后面还有交易日 → 本周最后一个交易日；d 已是本周最后一个交易日 → 下一周的最后一个交易日。
    只用规则日历，所以历史与实盘一致，也不会因为数据截断而改变。
    """
    cal = rule_trading_days()
    last = pd.Series(cal, index=cal).groupby(cal.to_period("W-FRI")).max()
    wk = pd.DatetimeIndex(idx).to_period("W-FRI")
    this_last = pd.DatetimeIndex(last.reindex(wk).to_numpy())
    next_last = pd.DatetimeIndex(last.reindex(wk + 1).to_numpy())
    ends = np.where(pd.DatetimeIndex(idx) >= this_last, next_last, this_last)
    return pd.Series(pd.DatetimeIndex(ends), index=idx)


def days_in_window(idx: pd.DatetimeIndex, ends: pd.Series) -> pd.Series:
    """(d, 目标日] 之间有几个交易日（规则日历）。"""
    cal = rule_trading_days()
    n = cal.searchsorted(pd.DatetimeIndex(ends), side="right") - cal.searchsorted(pd.DatetimeIndex(idx), side="right")
    return pd.Series(n.astype(float), index=idx)


def complete_trading_days(trading_days: pd.DatetimeIndex, now: datetime) -> pd.DatetimeIndex:
    """已经收盘（并留出数据落地时间）的交易日。"""
    now_ts = pd.Timestamp(now)
    done = (trading_days < now_ts.normalize()) | ((trading_days == now_ts.normalize()) & (now_ts.time() >= DATA_READY))
    return trading_days[done]


def early_closes() -> set[pd.Timestamp]:
    df = _events("holidays")
    return set(df.loc[df["type"] == "early_close", "date"])


def fomc_days() -> set[pd.Timestamp]:
    """FOMC 会议的第二天（决议公布日，美东 14:00）。"""
    return set(_events("fomc")["date"])


def cpi_days() -> set[pd.Timestamp]:
    """CPI 发布日（美东 08:30，开盘前）。"""
    return set(_events("cpi")["date"])


def week_start(d: pd.Timestamp) -> pd.Timestamp:
    """d 所在周的周一。"""
    d = pd.Timestamp(d).normalize()
    return d - pd.Timedelta(days=d.weekday())


def complete_week_anchors(trading_days: pd.DatetimeIndex, now: datetime) -> pd.DatetimeIndex:
    """每个「已经结束」的交易周的最后一个交易日（通常是周五）。

    一周算结束：该周的周五已过，或者今天就是周五且已过收盘时间。
    """
    s = pd.Series(trading_days, index=trading_days)
    last = s.groupby(trading_days.to_period("W-FRI")).max()
    friday = last.index.to_timestamp(how="end").normalize()
    now_ts = pd.Timestamp(now)
    done = (friday < now_ts.normalize()) | (
        (friday == now_ts.normalize()) & (now_ts.time() >= DATA_READY)
    )
    return pd.DatetimeIndex(last[done].values)


def target_week(now: datetime) -> tuple[pd.Timestamp, pd.Timestamp]:
    """按日历推算：(最近一个已结束周的最后交易日, 应预测的那一周的周一)。不依赖已下载的数据。"""
    start = pd.Timestamp(now).normalize() - pd.Timedelta(days=21)
    days = pd.bdate_range(start, pd.Timestamp(now).normalize())
    hol = holidays()
    days = pd.DatetimeIndex([d for d in days if d not in hol])
    anchor = complete_week_anchors(days, now)[-1]
    return anchor, week_start(anchor) + pd.Timedelta(days=7)


def trading_days_of_week(monday: pd.Timestamp) -> list[pd.Timestamp]:
    """某周的交易日（剔除休市日）。"""
    days = pd.bdate_range(monday, monday + pd.Timedelta(days=4))
    hol = holidays()
    return [d for d in days if d not in hol]


def session_slots(day: pd.Timestamp) -> list[pd.Timestamp]:
    """某交易日的 K 线起始时间（美东），提前收盘日到提前收盘时刻为止。"""
    close = EARLY_CLOSE_MIN if day in early_closes() else CLOSE_MIN
    return list(day.normalize() + pd.to_timedelta(np.arange(OPEN_MIN, close, BAR_MIN), unit="min"))
