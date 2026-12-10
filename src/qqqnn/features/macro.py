"""宏观与政策类特征：利率、就业、政策不确定性。

这些序列在面板里已经按「公布日期」后移过（见 features/build.py），
这里只需要按交易日做只看过去的运算。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qqqnn.data import calendar
from qqqnn.features.registry import feature, rolling_z

W = 5


@feature("us10y_chg_4w", ["DGS10"], "10 年期美债收益率 4 周变化（百分点）")
def _(p):
    return p["DGS10"] - p["DGS10"].shift(4 * W)


@feature("curve_2s10s", ["DGS10", "DGS2"], "10 年减 2 年期收益率利差（百分点），为负即倒挂")
def _(p):
    return p["DGS10"] - p["DGS2"]


@feature("claims_trend", ["ICSA"], "初请失业金：近 4 周均值相对近 52 周均值的对数比")
def _(p):
    s = np.log(p["ICSA"])
    return s.rolling(4 * W).mean() - s.rolling(52 * W, min_periods=26 * W).mean()


@feature("epu_z", ["USEPUINDXD"], "经济政策不确定性指数：近 4 周均值的 1 年滚动 Z 分数")
def _(p):
    return rolling_z(np.log(p["USEPUINDXD"].clip(lower=1)).rolling(4 * W).mean())


@feature("nfci", ["NFCI"], "芝加哥联储金融条件指数（>0 偏紧）")
def _(p):
    return p["NFCI"]


@feature("nfci_chg_4w", ["NFCI"], "金融条件指数 4 周变化")
def _(p):
    return p["NFCI"] - p["NFCI"].shift(4 * W)


# —— 政策代理：日程是事先公布的，提前知道不算未来信息 ——

def _event_next_week(idx: pd.DatetimeIndex, days: set[pd.Timestamp]) -> pd.Series:
    """对每个交易日：下一周（周一到周五）是否有该事件。"""
    next_monday = idx - pd.to_timedelta(idx.weekday, unit="D") + pd.Timedelta(days=7)
    ev = pd.DatetimeIndex(sorted(days))
    pos = ev.searchsorted(next_monday)
    nxt = ev[np.minimum(pos, len(ev) - 1)]
    has = (pos < len(ev)) & (nxt < next_monday + pd.Timedelta(days=5))
    return pd.Series(has.astype(float), index=idx)


@feature("fomc_next_week", ["QQQ"], "下一周是否有 FOMC 议息决议（日程提前公布）")
def _(p):
    return _event_next_week(p["QQQ"].index, calendar.fomc_days())


@feature("cpi_next_week", ["QQQ"], "下一周是否有 CPI 发布（日程提前公布）")
def _(p):
    return _event_next_week(p["QQQ"].index, calendar.cpi_days())


# —— 日历（日程提前已知）——

def _next_monday(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return idx - pd.to_timedelta(idx.weekday, unit="D") + pd.Timedelta(days=7)


@feature("opex_next_week", ["QQQ"], "下一周是否有月度期权到期日（每月第三个周五）")
def _(p):
    idx = p["QQQ"].index
    nm = _next_monday(idx)
    nf = nm + pd.Timedelta(days=4)
    third_friday = (nf.day >= 15) & (nf.day <= 21)  # 第三个周五一定落在 15–21 日
    return pd.Series(third_friday.astype(float), index=idx)


@feature("month_end_next_week", ["QQQ"], "下一周是否包含月末最后一个交易日")
def _(p):
    idx = p["QQQ"].index
    nm = _next_monday(idx)
    return pd.Series((nm.month != (nm + pd.Timedelta(days=7)).month).astype(float), index=idx)


@feature("short_week_next", ["QQQ"], "下一周是否因休市少于 5 个交易日")
def _(p):
    idx = p["QQQ"].index
    nm = _next_monday(idx)
    hol = calendar.nyse_holidays()
    n_closed = sum(np.isin(nm + pd.Timedelta(days=k), list(hol)).astype(int) for k in range(5))
    return pd.Series((n_closed > 0).astype(float), index=idx)
