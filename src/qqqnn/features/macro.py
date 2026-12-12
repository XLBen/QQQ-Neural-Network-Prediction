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

# 「目标期」= 从当天收盘到预测目标日（自然周的最后一个交易日，见 calendar.target_ends）。
# 周五（周末前最后一个交易日）的目标期就是下一整周，和原来的「下一周」含义一致。

def _event_in_window(idx: pd.DatetimeIndex, days: set[pd.Timestamp]) -> pd.Series:
    """对每个交易日：目标期 (d, 目标日] 内是否有该事件。"""
    ends = calendar.target_ends(idx)
    ev = pd.DatetimeIndex(sorted(days))
    pos = ev.searchsorted(idx, side="right")
    nxt = ev[np.minimum(pos, len(ev) - 1)]
    has = (pos < len(ev)) & (nxt <= pd.DatetimeIndex(ends))
    return pd.Series(has.astype(float), index=idx)


@feature("fomc_next_week", ["MAIN"], "目标期内是否有 FOMC 议息决议（日程提前公布）")
def _(p):
    return _event_in_window(p["MAIN"].index, calendar.fomc_days())


@feature("cpi_next_week", ["MAIN"], "目标期内是否有 CPI 发布（日程提前公布）")
def _(p):
    return _event_in_window(p["MAIN"].index, calendar.cpi_days())


# —— 日历（日程提前已知）——

def _opex_days() -> set[pd.Timestamp]:
    """每月第三个周五（休市时提前到前一个交易日）。"""
    cal = calendar.rule_trading_days()
    out = set()
    for m in pd.period_range(cal[0], cal[-1], freq="M"):
        fri = [d for d in pd.date_range(m.start_time, m.end_time) if d.weekday() == 4][2]
        out.add(cal[cal.searchsorted(fri, side="right") - 1])
    return out


def _month_end_days() -> set[pd.Timestamp]:
    cal = calendar.rule_trading_days()
    return set(cal[:-1][cal[:-1].month != cal[1:].month])


@feature("opex_next_week", ["MAIN"], "目标期内是否有月度期权到期日（每月第三个周五）")
def _(p):
    return _event_in_window(p["MAIN"].index, _opex_days())


@feature("month_end_next_week", ["MAIN"], "目标期内是否包含月末最后一个交易日")
def _(p):
    return _event_in_window(p["MAIN"].index, _month_end_days())


@feature("short_week_next", ["MAIN"], "目标日所在的那一周是否因休市少于 5 个交易日")
def _(p):
    idx = p["MAIN"].index
    cal = calendar.rule_trading_days()
    n = pd.Series(1, index=cal).groupby(cal.to_period("W-FRI")).sum()
    ends = pd.DatetimeIndex(calendar.target_ends(idx))
    return pd.Series((n.reindex(ends.to_period("W-FRI")).to_numpy() < 5).astype(float), index=idx)


@feature("days_left", ["MAIN"], "目标期还剩几个交易日（周五预测下一整周 = 5，周四预测到周五 = 1）")
def _(p):
    idx = p["MAIN"].index
    return calendar.days_in_window(idx, calendar.target_ends(idx))


# —— 候选组 liquidity：美联储净流动性 = 总资产 − TGA − 隔夜逆回购（单位统一为百万美元）——
def _net_liquidity(p):
    return p["WALCL"] - p["WTREGEN"] - 1000 * p["RRPONTSYD"].fillna(0)


@feature("net_liq_chg_4w", ["WALCL", "WTREGEN", "RRPONTSYD"], "美联储净流动性 4 周对数变化")
def _(p):
    return np.log(_net_liquidity(p)).diff(20)


@feature("net_liq_chg_12w", ["WALCL", "WTREGEN", "RRPONTSYD"], "美联储净流动性 12 周对数变化")
def _(p):
    return np.log(_net_liquidity(p)).diff(60)
