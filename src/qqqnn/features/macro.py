"""宏观与政策类特征：利率、就业、政策不确定性。

这些序列在面板里已经按「公布日期」后移过（见 features/build.py），
这里只需要按交易日做只看过去的运算。
"""

from __future__ import annotations

import numpy as np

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
