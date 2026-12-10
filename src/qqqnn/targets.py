"""标签：以每个周锚点为起点，下一周（到下一个锚点）的结果。"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_targets(close: pd.Series, anchors: pd.DatetimeIndex, crash_threshold: float) -> pd.DataFrame:
    """close 为复权收盘价（日度）。最后一个锚点没有下一周，因此不出现在结果里。

    y_ret   下周收益（简单收益）
    y_up    下周是否上涨
    y_vol   下周已实现波动率 = sqrt(下周各日对数收益平方和)
    y_crash 下周收益是否低于 crash_threshold
    """
    close = close.dropna()
    lr = np.log(close / close.shift(1))
    rows = []
    for a, b in zip(anchors[:-1], anchors[1:], strict=True):
        if a not in close.index or b not in close.index:
            continue  # 该资产此时还没上市或缺数据
        r = close.loc[b] / close.loc[a] - 1
        days = lr[(lr.index > a) & (lr.index <= b)]
        rows.append({
            "anchor": a,
            "next_anchor": b,
            "y_ret": r,
            "y_up": float(r > 0),
            "y_vol": float(np.sqrt((days**2).sum())),
            "y_crash": float(r < crash_threshold),
        })
    return pd.DataFrame(rows).set_index("anchor")
