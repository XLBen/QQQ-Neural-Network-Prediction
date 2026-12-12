"""标签：以每个周锚点为起点，下一周（到下一个锚点）的结果。"""

from __future__ import annotations

import numpy as np
import pandas as pd

PATH_DAYS = 5  # 逐日走向的天数：一周 5 个交易日
PATH_COLS = [f"y_up_h{k}" for k in range(1, PATH_DAYS + 1)]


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


def make_targets_daily(close: pd.Series, anchors: pd.DatetimeIndex, ends: pd.Series,
                       crash_threshold: float) -> pd.DataFrame:
    """每天一行：从锚点当天收盘到目标日（ends，自然周的最后一个交易日）收盘。

    与 make_targets 同样的列，外加 h（目标期的交易日数）与 week_end（锚点是否本周最后一个交易日，
    即「周五 → 下周五」的完整自然周，这些行互不重叠，用于和永远猜涨公平比较）。
    """
    close = close.dropna()
    lr = np.log(close / close.shift(1)).fillna(0.0)
    cum2 = (lr**2).cumsum()
    a = pd.DatetimeIndex(anchors)
    b = pd.DatetimeIndex(ends.reindex(a))
    ok = a.isin(close.index) & b.isin(close.index)
    a, b = a[ok], b[ok]
    r = close.loc[b].to_numpy() / close.loc[a].to_numpy() - 1
    vol = np.sqrt(np.clip(cum2.loc[b].to_numpy() - cum2.loc[a].to_numpy(), 0, None))
    pos = close.index
    h = pos.searchsorted(b) - pos.searchsorted(a)
    out = pd.DataFrame({"next_anchor": b, "y_ret": r, "y_up": (r > 0).astype(float), "y_vol": vol,
                        "y_crash": (r < crash_threshold).astype(float), "h": h.astype(float),
                        "week_end": (h >= 1) & (b.to_period("W-FRI") != a.to_period("W-FRI"))}, index=a)
    out["week_end"] = out["week_end"].astype(float)
    # 逐日走向：从锚点收盘到之后第 k 个交易日收盘是否上涨（k = 1..PATH_DAYS）。
    # 只标注目标期以内的日子（k ≤ h），之外留空：标签窗口仍止于 next_anchor，purge/embargo 不变。
    ia, ib = pos.searchsorted(a), pos.searchsorted(b)
    cv = close.to_numpy()
    for k in range(1, PATH_DAYS + 1):
        j = np.minimum(ia + k, len(cv) - 1)
        up = (cv[j] > cv[ia]).astype(float)
        out[f"y_up_h{k}"] = np.where(ia + k <= ib, up, np.nan)
    out.index.name = "anchor"
    return out[out["y_vol"] > 0]
