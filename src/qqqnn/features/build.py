"""把原始数据组装成「每周五收盘时已知」的周度特征表和标签表。

防泄漏的关键在这里：
1. 日度面板以 QQQ 交易日为日历；Yahoo 序列按 lag_days 后移若干交易日。
2. FRED 序列先换算成「公布日期」= 观测日期 + lag_days，再按公布日期向后对齐（asof）。
3. 特征只在「已结束的周」的最后一个交易日取值；最新一个已结束的周就是预测行。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from qqqnn.data import calendar, store
from qqqnn.features import macro, market  # noqa: F401  导入即注册特征
from qqqnn.features.registry import FEATURES, Panel
from qqqnn.targets import make_targets


def load_panel(cfg: dict, cutoff: pd.Timestamp | None = None) -> Panel:
    """日度面板：名称 -> 以 QQQ 交易日为索引的序列（复权收盘价 / 宏观数值）。"""
    qqq = store.load(cfg, "yahoo", "QQQ")
    if qqq is None:
        raise RuntimeError("缺少 QQQ 日线，请先运行 `uv run qqq fetch`")
    days = qqq.index
    if cutoff is not None:
        days = days[days <= cutoff]
    panel: Panel = {}
    for ticker, opts in cfg["data"]["yahoo_daily"].items():
        df = store.load(cfg, "yahoo", ticker)
        if df is None:
            continue
        s = df["Adj Close"].reindex(days).ffill(limit=5)
        lag = (opts or {}).get("lag_days", 0)
        panel[ticker] = s.shift(lag) if lag else s
    for sid, opts in cfg["data"]["fred"].items():
        df = store.load(cfg, "fred", sid)
        if df is None:
            continue
        s = df["value"].copy()
        s.index = s.index + pd.Timedelta(days=(opts or {}).get("lag_days", 0))  # 公布日期
        s = s[~s.index.duplicated(keep="last")].sort_index()
        panel[sid] = s.reindex(days.union(s.index)).ffill().reindex(days)
    return panel


def enabled_features(cfg: dict, groups: list[str] | None = None) -> list[str]:
    """按组展开启用的特征名。groups 为空时用 configs/features.yaml 的 enabled_groups。"""
    f = cfg["features"]
    return [n for g in (groups or f["enabled_groups"]) for n in f["groups"][g]]


def build_daily_features(panel: Panel, names: list[str]) -> pd.DataFrame:
    cols = {}
    for n in names:
        f = FEATURES[n]
        missing = [d for d in f.deps if d not in panel]
        if missing:
            raise KeyError(f"特征 {n} 缺少数据：{missing}")
        cols[n] = f.func(panel)
    return pd.DataFrame(cols).replace([np.inf, -np.inf], np.nan)


@dataclass
class Dataset:
    X: pd.DataFrame          # 有标签的周（训练/回测用），索引为周锚点日期
    Y: pd.DataFrame          # 标签：y_up, y_ret, y_vol, y_crash, next_anchor
    X_pred: pd.DataFrame     # 预测行：最新一个已结束的周（标签未知）
    pred_anchor: pd.Timestamp
    anchors: pd.DatetimeIndex


def build_dataset(cfg: dict, now: datetime) -> Dataset:
    """按 now 时刻构建数据集。只使用 now 之前已经结束的周。"""
    panel = load_panel(cfg)
    days = panel["QQQ"].dropna().index
    anchors = calendar.complete_week_anchors(days, now)
    pred_anchor = anchors[-1]
    # 截断到预测锚点：之后的任何数据都不参与特征和标签
    panel = {k: v[v.index <= pred_anchor] for k, v in panel.items()}
    daily = build_daily_features(panel, enabled_features(cfg))
    X_all = daily.reindex(anchors)
    X_all = X_all[X_all.index >= pd.Timestamp(cfg["sample_start"])]
    Y = make_targets(panel["QQQ"], anchors, cfg["targets"]["crash_threshold"])
    has_y = Y.index.intersection(X_all.index)
    X = X_all.loc[has_y]
    ok = X.isna().mean(axis=1) <= 0.3  # 缺失超过 30% 的周丢弃
    return Dataset(
        X=X[ok], Y=Y.loc[X[ok].index], X_pred=X_all.loc[[pred_anchor]],
        pred_anchor=pred_anchor, anchors=anchors,
    )
