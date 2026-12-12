"""把原始数据组装成「每周五收盘时已知」的周度特征表和标签表。

防泄漏的关键在这里：
1. 日度面板以目标资产（configs/base.yaml 的 target.symbol，下称 MAIN）的交易日为日历；Yahoo 序列按 lag_days 后移若干交易日。
2. FRED 序列先换算成「公布日期」= 观测日期 + lag_days，再按公布日期向后对齐（asof）。
3. 特征只在「已结束的周」的最后一个交易日取值；最新一个已结束的周就是预测行。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from qqqnn.data import calendar, store
from qqqnn.features import macro, market, mining  # noqa: F401  导入即注册特征（mining：自动挖出的因子）
from qqqnn.features.registry import FEATURES, Panel
from qqqnn.targets import make_targets, make_targets_daily


def load_panel(cfg: dict, cutoff: pd.Timestamp | None = None) -> Panel:
    """日度面板：名称 -> 以目标资产交易日为索引的序列（复权收盘价 / 宏观数值）。

    目标资产另有两组别名：MAIN*（永远是目标资产）和 TARGET*（多资产联合训练时换成各资产）。
    """
    sym = cfg["target"]["symbol"]
    main = store.load(cfg, "yahoo", sym)
    if main is None:
        raise RuntimeError(f"缺少 {sym} 日线，请先运行 `uv run qqq fetch`")
    days = main.index
    if cutoff is not None:
        days = days[days <= cutoff]
    panel: Panel = {}
    for ticker, opts in cfg["data"]["yahoo_daily"].items():
        df = store.load(cfg, "yahoo", ticker)
        if df is None:
            continue
        opts = opts or {}
        if opts.get("lag_calendar_days"):  # 7×24 交易：按自然日后移成「已知日期」，再向后对齐到交易日
            panel[ticker] = _asof(df["Adj Close"].dropna(), opts["lag_calendar_days"], days)
            continue
        lag = opts.get("lag_days", 0)
        s = df["Adj Close"].reindex(days).ffill(limit=5)
        panel[ticker] = s.shift(lag) if lag else s
        # 量价特征用的原始开高低收与成交量（键名 "SPY:Volume" 等），后移规则与收盘价相同
        for col in OHLCV:
            if col in df and df[col].fillna(0).gt(0).any():
                c = df[col].reindex(days)
                panel[f"{ticker}:{col}"] = c.shift(lag) if lag else c
    rv5 = intraday_rv(cfg, days)
    if rv5 is not None:
        panel[f"{sym}:RV5"] = rv5  # 当天收盘时已知，与收盘价同样不后移
    panel.update(target_alias(panel, sym, "MAIN"))    # 目标资产，永远不变
    panel.update(target_alias(panel, sym))            # 目标资产；多资产训练时替换
    for source in ("fred", "defillama"):
        for sid, opts in cfg["data"].get(source, {}).items():
            df = store.load(cfg, source, sid)
            if df is not None:
                panel[sid] = _asof(df["value"], (opts or {}).get("lag_days", 0), days)
    return panel


def _asof(s: pd.Series, lag_days: int, days: pd.DatetimeIndex) -> pd.Series:
    """观测日期 + lag_days（自然日）= 已知日期；每个交易日取当时最新的已知值。"""
    s = s.copy()
    s.index = s.index + pd.Timedelta(days=lag_days)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.reindex(days.union(s.index)).ffill().reindex(days)


OHLCV = ("Open", "High", "Low", "Close", "Volume")


def intraday_rv(cfg: dict, days: pd.DatetimeIndex) -> pd.Series | None:
    """目标资产每个交易日盘中的已实现方差：当天日内 K 线对数收益的平方和（不含隔夜跳空）。

    第一根 K 线用自己的开盘价算收益；K 线太少（< data.intraday.min_bars 根）的日子记为缺失。
    """
    from qqqnn.data.sources import load_intraday

    bars = load_intraday(cfg)
    if bars is None or bars.empty:
        return None
    day = bars.index.normalize()
    r = np.log(bars["Close"]).groupby(day).diff()
    first = r.isna()
    r[first] = np.log(bars["Close"] / bars["Open"])[first]
    g = (r**2).groupby(day)
    rv = g.sum().where(g.count() >= cfg["data"]["intraday"]["min_bars"])
    return rv.reindex(days)


def target_alias(panel: Panel, asset: str, prefix: str = "TARGET") -> Panel:
    """把 asset 的收盘价与开高低收量（及日内已实现方差）映射成 TARGET、TARGET:Open 等键（或 MAIN 前缀）。"""
    out = {prefix: panel[asset]}
    for col in (*OHLCV, "RV5"):
        if f"{asset}:{col}" in panel:
            out[f"{prefix}:{col}"] = panel[f"{asset}:{col}"]
    return out


def is_own(name: str) -> bool:
    """是否「目标资产自身」类特征（依赖 TARGET 或 TARGET:*）。"""
    return any(d == "TARGET" or d.startswith("TARGET:") for d in FEATURES[name].deps)


def enabled_features(cfg: dict, groups: list[str] | None = None) -> list[str]:
    """按组展开启用的特征名。groups 为空时用 configs/features.yaml 的 enabled_groups。"""
    f = cfg["features"]
    return [n for g in (groups or f["enabled_groups"])
            for n in (mining.mined_names() if g == "mined" else f["groups"][g])]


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
    X: pd.DataFrame          # 目标资产有标签的行（训练/回测用），索引为周锚点日期
    Y: pd.DataFrame          # 标签：y_up, y_ret, y_vol, y_crash, next_anchor
    X_pred: pd.DataFrame     # 预测行：最新一个已结束的周（标签未知）
    pred_anchor: pd.Timestamp
    anchors: pd.DatetimeIndex
    extra: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = field(default_factory=dict)  # 其他资产 (X, Y)


def sampling_mode(cfg: dict) -> str:
    return cfg.get("sampling", {}).get("mode", "weekly")


def build_dataset(cfg: dict, now: datetime, groups: list[str] | None = None, mode: str | None = None) -> Dataset:
    """按 now 时刻构建数据集。只使用 now 之前已经收盘的数据。groups 为空时用配置里启用的特征组。

    mode：daily（每个交易日一行，目标是自然周最后一个交易日）或 weekly（每周最后一个交易日一行）；默认按配置。
    """
    mode = mode or sampling_mode(cfg)
    panel = load_panel(cfg)
    days = panel["MAIN"].dropna().index
    if mode == "daily":
        anchors = calendar.complete_trading_days(days, now)
    else:
        anchors = calendar.complete_week_anchors(days, now)
    pred_anchor = anchors[-1]
    # 截断到预测锚点：之后的任何数据都不参与特征和标签
    panel = {k: v[v.index <= pred_anchor] for k, v in panel.items()}
    names = enabled_features(cfg, groups)
    daily = build_daily_features(panel, names)
    X, Y, X_all = _weekly(cfg, daily, panel["TARGET"], anchors, mode)
    # 其他资产：只重算「目标资产自身」类特征，其余全市场特征共用
    own = [n for n in names if is_own(n)]
    extra = {}
    for asset in cfg["multi_asset"]["assets"]:
        if asset not in panel or asset == cfg["target"]["symbol"]:
            continue
        pa = {k: v for k, v in panel.items() if not k.startswith("TARGET")}
        pa.update(target_alias(panel, asset))
        daily_a = daily.copy()
        daily_a[own] = build_daily_features(pa, own)
        Xa, Ya, _ = _weekly(cfg, daily_a, panel[asset], anchors, mode)
        extra[asset] = (Xa, Ya)
    return Dataset(X=X, Y=Y, X_pred=X_all.loc[[pred_anchor]], pred_anchor=pred_anchor,
                   anchors=anchors, extra=extra)


def _weekly(cfg: dict, daily: pd.DataFrame, close: pd.Series, anchors: pd.DatetimeIndex, mode: str = "weekly"):
    """日度特征 → 锚点（周末或每天）；返回 (有标签的 X, Y, 全部锚点的 X)。"""
    X_all = daily.reindex(anchors)
    X_all = X_all[X_all.index >= pd.Timestamp(cfg["sample_start"])]
    if mode == "daily":
        Y = make_targets_daily(close, anchors, calendar.target_ends(anchors), cfg["targets"]["crash_threshold"])
        Y = Y[Y["next_anchor"] <= anchors[-1]]  # 目标日还没收盘的行没有标签
    else:
        Y = make_targets(close, anchors, cfg["targets"]["crash_threshold"])
    X = X_all.loc[Y.index.intersection(X_all.index)]
    X = X[X.isna().mean(axis=1) <= cfg["sample_max_missing"]]  # 缺失太多的行丢弃
    return X, Y.loc[X.index], X_all
