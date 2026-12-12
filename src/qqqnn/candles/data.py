"""5 分钟线 → 15 分钟线面板。所有资产共用同一张规则交易日历网格，未来的交易日以空行占位。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from qqqnn.config import CONFIG_DIR, load_config
from qqqnn.data import calendar, store

FIELDS = ("Open", "High", "Low", "Close", "Volume")


def settings() -> dict:
    return yaml.safe_load((CONFIG_DIR / "candles.yaml").read_text(encoding="utf8"))


def grid(start: str, end: pd.Timestamp, step: int) -> dict[str, np.ndarray]:
    """[start, end] 每个交易日的 K 线网格。只依赖提前公布的日历，所以可以延伸到预测周。"""
    days = calendar.rule_trading_days()
    days = days[(days >= pd.Timestamp(start)) & (days <= end)]
    early = calendar.early_closes()
    # 与 calendar.session_slots 相同的网格，但只读一次休市表（逐日调用要十几秒）。
    regular, short = (
        pd.to_timedelta(np.arange(calendar.OPEN_MIN, close, calendar.BAR_MIN * step), unit="min")
        for close in (calendar.CLOSE_MIN, calendar.EARLY_CLOSE_MIN)
    )
    slots = [d + (short if d in early else regular) for d in days]
    previous = np.r_[1, np.diff(days.to_numpy()).astype("timedelta64[D]").astype(int)]
    return dict(
        time=pd.DatetimeIndex([t for s in slots for t in s]).to_numpy("datetime64[s]").astype("int64"),
        day=np.repeat(np.arange(len(days)), [len(s) for s in slots]),
        slot=np.concatenate([np.arange(len(s)) for s in slots]),
        date=days.to_numpy("datetime64[D]").astype("int64"),
        weekday=days.day_of_week.to_numpy(),
        half=np.array([d in early for d in days]),
        gap=previous,
    )


def aggregate(bars: pd.DataFrame, times: np.ndarray, minutes: int) -> np.ndarray:
    """合成到给定网格，返回 [5, N]（开高低收量），没有成交的 K 线全为 NaN。"""
    starts = pd.DatetimeIndex(times.astype("datetime64[s]"))
    key = bars.index.floor(f"{minutes}min")
    g = bars.groupby(key)
    out = pd.DataFrame(
        dict(Open=g.Open.first(), High=g.High.max(), Low=g.Low.min(), Close=g.Close.last(), Volume=g.Volume.sum())
    ).reindex(starts)
    return out[list(FIELDS)].to_numpy(float, copy=True).T


def panel(cutoff: str | pd.Timestamp, cfg: dict | None = None, assets: bool = True) -> dict:
    """截止日及以前的行情 + 下一目标周的空行。截止日之后的价格在这里就被丢弃。"""
    cfg = cfg or settings()
    base = load_config()
    cutoff = pd.Timestamp(cutoff)
    if cutoff not in calendar.rule_trading_days():
        raise ValueError("截止日必须是交易日")
    end = calendar.target_ends(pd.DatetimeIndex([cutoff])).iloc[0]
    g = grid(cfg["start"], end, cfg["bar_minutes"] // calendar.BAR_MIN)
    limit = cutoff + pd.Timedelta(days=1)
    main = base["target"]["symbol"]
    symbols = [main, *(base["multi_asset"]["assets"] if assets else [])]
    values = []
    for sym in symbols:
        source = "intraday" if sym == main else "intraday_split"
        bars = store.load(base, source, f"{sym}_{base['data']['intraday']['interval']}")
        if bars is None:
            raise ValueError(f"缺少 {sym} 的 5 分钟行情")
        values.append(aggregate(bars[bars.index < limit], g["time"], cfg["bar_minutes"]))
        for day in cfg["neutral_gaps"].get(sym, []):
            at = int(np.searchsorted(g["time"], pd.Timestamp(day).to_datetime64().astype("datetime64[s]").astype("int64")))
            if at == 0:  # 数据从这一天之后才开始
                continue
            values[-1][:4, :at] *= values[-1][0, at] / values[-1][3, at - 1]
    values = np.stack(values)
    known = g["date"][g["day"]] <= cutoff.to_datetime64().astype("datetime64[D]").astype("int64")
    seen = np.isfinite(values[:, 3])
    for a, sym in enumerate(symbols):
        traded = np.bincount(g["day"][known], weights=seen[a, known]) > 0
        if not traded.all():
            lost = g["date"][np.flatnonzero(~traded)].astype("datetime64[D]")
            raise ValueError(f"{sym} 整日缺失：{lost[:5]}")
    return g | dict(symbols=np.array(symbols), values=values)
