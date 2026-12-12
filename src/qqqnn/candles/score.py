"""逐根 K 线评分。每周一个值，所有对照与模型用同一批有效 K 线。"""

from __future__ import annotations

import numpy as np

from qqqnn.v2.inference import hac

from .model import Panel

# 指标 → (模型值, 对照值, 方向)。方向 +1 表示越大越好。
CHECKS = {
    "涨跌颜色": ("color", "color_up", 1),
    "收盘路径": ("close", "close_flat", -1),
    "振幅": ("range", "range_base", -1),
    "成交量": ("volume", "volume_base", -1),
}


def target(panel: Panel, day: int, days: int) -> slice:
    return slice(int(panel.end[day]), int(panel.end[day + days]))


def references(panel: Panel, day: int, days: int) -> dict[str, np.ndarray]:
    """截止日能算出的对照：平线、过去 20 日同时段平均的振幅与成交量、复制上周 K 线。"""
    part = target(panel, day, days)
    slot = panel.slot[part]
    spot = panel.close[0, panel.end[day] - 1]
    copy = np.zeros((len(slot), 5))
    copy[:, 4] = panel.volume_base[0, day][slot]
    for i, (d, s) in enumerate(zip(panel.day[part], slot, strict=True)):
        source = np.flatnonzero((panel.day == d - days) & (panel.slot == s))
        if len(source) and panel.ok[0, source[0]]:
            copy[i] = panel.logs[0, source[0]]
    close = np.cumsum(copy[:, 0] + copy[:, 1])
    o = close - copy[:, 1]
    top, bottom = np.maximum(o, close) + copy[:, 2], np.minimum(o, close) - copy[:, 3]
    o, h, lo, c = (spot * np.exp(x) for x in (o, top, bottom, close))
    return dict(
        spot=spot,
        range=panel.range_base[0, day][slot],
        volume=panel.volume_base[0, day][slot],
        copy=dict(Open=o, High=h, Low=lo, Close=c, Volume=np.exp(copy[:, 4])),
    )


def measure(candles: dict, actual: np.ndarray, ok: np.ndarray, ref: dict) -> dict | None:
    """actual 为 [5, 根数] 的开高低收量。尚未走完的 K 线由 ok 排除。没有可比 K 线时返回 None。"""
    if not ok.any():
        return None
    p = {k: np.asarray(candles[k], float) for k in ("Open", "High", "Low", "Close", "Volume")}
    if any(len(v) != actual.shape[1] for v in p.values()):
        raise ValueError("预测与实际的 K 线根数不同")
    o, h, lo, c, v = actual[:, ok]
    q = {k: x[ok] for k, x in p.items()}
    moved = c != o
    path, real = np.log(q["Close"] / ref["spot"]), np.log(c / ref["spot"])
    spread = np.log(np.log(h / lo).clip(1e-5))
    guess = np.log(np.log(q["High"] / q["Low"]).clip(1e-5))
    corr = np.corrcoef(path, real)[0, 1] if len(real) > 2 and path.std() > 0 and real.std() > 0 else np.nan
    out = dict(
        bars=int(ok.sum()),
        color=float(((q["Close"] > q["Open"]) == (c > o))[moved].mean()) if moved.any() else None,
        color_up=float((c > o)[moved].mean()) if moved.any() else None,
        close=float(np.abs(path - real).mean()),
        close_flat=float(np.abs(real).mean()),
        range=float(np.abs(guess - spread).mean()),
        range_base=float(np.abs(ref["range"][ok] - spread).mean()),
        volume=float(np.abs(np.log(q["Volume"]) - np.log(v)).mean()),
        volume_base=float(np.abs(ref["volume"][ok] - np.log(v)).mean()),
        path_corr=None if np.isnan(corr) else float(corr),
        end_sign=bool(path[-1] > 0) == bool(real[-1] > 0),
        end_up=bool(path[-1] > 0),
        end_up_real=bool(real[-1] > 0),
    )
    if "band80" in candles:
        low, high = np.asarray(candles["band80"])[:, ok]
        out["cover80"] = float(((low <= c) & (c <= high)).mean())
    return out


def summarize(rows: list[dict], lags: int) -> dict:
    """周等权平均，HAC 95% 区间。下界大于 0 才算「有效」。"""
    checks = {}
    for name, (key, base, sign) in CHECKS.items():
        gain = np.array([sign * (r[key] - r[base]) for r in rows])
        half = 1.959964 * float(np.sqrt(hac(gain, lags)[0, 0]))
        checks[name] = dict(
            model=float(np.mean([r[key] for r in rows])),
            base=float(np.mean([r[base] for r in rows])),
            gain=float(gain.mean()),
            ci95=[float(gain.mean() - half), float(gain.mean() + half)],
            better_weeks=int((gain > 0).sum()),
            passed=bool(gain.mean() - half > 0),
        )
    corr = [r["path_corr"] for r in rows if r["path_corr"] is not None]
    cover = [r["cover80"] for r in rows if "cover80" in r]
    return dict(
        weeks=len(rows),
        bars=sum(r["bars"] for r in rows),
        checks=checks,
        path_corr=float(np.mean(corr)) if corr else None,
        end_direction=float(np.mean([r["end_sign"] for r in rows])),
        end_up=float(np.mean([r["end_up"] for r in rows])),
        end_up_real=float(np.mean([r["end_up_real"] for r in rows])),
        cover80=float(np.mean(cover)) if cover else None,
    )
