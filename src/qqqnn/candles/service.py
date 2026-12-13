"""预测、复盘与页面读取。存档只写一次；第一根 K 线之后生成的一律算事后补算。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from qqqnn.config import ROOT
from qqqnn.data import calendar
from qqqnn.v2.contracts import config as v2_config
from qqqnn.v2.contracts import guard, write_once

from . import decode, job
from . import model as net
from .data import panel, settings
from .score import measure, references, summarize, target

NAMES = dict(candlenet="CandleNet", kronos="Kronos 原版", kronos_tuned="Kronos 微调", copy="复制上周（对照）")


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf8"))


def week(cutoff: str) -> dict:
    found = [a for a in job.anchors(cutoff, "2030-12-31") if a["cutoff"] == cutoff]
    if not found:
        raise ValueError("截止日必须是某周的最后一个交易日")
    return found[0]


def at(view: net.Panel, cutoff: str) -> int:
    return int(np.flatnonzero(view.date == net.day_number(cutoff))[0])


def archive(record: dict, now: pd.Timestamp | None = None) -> Path:
    """核对网格后写入 live 或 backfill。时间由本机美东时钟决定，不接受调用方指定类别。"""
    now = now or pd.Timestamp(calendar.now_ny())
    times = pd.DatetimeIndex(record["times"])
    c = record["candles"]
    o, h, lo, close, v = (np.asarray(c[k], float) for k in ("Open", "High", "Low", "Close", "Volume"))
    if any(len(x) != len(times) for x in (o, h, lo, close, v)) or not np.isfinite([o, h, lo, close, v]).all():
        raise ValueError("预测 K 线与交易时段不匹配")
    slack = 1e-9 * close
    if (h + slack < np.maximum(o, close)).any() or (lo - slack > np.minimum(o, close)).any() or lo.min() <= 0:
        raise ValueError("预测 K 线的高低价不包住开收价")
    kind = "live" if now < times[0] else "backfill"
    path = job.folder() / kind / record["cutoff"] / f"{record['model']}.json"
    other = job.folder() / ("backfill" if kind == "live" else "live") / record["cutoff"] / path.name
    if other.exists():
        raise FileExistsError(f"该周已有存档：{other.relative_to(ROOT)}")
    write_once(path, record | dict(kind=kind, created_at=now.isoformat(timespec="seconds")))
    return path


def base_record(view: net.Panel, w: dict, name: str, candles: dict) -> dict:
    d = at(view, w["cutoff"])
    times = np.asarray(view.raw["time"])[target(view, d, w["days"])]
    return dict(
        w,
        model=name,
        symbol=str(view.raw["symbols"][0]),
        spot=float(view.close[0, view.end[d] - 1]),
        times=[str(t) for t in pd.to_datetime(times, unit="s")],
        candles=candles,
    )


def latest_model(cutoff: str) -> Path:
    found = [p for p in (job.folder() / "models").glob("*.json") if p.stem <= cutoff]
    if not found:
        raise ValueError("没有训练截止日不晚于该周的 CandleNet 权重")
    return max(found)


def predict(cutoff: str) -> Path:
    """用已导入的权重在 CPU 上生成下周 K 线。不训练、不联网。"""
    w = week(cutoff)
    source = latest_model(cutoff)
    meta, data = read(source), source.with_suffix(".npz").read_bytes()
    cfg = meta["config"]
    now = settings()
    shared = ("start", "bar_minutes", "context_bars", "horizon_days", "slot_lookback_days", "model", "decode")
    if meta["code_hash"] != job.code_hash() or any(cfg[k] != now[k] for k in shared):
        raise ValueError("模型包与当前代码或配置不符")
    if hashlib.sha256(data).hexdigest() != meta["weights_sha256"]:
        raise ValueError("权重校验码不符")
    view = net.Panel(panel(cutoff, cfg, assets=False), cfg)
    d = at(view, cutoff)
    parts = net.rollout(job.load_weights(data, cfg), view, 0, d, w["days"], cfg["decode"]["samples"], cfg["decode"]["seed"])
    part = target(view, d, w["days"])
    record = base_record(view, w, "candlenet", {})
    bars = decode.rebuild(parts, record["spot"], view.sigma[0, d], view.volume_base[0, d][view.slot[part]], cfg["model"]["wick_eps"])
    record["candles"] = decode.choose(bars)
    record["trained_to"] = meta["train_end"]
    record["weights_sha256"] = meta["weights_sha256"]
    return archive(record)


def copy_week(cutoff: str) -> Path:
    """对照：把刚结束那周的 K 线形状原样接到最新收盘价上。"""
    w = week(cutoff)
    view = net.Panel(panel(cutoff, assets=False), settings())
    c = references(view, at(view, cutoff), w["days"])["copy"]
    return archive(base_record(view, w, "copy", {k: v.tolist() for k, v in c.items()}))


def import_kronos(source: Path) -> Path:
    result = read(source)
    job.find_job(result["job_sha256"])
    w = week(result["cutoff"])
    if result["model"] != "kronos" or result["days"] != w["days"]:
        raise ValueError("Kronos 结果与目标周不符")
    view = net.Panel(panel(w["cutoff"], assets=False), settings())
    record = base_record(view, w, "kronos", result["candles"])
    record.update(commit=result["commit"], revisions=result["revisions"])
    return archive(record)


def weeks() -> list[str]:
    return sorted({p.parent.name for k in ("live", "backfill") for p in (job.folder() / k).glob("*/*.json")}, reverse=True)


def forecasts(cutoff: str) -> dict[str, dict]:
    out = {}
    for kind in ("live", "backfill"):
        for name in NAMES:
            path = job.folder() / kind / cutoff / f"{name}.json"
            if path.is_file():
                out[name] = read(path)
    return out


def truth(record: dict, now: pd.Timestamp | None = None) -> dict:
    """某一目标周的实际 K 线与最简单的对照。同一周的所有模型共用，只需读一次行情。"""
    now = now or pd.Timestamp(calendar.now_ny())
    cfg = settings()
    times = pd.DatetimeIndex(record["times"])
    last = min(pd.Timestamp(record["target_end"]), now.normalize())
    days = calendar.rule_trading_days()
    last = max(days[days <= last][-1], pd.Timestamp(record["cutoff"]))
    actual = None
    for day in reversed(days[(days >= pd.Timestamp(record["cutoff"])) & (days <= last)]):
        try:  # 本地行情可能还没更新到今天：退到最近一个有数据的交易日
            raw = panel(day, cfg, assets=False)
        except ValueError:
            continue
        stamps = pd.to_datetime(np.asarray(raw["time"]), unit="s")
        actual = pd.DataFrame(raw["values"][0].T, index=stamps, columns=["Open", "High", "Low", "Close", "Volume"]).reindex(times)
        break
    if actual is None:
        raise ValueError("本地行情早于该预测的截止日")
    closed = times + pd.Timedelta(minutes=cfg["bar_minutes"]) <= now
    actual[~closed] = np.nan
    view = net.Panel(panel(record["cutoff"], cfg, assets=False), cfg)
    ref = references(view, at(view, record["cutoff"]), record["days"])
    return dict(actual=actual, ref=ref, times=record["times"], done=bool(closed.all()))


def against(record: dict, real: dict) -> dict | None:
    """一份存档对照实际行情的指标。还没有可比 K 线时返回 None。"""
    if not np.isclose(real["ref"]["spot"], record["spot"], rtol=1e-6) or record["times"] != real["times"]:
        raise ValueError("截止日收盘价或交易时段与存档不符，行情可能已修订")
    actual = real["actual"]
    return measure(record["candles"], actual.to_numpy().T, actual["Close"].notna().to_numpy(), real["ref"])


def compare(record: dict, now: pd.Timestamp | None = None) -> dict:
    """存档 + 本地行情 → 逐根对照表与已走完部分的指标。未收盘的 K 线不参与。"""
    real = truth(record, now)
    return dict(actual=real["actual"], metrics=against(record, real), done=real["done"])


def outline(record: dict) -> dict:
    """预测本身的几个关键数，都相对上周收盘价。"""
    c, spot = record["candles"], record["spot"]
    high, low = np.asarray(c["High"], float), np.asarray(c["Low"], float)
    return dict(
        end=c["Close"][-1], end_move=c["Close"][-1] / spot - 1,
        high=high.max(), high_move=high.max() / spot - 1, high_at=record["times"][int(high.argmax())],
        low=low.min(), low_move=low.min() / spot - 1, low_at=record["times"][int(low.argmin())],
        bar=float(np.mean(high / low - 1)),
    )


def stage(record: dict, now: pd.Timestamp | None = None) -> str:
    """目标周处在什么阶段：还没开盘、进行中、已走完。"""
    now = now or pd.Timestamp(calendar.now_ny())
    first, last = pd.Timestamp(record["times"][0]), pd.Timestamp(record["times"][-1])
    if now < first:
        return "未开盘"
    return "已走完" if now >= last + pd.Timedelta(minutes=settings()["bar_minutes"]) else "进行中"


def review(now: pd.Timestamp | None = None) -> list[str]:
    """给已走完的实盘周写复盘。补算周只展示，不写成绩。"""
    done = []
    for path in sorted((job.folder() / "live").glob("*/*.json")):
        out = job.folder() / "reviews" / path.parent.name / path.name
        if out.exists():
            continue
        result = compare(read(path), now)
        m = result["metrics"]
        if result["done"] and m and m["bars"] == int(result["actual"]["Close"].notna().sum()) and result["actual"]["Close"].notna().iloc[-1]:
            write_once(out, m)
            done.append(f"{path.parent.name} {path.stem}")
    return done


def development(checksum: str) -> dict:
    """给导入的开发期结果评分。目标周触及保留集时直接拒绝。"""
    detail = job.find_job(checksum)
    cfg = detail["config"]
    root = job.folder() / "dev" / checksum[:16]
    results = [read(root / f"{t['name']}.json") for t in detail["tasks"] if t["anchors"]]
    records = [w for r in results for w in r["weeks"]]
    for w in records:
        guard(w["target_end"], v2_config())
    view = net.Panel(panel(records[-1]["target_end"], cfg, assets=False), cfg)
    rows, copies = [], []
    for w in records:
        d = at(view, w["cutoff"])
        part = target(view, d, w["days"])
        ref = references(view, d, w["days"])
        truth, ok = view.raw["values"][0][:, part], view.ok[0, part]
        rows.append(measure(w["candles"], truth, ok, ref) | dict(week=w["target_end"]))
        copies.append(measure(ref["copy"], truth, ok, ref) | dict(week=w["target_end"]))
    lags = cfg["score"]["hac_lags"]
    years = sorted({r["week"][:4] for r in rows})
    return dict(
        job_sha256=checksum,
        period=[rows[0]["week"], rows[-1]["week"]],
        candlenet=summarize(rows, lags),
        copy_last_week=summarize(copies, lags),
        years={y: summarize([r for r in rows if r["week"].startswith(y)], lags) for y in years},
        training={r["task"]: dict(epochs=r["info"]["epochs"], windows=r["info"]["windows"], seconds=r["seconds"]) for r in results},
    )
