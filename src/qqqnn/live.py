"""每天的预测存档与复盘：results/live/<预测日>/（预测日 = 用到哪一天收盘的数据）

每个交易日收盘后出一份预测，目标是「自然周的最后一个交易日」收盘（当天已是本周最后一个交易日就预测下一整周）。
- prediction.json  预测时写入，之后**不可修改**（铁律）
- fan.json         扇面分位数、情景、中线与典型走法，同样不可修改
- review.json      目标日收盘后写入：实际结果、命中情况、偏差
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from qqqnn.config import path


class ArchiveExistsError(RuntimeError):
    pass


def day_dir(cfg: dict, day: pd.Timestamp) -> Path:
    return path(cfg, "results") / "live" / str(pd.Timestamp(day).date())


def list_days(cfg: dict) -> list[pd.Timestamp]:
    """所有已存档的预测日，按时间先后。"""
    d = path(cfg, "results") / "live"
    if not d.exists():  # 全新克隆还没有任何存档（git 不保存空目录）
        return []
    return sorted(pd.Timestamp(p.name) for p in d.iterdir() if (p / "prediction.json").exists())


def exists(cfg: dict, day: pd.Timestamp) -> bool:
    return (day_dir(cfg, day) / "prediction.json").exists()


def save_prediction(cfg: dict, day: pd.Timestamp, prediction: dict, fan: dict) -> Path:
    d = day_dir(cfg, day)
    if (d / "prediction.json").exists():
        raise ArchiveExistsError(f"{d.name} 的预测已存档，按规则不可覆盖")
    d.mkdir(parents=True, exist_ok=True)
    (d / "fan.json").write_text(json.dumps(fan), encoding="utf-8")
    (d / "prediction.json").write_text(json.dumps(prediction, ensure_ascii=False, indent=2), encoding="utf-8")
    return d


def load_day(cfg: dict, day: pd.Timestamp) -> dict:
    d = day_dir(cfg, day)
    out = {}
    for name in ("prediction", "fan", "review"):
        f = d / f"{name}.json"
        out[name] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    return out


def same_target(cfg: dict, day: pd.Timestamp) -> list[pd.Timestamp]:
    """和 day 预测同一个目标日的所有预测日（同一个自然周里每天的预测），按时间先后。"""
    target = load_day(cfg, day)["prediction"]["target"]
    return [d for d in list_days(cfg) if load_day(cfg, d)["prediction"]["target"] == target]


# —— 事后补算：当时没跑的日子按当时的规则补出来，单独存放，不参与实盘复盘和成绩 ——

def backfill_dir(cfg: dict, day: pd.Timestamp) -> Path:
    return path(cfg, "results") / "backfill" / str(pd.Timestamp(day).date())


def backfill_exists(cfg: dict, day: pd.Timestamp) -> bool:
    return (backfill_dir(cfg, day) / "prediction.json").exists()


def save_backfill(cfg: dict, day: pd.Timestamp, prediction: dict, fan: dict) -> Path:
    """和实盘存档一样写一次、不覆盖。"""
    d = backfill_dir(cfg, day)
    if (d / "prediction.json").exists():
        raise ArchiveExistsError(f"{d.name} 的补算已存在，不覆盖")
    d.mkdir(parents=True, exist_ok=True)
    (d / "prediction.json").write_text(json.dumps(prediction, ensure_ascii=False, indent=2), encoding="utf-8")
    (d / "fan.json").write_text(json.dumps(fan, ensure_ascii=False), encoding="utf-8")
    return d


def backfill_same_target(cfg: dict, target: str) -> list[tuple[pd.Timestamp, dict]]:
    """目标日相同的补算预测：[(预测日, fan)]，按时间先后。"""
    root = path(cfg, "results") / "backfill"
    if not root.exists():
        return []
    out = []
    for d in sorted(root.iterdir()):
        f = d / "prediction.json"
        if f.exists() and json.loads(f.read_text(encoding="utf-8"))["target"] == target:
            out.append((pd.Timestamp(d.name), json.loads((d / "fan.json").read_text(encoding="utf-8"))))
    return out


def week_view(cfg: dict, day: pd.Timestamp) -> dict:
    """预测日所在的目标周（周一到最后一个交易日）：前端画整周用。

    times：整周每根 5 分钟 K 线的起始时间；days：每个交易日一项，已收盘的给实际涨跌（相对前一天收盘），
    还没到的给逐日预测的上涨概率（相对预测日收盘，没有逐日头的旧存档为 None）。
    """
    from qqqnn.data import calendar, store

    p = load_day(cfg, day)["prediction"]
    cutoff, target = pd.Timestamp(p["cutoff"]), pd.Timestamp(p["target"])
    week = calendar.trading_days_of_week(calendar.week_start(target))
    times = [t for d in week for t in calendar.session_slots(d)]
    daily = store.load(cfg, "yahoo", cfg["target"]["symbol"])
    close = daily["Adj Close"] if daily is not None else pd.Series(dtype=float)
    path_p = {pd.Timestamp(x["day"]): x["p_up"] for x in p.get("path") or []}
    days = []
    for d in week:
        if d <= cutoff:
            prev = close.loc[close.index < d]
            ret = float(close.loc[d] / prev.iloc[-1] - 1) if d in close.index and len(prev) else None
            days.append({"day": str(d.date()), "past": True, "actual_return": ret})
        else:
            days.append({"day": str(d.date()), "past": False, "p_up": path_p.get(d)})
    return {"times": [str(t) for t in times], "days": days}


def intraday_coverage(fan: dict, bars: pd.DataFrame) -> dict:
    """实际 5 分钟收盘价落在各扇面带里的比例（只统计已经发生的 K 线）。"""
    times = pd.to_datetime(fan["times"])
    actual = bars["Close"].reindex(times).dropna()
    if actual.empty:
        return {"n": 0}
    q = {k: pd.Series(v, index=times).loc[actual.index] for k, v in fan["quantiles"].items()}
    in80 = ((actual >= q["0.10"]) & (actual <= q["0.90"])).mean()
    in50 = ((actual >= q["0.25"]) & (actual <= q["0.75"])).mean()
    last = actual.iloc[-1]
    return {"n": int(len(actual)), "in80": float(in80), "in50": float(in50),
            "last_time": str(actual.index[-1]), "last_close": float(last),
            "last_vs_median": float(last / q["0.50"].iloc[-1] - 1)}


def review_day(cfg: dict, day: pd.Timestamp, daily_adj: pd.Series, bars: pd.DataFrame | None) -> dict | None:
    """目标日已收盘、数据已到且尚未复盘时，写入 review.json 并返回；否则返回 None。"""
    d = day_dir(cfg, day)
    if (d / "review.json").exists() or not (d / "prediction.json").exists():
        return None
    w = load_day(cfg, day)
    p = w["prediction"]
    cutoff, target = pd.Timestamp(p["cutoff"]), pd.Timestamp(p["target"])
    if target not in daily_adj.index:
        return None  # 目标日还没收盘，或数据还没更新到那一天
    ret = float(daily_adj.loc[target] / daily_adj.loc[cutoff] - 1)
    lr = np.log(daily_adj / daily_adj.shift(1))
    vol = float(np.sqrt((lr[(lr.index > cutoff) & (lr.index <= target)] ** 2).sum()))
    log_ret = float(np.log1p(ret))
    review = {
        "day": str(pd.Timestamp(day).date()), "target": p["target"], "actual_return": ret, "actual_up": ret > 0,
        "actual_vol": vol, "actual_crash": ret < cfg["targets"]["crash_threshold"],
        "brier_up": (p["p_up"] - float(ret > 0)) ** 2,
        "log_vol_error": float(np.log(vol) - np.log(p["vol"])),
        "in_band80": p["band80"][0] <= log_ret <= p["band80"][1],
        "actual_log_return": log_ret,
        "direction_hit": (p["p_up"] > 0.5) == (ret > 0),
    }
    sc = (w["fan"] or {}).get("scenarios")
    if sc is not None:
        m = sc[sc["main"]]
        close = p["S0"] * (1 + ret)
        review.update(scenario_main=sc["main"], in_scenario_band=m["final_q25"] <= close <= m["final_q75"])
    if bars is not None:
        review["intraday"] = intraday_coverage(w["fan"], bars)
    path_days = p.get("path") or []
    if path_days:  # 逐日走向：每个已收盘的日子是否猜对（相对预测日收盘）
        review["path"] = [{**x, "actual_up": bool(daily_adj.loc[pd.Timestamp(x["day"])] > daily_adj.loc[cutoff]),
                           "hit": bool((x["p_up"] > 0.5) == (daily_adj.loc[pd.Timestamp(x["day"])] > daily_adj.loc[cutoff]))}
                          for x in path_days if pd.Timestamp(x["day"]) in daily_adj.index]
    from qqqnn.review import live_postmortem

    pm = live_postmortem(p, review)
    if pm:
        review["postmortem"] = pm
    (d / "review.json").write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")
    return review


def week_reviews(cfg: dict) -> list[dict]:
    """已复盘的整周预测（周五收盘 → 下周五，h = 5），按时间先后：漂移报警用。"""
    out = []
    for day in list_days(cfg):
        w = load_day(cfg, day)
        if w["review"] and w["prediction"].get("h") == 5:
            out.append({"day": w["prediction"]["day"], "p_up": w["prediction"]["p_up"],
                        "actual_return": w["review"]["actual_return"]})
    return out


def live_records(cfg: dict) -> pd.DataFrame:
    """已复盘的实盘预测，用于继续 ACI 校准。"""
    rows = []
    for day in list_days(cfg):
        w = load_day(cfg, day)
        if w["review"]:
            rows.append({"anchor": pd.Timestamp(w["prediction"]["cutoff"]), "p_up": w["prediction"]["p_up"],
                         "vol": w["prediction"]["vol"], "actual": w["review"]["actual_log_return"]})
    return pd.DataFrame(rows).set_index("anchor") if rows else pd.DataFrame(columns=["p_up", "vol", "actual"])


def live_residuals(cfg: dict) -> pd.DataFrame:
    """已复盘实盘预测的**未修正**模型偏差（隐变量 z 的输入），列 up/crash/vol，按预测日排序。"""
    rows = []
    for day in list_days(cfg):
        w = load_day(cfg, day)
        if not w["review"]:
            continue
        p, r = w["prediction"], w["review"]
        raw = p["raw"]
        rows.append({"anchor": pd.Timestamp(p["cutoff"]),
                     "up": float(r["actual_up"]) - raw["p_up"],
                     "crash": float(r["actual_crash"]) - raw["p_crash"],
                     "vol": float(np.log(r["actual_vol"]) - np.log(raw["vol"]))})
    return pd.DataFrame(rows).set_index("anchor") if rows else pd.DataFrame(columns=["up", "crash", "vol"])


def live_table(cfg: dict) -> pd.DataFrame:
    """前端「往期记录」用：每天一行，预测与（如已复盘）实际结果。"""
    rows = []
    for day in list_days(cfg):
        w = load_day(cfg, day)
        p, r = w["prediction"], w["review"] or {}
        rows.append({"day": day, "target": pd.Timestamp(p["target"]), "h": p["h"], "p_up": p["p_up"],
                     "vol": p["vol"], "p_crash": p["p_crash"], "S0": p["S0"],
                     "band80": p["band80"], "final_q10": w["fan"]["final_close_quantiles"]["0.10"],
                     "final_q90": w["fan"]["final_close_quantiles"]["0.90"],
                     "actual_return": r.get("actual_return"), "direction_hit": r.get("direction_hit"),
                     "in_band80": r.get("in_band80"), "reviewed": bool(r)})
    return pd.DataFrame(rows)
