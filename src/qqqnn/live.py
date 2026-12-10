"""每周预测存档与复盘：results/live/<周一日期>/

- prediction.json  预测时写入，之后**不可修改**（铁律）
- fan.json         扇面分位数与样本路径，同样不可修改
- review.json      该周结束后写入：实际结果、命中情况、偏差
- scenario.json    （仅限早于情景收束功能的周）按存档参数补算的情景；新周的情景直接在 fan.json 里
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from qqqnn.config import path
from qqqnn.data import calendar


class ArchiveExistsError(RuntimeError):
    pass


def week_dir(cfg: dict, monday: pd.Timestamp) -> Path:
    return path(cfg, "results") / "live" / str(pd.Timestamp(monday).date())


def list_weeks(cfg: dict) -> list[pd.Timestamp]:
    d = path(cfg, "results") / "live"
    return sorted(pd.Timestamp(p.name) for p in d.iterdir() if (p / "prediction.json").exists())


def exists(cfg: dict, monday: pd.Timestamp) -> bool:
    return (week_dir(cfg, monday) / "prediction.json").exists()


def save_prediction(cfg: dict, monday: pd.Timestamp, prediction: dict, fan: dict) -> Path:
    d = week_dir(cfg, monday)
    if (d / "prediction.json").exists():
        raise ArchiveExistsError(f"{d.name} 的预测已存档，按规则不可覆盖")
    d.mkdir(parents=True, exist_ok=True)
    (d / "fan.json").write_text(json.dumps(fan), encoding="utf-8")
    (d / "prediction.json").write_text(json.dumps(prediction, ensure_ascii=False, indent=2), encoding="utf-8")
    return d


def save_scenario(cfg: dict, monday: pd.Timestamp, scenario: dict) -> Path:
    f = week_dir(cfg, monday) / "scenario.json"
    if f.exists():
        raise ArchiveExistsError(f"{f} 已存在，不可覆盖")
    f.write_text(json.dumps(scenario), encoding="utf-8")
    return f


def week_scenario(cfg: dict, monday: pd.Timestamp, fan: dict | None = None) -> dict | None:
    """一周的情景收束结果：优先取 fan.json 里的，其次取补算的 scenario.json。"""
    if fan is None:
        f = week_dir(cfg, monday) / "fan.json"
        fan = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if fan.get("scenarios"):
        return fan["scenarios"]
    f = week_dir(cfg, monday) / "scenario.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def load_week(cfg: dict, monday: pd.Timestamp) -> dict:
    d = week_dir(cfg, monday)
    out = {}
    for name in ("prediction", "fan", "review"):
        f = d / f"{name}.json"
        out[name] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    return out


def intraday_coverage(fan: dict, bars: pd.DataFrame) -> dict:
    """实际 5 分钟收盘价落在各扇面带里的比例（只统计已经发生的 K 线）。"""
    times = pd.to_datetime(fan["times"])
    actual = bars["Close"].reindex(times).dropna()
    if actual.empty:
        return {"n": 0}
    q = {k: pd.Series(v, index=times).loc[actual.index] for k, v in fan["quantiles"].items()}
    in80 = ((actual >= q["0.10"]) & (actual <= q["0.90"])).mean()
    in50 = ((actual >= q["0.25"]) & (actual <= q["0.75"])).mean()
    # 每根 K 线处于扇面的哪个分位（用于看偏向哪一侧）
    last = actual.iloc[-1]
    return {"n": int(len(actual)), "in80": float(in80), "in50": float(in50),
            "last_time": str(actual.index[-1]), "last_close": float(last),
            "last_vs_median": float(last / q["0.50"].iloc[-1] - 1)}


def review_week(cfg: dict, monday: pd.Timestamp, daily_adj: pd.Series, anchors: pd.DatetimeIndex,
                bars: pd.DataFrame | None) -> dict | None:
    """若该周已结束且尚未复盘，则写入 review.json 并返回；否则返回 None。"""
    d = week_dir(cfg, monday)
    if (d / "review.json").exists() or not (d / "prediction.json").exists():
        return None
    end = [a for a in anchors if monday <= a <= monday + pd.Timedelta(days=6)]
    if not end or end[0] != calendar.trading_days_of_week(monday)[-1]:
        return None  # 这一周还没结束，或数据还没更新到该周最后一个交易日
    w = load_week(cfg, monday)
    p = w["prediction"]
    cutoff, last = pd.Timestamp(p["cutoff"]), end[0]
    ret = float(daily_adj.loc[last] / daily_adj.loc[cutoff] - 1)
    lr = np.log(daily_adj / daily_adj.shift(1))
    vol = float(np.sqrt((lr[(lr.index > cutoff) & (lr.index <= last)] ** 2).sum()))
    log_ret = float(np.log1p(ret))
    review = {
        "week": str(monday.date()), "actual_return": ret, "actual_up": ret > 0,
        "actual_vol": vol, "actual_crash": ret < cfg["targets"]["crash_threshold"],
        "brier_up": (p["p_up"] - float(ret > 0)) ** 2,
        "log_vol_error": float(np.log(vol) - np.log(p["vol"])),
        "in_weekly_80": p["weekly_band80"][0] <= log_ret <= p["weekly_band80"][1],
        "actual_log_return": log_ret,
    }
    sc = week_scenario(cfg, monday, w["fan"])
    if sc is not None:
        m = sc[sc["main"]]
        close = p["S0"] * (1 + ret)
        review.update(scenario_main=sc["main"], scenario_hit=(sc["main"] == "up") == (ret > 0),
                      in_scenario_band=m["final_q25"] <= close <= m["final_q75"])
    if bars is not None:
        review["intraday"] = intraday_coverage(w["fan"], bars)
    (d / "review.json").write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")
    return review


def live_records(cfg: dict) -> pd.DataFrame:
    """已复盘的实盘周，用于继续 ACI 校准。"""
    rows = []
    for m in list_weeks(cfg):
        w = load_week(cfg, m)
        if w["review"]:
            rows.append({"anchor": pd.Timestamp(w["prediction"]["cutoff"]), "p_up": w["prediction"]["p_up"],
                         "vol": w["prediction"]["vol"], "actual": w["review"]["actual_log_return"]})
    return pd.DataFrame(rows).set_index("anchor") if rows else pd.DataFrame(columns=["p_up", "vol", "actual"])


def live_residuals(cfg: dict) -> pd.DataFrame:
    """已复盘实盘周的**未修正**模型偏差（隐变量 z 的输入），列 up/crash/vol，按周锚点排序。"""
    rows = []
    for m in list_weeks(cfg):
        w = load_week(cfg, m)
        if not w["review"]:
            continue
        p, r = w["prediction"], w["review"]
        raw = p.get("raw", p)  # 早期存档没有 raw 字段，当时也没有修正
        rows.append({"anchor": pd.Timestamp(p["cutoff"]),
                     "up": float(r["actual_up"]) - raw["p_up"],
                     "crash": float(r["actual_crash"]) - raw["p_crash"],
                     "vol": float(np.log(r["actual_vol"]) - np.log(raw["vol"]))})
    return pd.DataFrame(rows).set_index("anchor") if rows else pd.DataFrame(columns=["up", "crash", "vol"])
