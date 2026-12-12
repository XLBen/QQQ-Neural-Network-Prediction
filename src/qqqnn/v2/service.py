"""只读视图、独立任务与影子预测。所有输出均隔离在 results/v2。"""

import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from qqqnn.config import CONFIG_DIR, ROOT, load_config
from qqqnn.data import calendar

from .contracts import config, digest, guard, require_training, results, validate, write_once
from .evaluation import compare, score
from .paths import adaptive, band_inputs, feedback_row, simulate, summary
from .snapshot import asof, features, samples, schedule, sessions
from .tail import pot
from .training import fit, predict_variance


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def status():
    root = results() / "v2"
    cfg = config()
    raw = ROOT / load_config()["paths"]["data_raw"]
    inputs = [
        raw / "intraday" / f"{cfg['symbol']}_5m.parquet",
        raw / "yahoo" / f"{cfg['symbol']}.parquet",
    ]
    return dict(
        symbol=cfg["symbol"],
        training=cfg["training_enabled"],
        release=False,
        holdout=cfg["holdout"],
        files={p.name: p.is_file() for p in inputs},
        bundles=len(list(root.glob("bundles/*/*.json"))),
        event_vintages=(CONFIG_DIR / "events" / "v2_announcements.csv").is_file(),
        forecasts=len(list(root.glob("shadow/*/*.json"))),
    )


def archive(category):
    names = {
        "实盘": "live/*/prediction.json",
        "回填": "backfill/*/prediction.json",
        "影子": "v2/shadow/*/*.json",
        "验证": "v2/scores/*/*.json",
    }
    entries = []
    for path in sorted(results().glob(names[category]), reverse=True):
        try:
            if category in ("影子", "验证") and path.parent.name >= config()["holdout"]:
                continue
            record = read(path)
            if not isinstance(record, dict):
                raise ValueError("存档格式")
            if category in ("影子", "验证"):
                guard(record["target_end"], config())
            if category == "验证" and (
                record.get("scorer_version") != 4
                or record.get("feature_hash") != _version()
                or record.get("config_hash") != digest(config())
            ):
                continue
            if category == "影子":
                if record.get("aci", {}).get("band") is not None:
                    data = record["band_inputs"]
                    radius = record["aci"]["band"] * np.array(data["width"])
                    record["envelope"] = [
                        (record["spot"] * np.exp(np.array(data["mid"]) + sign * radius)).tolist()
                        for sign in (-1, 1)
                    ]
                record["prices"] = (record["spot"] * np.exp(record["log_quantiles"])).tolist()
            entries.append(record)
            if category == "验证":
                entries.extend(record.get("references", []))
        except (ValueError, OSError, KeyError, PermissionError):
            entries.append(dict(error=f"{path.name} 不可读或被锁定"))
    return entries


def revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "source-" + _version()


def notebooks():
    current = _version()
    found = []
    for f in sorted((results() / "v2" / "kaggle").glob("*/*.ipynb")):
        try:
            manifest = read(f.parent / "manifest.json")
            if manifest["meta"]["feature_hash"] != current or manifest["meta"][
                "config_hash"
            ] != digest(config()):
                continue
            found.append(
                dict(
                    name=f.name,
                    path=f,
                    count=len(manifest["tasks"]),
                    weeks=manifest["weeks"],
                    audit=manifest["audit"],
                )
            )
        except (OSError, ValueError, KeyError):
            continue
    return found


def _version():
    files = sorted(Path(__file__).parent.glob("*.py"))
    return digest(
        [hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest() for p in files]
    )


def _calendar_hash():
    return digest(
        [p.read_text(encoding="utf8") for p in sorted((CONFIG_DIR / "events").glob("*.csv"))]
    )


def _day(s, cfg):
    date = pd.Timestamp(s)
    if pd.isna(date) or date.strftime("%Y-%m-%d") != s:
        raise ValueError("使用 YYYY-MM-DD")
    guard(date, cfg)
    return date


def _events(date):
    # 没有公告历史的日历不可参与事件匹配，禁止把事后整理的日期当作已知。
    path = CONFIG_DIR / "events" / "v2_announcements.csv"
    if not path.is_file():
        return {}
    rows = asof(pd.read_csv(path), date + pd.Timedelta(hours=16, minutes=15))
    rows = rows[rows.active == 1]
    return {
        pd.Timestamp(day): "+".join(sorted(set(g.symbol))) for day, g in rows.groupby("event_at")
    }


def _snapshot(date, cfg, *, fetch_missing=False):
    from .repair import overlay

    raw = ROOT / load_config()["paths"]["data_raw"]

    def load(p):
        guard(date, cfg)
        # Parquet 下推，避免读取截止日之后的行情。
        import pyarrow.parquet as pq

        metadata = pq.read_schema(p).pandas_metadata
        if (
            not metadata
            or not metadata["index_columns"]
            or not isinstance(metadata["index_columns"][0], str)
        ):
            raise ValueError("需要带时间索引的 Parquet")
        frame = pd.read_parquet(
            p, filters=[(metadata["index_columns"][0], "<", date + pd.Timedelta(days=1))]
        )
        return frame[frame.index.normalize() <= date].sort_index()

    daily = load(raw / "yahoo" / f"{cfg['symbol']}.parquet")
    bars = load(raw / "intraday" / f"{cfg['symbol']}_5m.parquet")
    bars = overlay(bars, daily.index, cfg, fetch_missing)
    days = sessions(daily, bars, cfg["start"], date, cfg)
    events = _events(date)
    days = [replace(d, event=events.get(d.date, "")) for d in days]
    return days, float(daily.at[date, "Close"])


def _hash(days):
    h = hashlib.sha256()
    for d in days:
        h.update(d.date.isoformat().encode())
        h.update(digest([d.issue, d.halted, d.reviewed, d.missing]).encode())
        h.update(d.steps.tobytes())
    return h.hexdigest()


def train(day, variant):
    cfg = config()
    require_training(cfg)
    date = _day(day, cfg)
    if variant not in ("B1", "M1", "M2") or schedule(date)[0].to_period("W-FRI") == date.to_period(
        "W-FRI"
    ):
        raise ValueError("请使用整周锚点与已登记候选")
    target = results() / "v2" / "bundles" / day / f"{variant}.json"
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    lock = target.with_suffix(".lock")
    with lock.open("x"):
        pass
    try:
        days, _ = _snapshot(date, cfg)
        model = fit(samples(days, cfg), date, cfg, variant)
        sha = revision()
        meta = dict(
            schema=2,
            model_id=variant,
            cutoff=day,
            train_end=model["train_end"],
            config_hash=digest(cfg),
            feature_hash=_version(),
            data_hash=_hash(days),
            git_sha=sha,
            seed=cfg["seed"],
            calendar_version=_calendar_hash(),
        )
        validate(meta, cfg)
        write_once(target, dict(meta=meta, model=model))
    finally:
        lock.unlink(missing_ok=True)


def predict(day, anchor, variant):
    cfg = config()
    date, origin = _day(day, cfg), _day(anchor, cfg)
    future = schedule(date)
    guard(future[-1], cfg)
    if (
        variant not in ("B1", "M1", "M2")
        or origin > date
        or schedule(origin)[-1] != future[-1]
        or origin.to_period("W-FRI") == future[0].to_period("W-FRI")
    ):
        raise ValueError("请选择本周对应的整周模型包")
    root = results() / "v2"
    file = root / "bundles" / anchor / f"{variant}.json"
    if not file.is_file():
        raise ValueError("无对应 v2 模型包，不执行自动训练")
    bundle = read(file)
    meta = bundle["meta"]
    validate(meta, cfg)
    if (
        meta["cutoff"] != anchor
        or meta["model_id"] != variant
        or meta["feature_hash"] != _version()
        or meta["calendar_version"] != _calendar_hash()
        or bundle["model"]["variant"] != variant
    ):
        raise ValueError("模型包不匹配")
    days, spot = _snapshot(date, cfg)
    if _hash([d for d in days if d.date <= origin]) != meta["data_hash"]:
        raise ValueError("训练期数据已经修订")
    row = features(days, future, cfg)
    v = float(predict_variance(bundle["model"], pd.DataFrame([row]))[0])
    records = []
    for path in sorted((root / "scores").glob(f"*/{variant}.json")):
        if path.parent.name >= day:
            continue
        archived = read(path)
        if (
            archived.get("scorer_version") == 4
            and archived.get("config_hash") == meta["config_hash"]
            and archived.get("feature_hash") == meta["feature_hash"]
        ):
            records.append(archived["calibration_record"])
    state = adaptive(
        records, date + pd.Timedelta(hours=16, minutes=15), len(future), row["week_end"], cfg
    )
    scale, mode, n = state["scale"], state["mode"], state["count"]
    grid, slots, info = simulate(days, future, v, cfg, events=_events(date), scale=scale)
    values = summary(grid, slots, spot, cfg)
    raw_radius = float(np.quantile(abs(grid[:, -1] - info["center"]), cfg["coverage"]) / scale)
    record = dict(
        **values,
        **info,
        meta=meta,
        forecast_id=f"{day}-{variant}",
        cutoff=day,
        model_id=variant,
        target_end=str(future[-1].date()),
        h=len(future),
        week_end=row["week_end"],
        variance=v,
        scale=scale,
        calibration=mode,
        count=n,
        raw_radius=raw_radius,
        evt=pot(records, date + pd.Timedelta(hours=16, minutes=15), v, info["center"], cfg)
        if row["week_end"]
        else None,
        aci=state,
        band_inputs=band_inputs(grid, slots, scale, info),
        snapshot_hash=_hash(days),
    )
    write_once(root / "shadow" / day / f"{variant}.json", record)


def make_truth(day, variant):
    """从影子预测对应的分钟收盘重建真值，严禁请求保留集。"""
    cfg = config()
    date = _day(day, cfg)
    future = schedule(date)
    guard(future[-1], cfg)
    if variant not in ("B1", "M1", "M2"):
        raise ValueError("未知模型")
    root = results() / "v2"
    pred = read(root / "shadow" / day / f"{variant}.json")
    history, _ = _snapshot(future[-1], cfg)
    if _hash(history[: -len(future)]) != pred["snapshot_hash"]:
        raise ValueError("历史快照已变更")
    block = history[-len(future) :]
    if any(d.issue for d in block):
        raise ValueError("目标期含隔离日，不构造真值")
    steps = np.concatenate([d.steps for d in block])
    offset = 0
    times = []
    slots = []
    observed = []
    for d in block:
        observed.extend(i not in d.halted for i in range(2, len(d.steps) - 1, 3))
        times.extend(str(t + pd.Timedelta(minutes=5)) for t in calendar.session_slots(d.date)[2::3])
        slots.extend(range(offset + 3, offset + len(d.steps), 3))
        offset += len(d.steps)
    values = np.cumsum(steps)
    truth = dict(
        cutoff=day,
        target_end=str(future[-1].date()),
        forecast_id=pred["forecast_id"],
        model_id=variant,
        times=times,
        available_at=str(future[-1] + pd.Timedelta(hours=16, minutes=15)),
        log_returns=values[slots].tolist(),
        observed=observed,
        realized_variance=sum(d.variance for d in block),
        truth_id=_hash(block),
        grid_min=float(values.min()),
        grid_max=float(values.max()),
    )
    write_once(root / "truth" / day / f"{variant}.json", truth)


def evaluate(path):
    cfg = config()
    truth = read(Path(path))
    day, variant = truth["cutoff"], truth["model_id"]
    _day(day, cfg)
    guard(truth["target_end"], cfg)
    if variant not in ("B1", "M1", "M2"):
        raise ValueError("未知模型")
    root = results() / "v2"
    pred = read(root / "shadow" / day / f"{variant}.json")
    validate(pred["meta"], cfg)
    if pred["forecast_id"] != f"{day}-{variant}" or pred["model_id"] != variant:
        raise ValueError("预测编号不匹配")
    if pred["meta"]["feature_hash"] != _version():
        raise ValueError("预测与评分代码版本不一致")
    record = score(pred, truth, cfg)
    record.update(
        config_hash=pred["meta"]["config_hash"], feature_hash=pred["meta"]["feature_hash"]
    )
    risk = pred.get("evt") or {}
    if risk.get("p_crash") is not None:
        record["evt_brier"] = (
            risk["p_crash"] - float(truth["log_returns"][-1] < np.log1p(cfg["crash"]))
        ) ** 2
    record["calibration_record"] = dict(
        **feedback_row(pred, truth),
        origin="oof",
        forecast_id=pred["forecast_id"],
        available_at=truth["available_at"],
        target_end=pred["target_end"],
        h=pred["h"],
        week_end=pred["week_end"],
        actual_log_return=truth["log_returns"][-1],
        center=pred["center"],
        raw_radius=pred["raw_radius"],
    )
    missed = record["calibration_record"]["path_miss"]
    record["band_covered"] = None if missed is None else not missed
    if pred["week_end"]:
        # O 的事后方差只在评分函数内部出现，绝不返回给预测服务。
        history, _ = _snapshot(pd.Timestamp(day), cfg)
        if _hash(history) != pred["snapshot_hash"]:
            raise ValueError("评分快照已变更")
        record["references"] = references(history, pred, truth, cfg)
    write_once(root / "scores" / day / f"{variant}.json", record)


def references(history, pred, truth, cfg):
    future = schedule(pd.Timestamp(pred["cutoff"]))
    out = []
    target_v = float(truth["realized_variance"])
    if not np.isfinite(target_v) or target_v <= 0:
        raise ValueError("理想参照需要有效的已实现方差")
    for name, v in [
        ("B0", np.mean([d.variance for d in history if not d.issue]) * len(future)),
        ("O", target_v),
    ]:
        grid, slots, info = simulate(
            history, future, v, cfg, events=_events(pd.Timestamp(pred["cutoff"])), flat=name == "B0"
        )
        reference = pred | summary(grid, slots, pred["spot"], cfg) | info | dict(model_id=name)
        out.append(score(reference, truth, cfg))
    return out


def report(rows, weekly):
    selected = {}
    truth_ids = {}
    for entry in rows:
        if entry["week_end"] != weekly:
            continue
        key = entry["target_end"], entry["model_id"], entry["forecast_id"][:10]
        if truth_ids.setdefault((key[0], key[2]), entry["truth_id"]) != entry["truth_id"]:
            raise ValueError("同组真值版本不一致")
        if key in selected and selected[key]["crps"] != entry["crps"]:
            raise ValueError("同周基准冲突，停止比较")
        selected[key] = entry
    metrics = [
        "target_end",
        "kernel",
        "evt_brier",
        "band_covered",
        "valid_points",
        "skipped_points",
        "model_id",
        "crps",
        "coverage80",
        "coverage50",
        "width80",
        "brier",
        "grid_brier",
        "range_crps",
    ]
    data = [{k: r.get(k) for k in metrics} for r in selected.values()]
    comparisons = {}
    if weekly and selected:
        for name in ("M1", "M2"):
            comparisons[name] = compare(list(selected.values()), config(), name)
    return dict(rows=data, comparisons=comparisons)
