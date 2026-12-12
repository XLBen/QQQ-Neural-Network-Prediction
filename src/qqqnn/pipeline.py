"""流程编排：唯一把各模块串起来的地方。CLI 和前端按钮都调用这里。

run_backtest  滚动前推回测 → 样本外预测（OOF）→ 评分卡 → experiments.csv
run_ablation  对照实验 A（市场+宏观）/ B（+政策代理）/ C（+隐变量 z）
run_daily     每天收盘后：拉数据 → 复盘 → （每周一次 train_bundle：回测 + 正式训练）→ 预测到本周最后一个交易日 → 扇面 → 存档
"""

from __future__ import annotations

import os
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from qqqnn import live
from qqqnn.config import path
from qqqnn.data import calendar, store
from qqqnn.data.sources import fetch_all, load_intraday
from qqqnn.fan import aci, intraday, simulate
from qqqnn.features.build import Dataset, build_dataset, enabled_features
from qqqnn.models import latent
from qqqnn.models.base import make_model
from qqqnn.models.baselines import naive_vol
from qqqnn.tracking import SubTracker, Tracker, WorkerTracker
from qqqnn.validation import scorecard
from qqqnn.validation.splits import (
    _train_val,
    assert_no_holdout,
    live_fold,
    walk_forward,
    weekly_walk_forward,
)

MAIN_MODEL = "mlp_har"
BASELINES = ["always_up", "logistic", "gbm"]


def _rows(ds: Dataset, idx: pd.DatetimeIndex, pool: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """取出这些周锚点的训练样本；pool=True 时把其他资产同一批周的样本也加进来。

    其他资产用的是同样的周锚点，所以 purge/embargo 和保留集锁对它们同样成立。
    """
    X, Y = [ds.X.loc[idx]], [ds.Y.loc[idx]]
    if pool:
        for Xa, Ya in ds.extra.values():
            j = Xa.index.intersection(idx)
            X.append(Xa.loc[j])
            Y.append(Ya.loc[j])
    return pd.concat(X), pd.concat(Y)


def _pool(cfg: dict, pool: bool | None) -> bool:
    return cfg["multi_asset"]["enabled"] if pool is None else pool


def data_range(cfg: dict, ds: Dataset, unlock_holdout: bool = False) -> dict[str, str]:
    """全部训练数据的起止日期（给前端「数据进度」条用）。未解锁时终点停在保留集之前。"""
    idx = ds.Y.index
    if not unlock_holdout:
        idx = idx[ds.Y["next_anchor"] < pd.Timestamp(cfg["validation"]["holdout_start"])]
    return {"data_start": str(idx[0].date()), "data_end": str(idx[-1].date())}


# —— 并行：滚动前推的各折互不依赖，分给多个进程同时训练 ——
# 每折的随机种子固定，结果与串行一致（浮点求和顺序可能带来 1e-6 级差异）。

_W: dict = {}


def n_workers(cfg: dict, n_tasks: int) -> int:
    c = cfg.get("compute", {})
    w = c.get("workers", "auto")
    w = max((os.cpu_count() or 2) - 1, 1) if w in (None, "auto") else int(w)
    return max(1, min(w, n_tasks))


def _worker_init(cfg: dict, ds: Dataset, run_dir: str | None) -> None:
    import torch

    torch.set_num_threads(int(cfg.get("compute", {}).get("threads_per_worker", 1)))
    _W.update(cfg=cfg, ds=ds, tracker=WorkerTracker(Path(run_dir) if run_dir else None))


def _fit_fold(base_name: str, fold, pool: bool, tag: str) -> pd.DataFrame:
    cfg, ds, tracker = _W["cfg"], _W["ds"], _W["tracker"]
    m = make_model(base_name, cfg)
    if getattr(m, "uses_context", False):  # 序列模型：需要每周之前若干周的特征（只有特征，没有标签）
        m.context = pd.concat([ds.X, ds.X_pred])
    m.fit(*_rows(ds, fold.train, pool), *_rows(ds, fold.val, pool), tracker, tag)
    return m.predict(ds.X.loc[fold.test])


def _pool_map(cfg: dict, ds: Dataset, tracker, fn, tasks: list[tuple], on_done=None) -> list:
    """在进程池里对 tasks 逐个调用 fn(*task)，按原顺序返回；workers=1 时在本进程串行执行。"""
    w = n_workers(cfg, len(tasks))
    run_dir = str(tracker.dir) if getattr(tracker, "dir", None) is not None else None
    out: list = [None] * len(tasks)
    if w == 1:
        _worker_init(cfg, ds, None)
        _W["tracker"] = tracker
        for i, t in enumerate(tasks):
            out[i] = fn(*t)
            if on_done:
                on_done(i, out[i])
        return out
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    with ProcessPoolExecutor(w, mp_context=mp.get_context("spawn"), initializer=_worker_init,
                             initargs=(cfg, ds, run_dir)) as ex:
        futs = {ex.submit(fn, *t): i for i, t in enumerate(tasks)}
        for f in as_completed(futs):
            i = futs[f]
            out[i] = f.result()
            if on_done:
                on_done(i, out[i])
    return out


def run_backtest(cfg: dict, models: list[str], tracker, ds: Dataset,
                 unlock_holdout: bool = False, notes: str = "", suffix: str = "",
                 record: bool = True, pool: bool | None = None) -> dict[str, pd.DataFrame]:
    """suffix 用于区分同一模型的不同配置（如对照实验的 [A]/[B]）；record=False 时不写评分卡。

    pool：是否多资产联合训练（None 表示按配置）。测试永远只在 QQQ 上做。
    """
    pool = _pool(cfg, pool)
    folds = walk_forward(ds.Y, cfg, unlock_holdout)
    total = len(folds) * len(models)
    if not unlock_holdout:
        for fold in folds:
            assert_no_holdout(fold.test, cfg)
    tasks = [(b, fold, pool, fold.name + suffix) for b in models for fold in folds]
    w = n_workers(cfg, len(tasks))
    tracker.status(stage=f"回测 {'、'.join(m + suffix for m in models)}：{len(tasks)} 折，{w} 个进程并行",
                   progress=0.0, workers=w, **data_range(cfg, ds, unlock_holdout))
    ends = sorted({f.test[-1] for _, f, _, _ in tasks})
    left = {e: sum(f.test[-1] == e for _, f, _, _ in tasks) for e in ends}
    finished: list = []

    def on_done(i: int, pred: pd.DataFrame) -> None:
        b, fold, _, _ = tasks[i]
        ytr = ds.Y.loc[fold.train.union(fold.val)]
        pred["base_up"] = ytr["y_up"].mean()
        pred["naive_vol"] = naive_vol(ds.X.loc[fold.test], float(ytr["y_vol"].median()))
        tracker.log(kind="fold_done", model=b + suffix, fold=fold.name,
                    **scorecard.score(pred, ds.Y, cfg["strategy"]["cost_bps"]))
        finished.append(i)
        left[fold.test[-1]] -= 1
        done_ends = [e for e in ends[:next((k for k, e in enumerate(ends) if left[e]), len(ends))]]
        st = {"data_cursor": str(done_ends[-1].date())} if done_ends else {}  # 从头连续完成到哪一年
        tracker.status(stage=f"回测 {b + suffix}：测试年份 {fold.name} 完成（{len(finished)}/{total}）",
                       progress=len(finished) / total, **st)

    preds = _pool_map(cfg, ds, tracker, _fit_fold, tasks, on_done)
    oofs = {}
    for k, base_name in enumerate(models):
        name = base_name + suffix
        oof = scorecard.add_calls(pd.concat(preds[k * len(folds):(k + 1) * len(folds)]), ds.Y, cfg["confidence"])
        oofs[name] = oof
        if record:
            _record(cfg, tracker, name, oof, ds.Y, f"{folds[0].name}-{folds[-1].name}", notes)
    return oofs


def run_group_comparison(cfg: dict, tracker, now: datetime, add: list[str], notes: str = "") -> dict:
    """特征组对照：基线（配置里启用的组）、逐个加入候选组、全部加入。只跑主模型，测试期相同。"""
    base = list(cfg["features"]["enabled_groups"])
    ds = build_dataset(cfg, now, base + [g for g in add if g not in base])
    variants = {"": base, **{f"+{g}": base + [g] for g in add}}
    if len(add) > 1:
        variants["+" + "+".join(add)] = base + add
    pool = _pool(cfg, None)
    out = {}
    for k, (tag, groups) in enumerate(variants.items()):
        sub = SubTracker(tracker, k / len(variants), (k + 1) / len(variants))
        cols = enabled_features(cfg, groups)
        ds_v = replace(ds, X=ds.X[cols], X_pred=ds.X_pred[cols],
                       extra={a: (Xa[cols], Ya) for a, (Xa, Ya) in ds.extra.items()})
        suffix = "[" + ("pool" if pool else "single") + tag + "]"
        out[tag or "基线"] = run_backtest(cfg, [MAIN_MODEL], sub, ds_v, notes=notes, suffix=suffix)
    return out


def _record(cfg: dict, tracker, name: str, oof: pd.DataFrame, Y: pd.DataFrame, period: str, notes: str,
            extra: dict | None = None) -> dict:
    """保存 OOF、写评分卡、打日志。"""
    if getattr(tracker, "dir", None) is not None:
        oof.join(Y).to_parquet(tracker.dir / f"oof_{name}.parquet")
    metrics = {**scorecard.score(oof, Y, cfg["strategy"]["cost_bps"]), **(extra or {})}
    scorecard.append_experiment(cfg, tracker.run_id, name, period, metrics, notes)
    tracker.log(kind="model_done", model=name, period=period, **metrics)
    tracker.message(f"{name}：AUC={metrics['auc_up']:.3f}  Brier 技能={metrics['brier_skill']:+.4f}  "
                    f"波动率误差={metrics['vol_mae_log']:.3f}（朴素 {metrics['vol_mae_naive']:.3f}）  "
                    f"大跌 AUC={metrics['auc_crash']:.3f}")
    return metrics


def run_ablation(cfg: dict, tracker, ds: Dataset, notes: str = "ablation") -> dict[str, pd.DataFrame]:
    """对照实验。三组在同一时间段（第一个测试年之后）上比较，因为 C 需要一年热身。"""
    groups = cfg["features"]["enabled_groups"]
    cols_a = enabled_features(cfg, [g for g in groups if g != "policy"])
    ds_a = replace(ds, X=ds.X[cols_a], X_pred=ds.X_pred[cols_a])
    if cfg["multi_asset"]["enabled"]:  # 多资产的 X 也要去掉 policy 组
        ds_a.extra = {k: (Xa[cols_a], Ya) for k, (Xa, Ya) in ds.extra.items()}
    oof_a = run_backtest(cfg, [MAIN_MODEL], SubTracker(tracker, 0.0, 0.5), ds_a, suffix="[A]",
                         record=False)[MAIN_MODEL + "[A]"]
    oof_b = run_backtest(cfg, [MAIN_MODEL], SubTracker(tracker, 0.5, 0.98), ds, suffix="[B]",
                         record=False)[MAIN_MODEL + "[B]"]
    tracker.status(stage="拟合隐变量 z（逐年滚动）")
    lcfg = cfg["models"]["latent"]
    oof_c, params = latent.nested_correct(oof_b, ds.Y, lcfg)
    if getattr(tracker, "dir", None) is not None:
        params.to_parquet(tracker.dir / "latent_params.parquet")
        full = latent.fit_params(oof_b, ds.Y, lcfg["lambda_grid"], lcfg["beta_bound"], lcfg["tasks"])
        z = latent.states(latent.residuals(oof_b, ds.Y), full)[list(lcfg["tasks"])]  # 只保存会修正的任务
        z.to_parquet(tracker.dir / "latent_z.parquet")
    span = oof_c.index
    period = f"{span[0].year}-{span[-1].year}"
    out = {}
    for tag, oof in (("A", oof_a), ("B", oof_b), ("C", oof_c)):
        out[tag] = oof.loc[span]
        _record(cfg, tracker, f"{MAIN_MODEL}[{tag}]", out[tag], ds.Y, period, notes)
    return out


def _calibrate(cfg: dict, oof: pd.DataFrame, Y: pd.DataFrame) -> dict:
    """用样本外偏差估计波动率不确定性 s_res，并跑 ACI 得到扇面宽度系数 κ。"""
    f = cfg["fan"]
    y = Y.loc[oof.index]
    s_res = float((np.log(y["y_vol"]) - np.log(oof["vol"])).std())
    M = simulate.mixing_draws(s_res, 20000)
    records = pd.DataFrame({"p_up": oof["p_up"], "vol": oof["vol"], "actual": np.log1p(y["y_ret"])})
    records = pd.concat([records, live.live_records(cfg)]).sort_index()
    hist = aci.run_aci(records, f["target_coverage"], f["aci_gamma"], M, tuple(f["aci_alpha_bounds"]))
    alpha = hist.attrs["next_alpha"]
    return {"s_res": s_res, "alpha": alpha, "kappa": aci.kappa_from_alpha(alpha, f["target_coverage"], M),
            "raw_coverage": float(1 - hist["raw_miss"].mean()), "aci_coverage": float(1 - hist["miss"].mean()),
            "M": M, "history": hist}


def target_days(cutoff: pd.Timestamp) -> tuple[pd.Timestamp, list[pd.Timestamp]]:
    """预测日 cutoff 的目标日，以及 (cutoff, 目标日] 之间的交易日（规则日历）。"""
    end = calendar.target_ends(pd.DatetimeIndex([cutoff])).iloc[0]
    cal = calendar.rule_trading_days()
    return end, list(cal[(cal > cutoff) & (cal <= end)])


def _fan_inputs(cfg: dict, cutoff: pd.Timestamp, days: list[pd.Timestamp] | None = None) -> dict:
    """扇面模拟的全部输入（日内占比、隔夜占比、FOMC/CPI 倍数、时间网格、起点价）。只用 cutoff 及之前的数据。

    days：要模拟的交易日（默认 = cutoff 之后到目标日为止）。
    """
    days = days or target_days(cutoff)[1]
    f = cfg["fan"]
    daily = store.load(cfg, "yahoo", cfg["target"]["symbol"])
    daily = daily[daily.index <= cutoff]
    bars = load_intraday(cfg)
    if bars is not None:
        bars = bars[bars.index.normalize() <= cutoff]
    S0 = float(bars["Close"].iloc[-1]) if bars is not None and len(bars) else float(daily["Close"].iloc[-1])
    fomc = calendar.fomc_days()
    if bars is not None:
        shares_slot = intraday.slot_shares(bars, cutoff, f["intraday_lookback_years"], fomc)
        fomc_mult, fomc_n = intraday.fomc_multiplier(bars, cutoff, fomc, fallback=f["fomc_multiplier_fallback"],
                                                  min_events=f["fomc_min_events"])
    else:
        shares_slot, fomc_mult, fomc_n = np.ones(78) / 78, f["fomc_multiplier_fallback"], 0
    s_on = intraday.overnight_share(daily, cutoff, f["overnight_lookback_years"])
    cpi_mult, cpi_n = intraday.gap_multiplier(daily, cutoff, calendar.cpi_days(), f["cpi_multiplier_fallback"],
                                              f["cpi_lookback_years"])
    grid = simulate.days_grid(days)
    profile = intraday.drift_profile(bars, daily, cutoff, fomc, calendar.cpi_days())
    return {"S0": S0, "grid": grid, "shares": simulate.step_shares(grid, shares_slot, s_on, fomc_mult, cpi_mult),
            "base": simulate.base_drift(grid, profile), "profile": profile,
            "meta": dict(overnight_share=s_on, slot_shares=np.round(shares_slot, 5).tolist(),
                         fomc_multiplier=fomc_mult, fomc_events=fomc_n, cpi_multiplier=cpi_mult, cpi_events=cpi_n)}


def _paths(cfg: dict, inp: dict, p_up: float, vol: float, kappa: float, s_res: float, S0: float,
           base: np.ndarray | None = None) -> np.ndarray:
    f = cfg["fan"]
    return simulate.simulate_paths(S0, p_up, vol, kappa, s_res, inp["shares"], f["student_t_df"], f["n_paths"],
                                   base=base)


def _profile_summary(profile: dict) -> dict:
    """漂移形状各成分（基点、t 值、保留了多少），存进扇面供前端解释。"""
    def one(x: dict) -> dict:
        return {"bp": round(x["mean"] * 1e4, 2), "t": round(x["t"], 2), "kept_bp": round(x["kept"] * 1e4, 2)}
    return {"overnight": one(profile["overnight"]), "buckets": {k: one(v) for k, v in profile["buckets"].items()},
            "weekday": [one(w) for w in profile["weekday"]], "cpi_gap": one(profile["cpi_gap"]),
            "fomc_pre": one(profile["fomc_pre"])}


def _fan(cfg: dict, cutoff: pd.Timestamp, pred: pd.Series, cal: dict) -> tuple[dict, float]:
    f = cfg["fan"]
    inp = _fan_inputs(cfg, cutoff)
    S0 = inp["S0"]
    paths = _paths(cfg, inp, pred["p_up"], pred["vol"], cal["kappa"], cal["s_res"], S0, base=inp["base"])
    fan = simulate.fan_summary(inp["grid"], paths, f["quantiles"], f["n_sample_paths"])
    expected = simulate.expected_path(S0, pred["p_up"], pred["vol"], cal["kappa"], inp["shares"], inp["base"])
    fan.update(S0=S0, scenarios=simulate.scenarios(paths, S0, cfg["fan"]["weak_strength"]), **inp["meta"],
               expected=np.round(expected, 3).tolist(), typical=np.round(simulate.typical_path(paths), 3).tolist(),
               drift_profile=_profile_summary(inp["profile"]))
    return fan, S0


def _apply_latent(cfg: dict, oof: pd.DataFrame, Y: pd.DataFrame, raw: pd.Series) -> tuple[pd.Series, dict]:
    """用全部样本外偏差拟合 λ、β；隐状态只从实盘复盘的偏差递推（项目启动时为 0）。"""
    lcfg = cfg["models"]["latent"]
    params = latent.fit_params(oof, Y, lcfg["lambda_grid"], lcfg["beta_bound"], lcfg["tasks"])
    res = live.live_residuals(cfg)
    z = {t: (latent.state(res[t], params[t]["lam"]).attrs["next"] if len(res) else 0.0) for t in latent.TASKS}
    frame = raw.to_frame().T
    fixed = latent.apply(frame, pd.DataFrame([z], index=frame.index), params).iloc[0]
    info = {"z": {t: round(float(v), 5) for t, v in z.items()}, "n_live_weeks": len(res),
            "params": {t: {k: round(float(v), 4) for k, v in d.items()} for t, d in params.items()}}
    return fixed, info


def review_completed(cfg: dict, tracker) -> list[dict]:
    qqq = store.load(cfg, "yahoo", cfg["target"]["symbol"])
    bars = load_intraday(cfg)
    out = []
    for day in live.list_days(cfg):
        r = live.review_day(cfg, day, qqq["Adj Close"], bars)
        if r:
            tracker.message(f"复盘 {day.date()} 的预测（目标 {r['target']}）：实际 {r['actual_return']:+.2%}，"
                            f"{'落在' if r['in_band80'] else '跑出'} 80% 区间")
            out.append(r)
    return out


# —— 每周重训一次、每天预测 ——
# 模型包（主模型 + 基准模型 + 样本外预测 + ACI 校准）存在 results/models/<训练截止日>/bundle.pkl（不入库）。

def _models_dir(cfg: dict) -> Path:
    return path(cfg, "results") / "models"


def latest_bundle(cfg: dict) -> dict | None:
    import pickle

    files = sorted(_models_dir(cfg).glob("*/bundle.pkl"))
    if not files:
        return None
    with files[-1].open("rb") as fh:
        return pickle.load(fh)


def train_bundle(cfg: dict, ds: Dataset, tracker, save: bool = True, notes: str = "weekly-retrain") -> dict:
    """每周一次：滚动前推回测（样本外预测 → 隐变量 z 参数、ACI 校准），再用全部历史训练正式模型。固定超参数（铁律 6）。

    save=False（事后补算用）时不写 results/models，免得被当成本周的正式模型。
    """
    import pickle

    tracker.message(f"每周重训：训练截止 {ds.pred_anchor.date()} 收盘；样本 {len(ds.X)} 天，特征 {ds.X.shape[1]} 个")
    oofs = run_backtest(cfg, [MAIN_MODEL, *BASELINES], SubTracker(tracker, 0.0, 0.85), ds, notes=notes)
    lcfg = cfg["models"]["latent"]
    oof_main = oofs[MAIN_MODEL]
    if lcfg["enabled"]:
        oof_main, _ = latent.nested_correct(oof_main, ds.Y, lcfg)  # ACI 要用修正后的样本外预测
    cal = _calibrate(cfg, oof_main, ds.Y)
    cal["history"].to_parquet(tracker.dir / "aci_history.parquet")
    tracker.message(f"ACI：原始 80% 区间覆盖率 {cal['raw_coverage']:.1%}，校准后 {cal['aci_coverage']:.1%}，"
                    f"宽度系数 κ={cal['kappa']:.2f}")
    tracker.status(stage="正式训练（全部历史）", progress=0.9, **data_range(cfg, ds, True),
                   data_cursor=str(ds.Y.index[-1].date()))
    fold = live_fold(ds.Y, ds.pred_anchor, cfg)
    pool = _pool(cfg, None)
    models = {}
    for name in [MAIN_MODEL, *BASELINES]:
        m = make_model(name, cfg)
        m.fit(*_rows(ds, fold.train, pool), *_rows(ds, fold.val, pool), tracker, "live")
        models[name] = m
    save_model_card(cfg, models[MAIN_MODEL], ds.X.loc[fold.train], tracker.dir / "model_card.json")
    bundle = {"cutoff": ds.pred_anchor, "run_id": tracker.run_id, "trained_at": datetime.now().isoformat(timespec="seconds"),
              "models": models, "oof_main": oofs[MAIN_MODEL], "Y": ds.Y,
              "cal": {k: v for k, v in cal.items() if k != "history"}}
    if save:
        d = _models_dir(cfg) / str(ds.pred_anchor.date())
        d.mkdir(parents=True, exist_ok=True)
        with (d / "bundle.pkl").open("wb") as fh:
            pickle.dump(bundle, fh)
    return bundle


def forecast_status(cfg: dict, now: datetime | None = None) -> dict:
    """前端按钮用：最近一个已收盘的交易日、它的目标日、是否已有预测、本周模型是否已训练好。"""
    now = now or calendar.now_ny()
    cal = calendar.rule_trading_days()
    day = calendar.complete_trading_days(cal[cal <= pd.Timestamp(now).normalize()], now)[-1]
    target, _ = target_days(day)
    week_anchor = calendar.complete_week_anchors(cal[cal <= day], now)[-1]
    files = sorted(_models_dir(cfg).glob("*/bundle.pkl"))
    ready = bool(files) and pd.Timestamp(files[-1].parent.name) >= week_anchor
    return {"day": day, "target": target, "exists": live.exists(cfg, day), "model_ready": ready}


def run_daily(cfg: dict, now: datetime | None = None, fetch: bool = True, retrain: bool = False) -> str:
    """每天收盘后：更新数据 → 复盘 → （每周一次）重训 → 预测到本周最后一个交易日 → 存档。"""
    now = now or calendar.now_ny()
    tracker = Tracker(cfg, "daily")
    try:
        if fetch:
            tracker.status(stage="下载数据", progress=0.0)
            fetch_all(cfg, tracker.message)
        review_completed(cfg, tracker)
        from qqqnn.review import drift_alarm

        drift = drift_alarm(live.week_reviews(cfg), cfg["review"]["drift_window"])
        if drift["alarm"]:
            tracker.message(f"⚠️ 漂移报警：最近 {drift['n']} 个整周方向命中 {drift['hit']:.0%}，"
                            f"低于同期上涨比例 {drift['base']:.0%}；本次提前用固定超参数重训")
        ds = build_dataset(cfg, now)
        cal_days = calendar.rule_trading_days()
        expected = calendar.complete_trading_days(cal_days[cal_days <= pd.Timestamp(now).normalize()], now)[-1]
        if ds.pred_anchor != expected:
            raise RuntimeError(f"数据只更新到 {ds.pred_anchor.date()}，而最近一个已收盘的交易日是 {expected.date()}；"
                               "请稍后数据源更新后再试")
        target, days = target_days(ds.pred_anchor)
        tracker.status(cutoff=str(ds.pred_anchor.date()), target=str(target.date()))
        if live.exists(cfg, ds.pred_anchor):
            tracker.message(f"{ds.pred_anchor.date()} 的预测已存在")
            tracker.close(ok=True)
            return tracker.run_id
        week_anchor = calendar.complete_week_anchors(ds.X.index.union(ds.X_pred.index), now)[-1]
        bundle = None if retrain else latest_bundle(cfg)
        stale = bundle is not None and drift["alarm"] and bundle["cutoff"] < ds.pred_anchor
        if bundle is None or bundle["cutoff"] < week_anchor or stale:
            bundle = train_bundle(cfg, ds, tracker)
        else:
            tracker.message(f"本周模型已训练（截止 {bundle['cutoff'].date()}），直接预测")
        prediction, fan = _make_prediction(cfg, ds, bundle, tracker, drift)
        p = prediction
        live.save_prediction(cfg, ds.pred_anchor, prediction, fan)
        tracker.message(f"✅ 已存档 {ds.pred_anchor.date()} 收盘后的预测"
                        f"（目标 {prediction['target']} 收盘，{prediction['h']} 个交易日）："
                        f"上涨概率 {p['p_up']:.1%}，波动 {p['vol']:.2%}，大跌概率 {p['p_crash']:.1%}")
        tracker.close(ok=True)
    except Exception as e:
        tracker.message(f"❌ 失败：{e!r}")
        tracker.close(ok=False, error=repr(e))
        raise
    return tracker.run_id


def run_backfill(cfg: dict, week_monday: pd.Timestamp) -> str:
    """事后补算某周当时没跑的每日预测，写到 results/backfill/（不进 results/live，不参与实盘复盘和成绩）。

    完全按当时的规则：模型包用上一周最后一个交易日收盘为止的数据训练（固定超参数），
    每个预测日只用当天收盘前的数据（build_dataset 按模拟时间截断）。已有实盘存档或补算存档的日子跳过。
    局限：缓存里的 FRED 宏观数据是最新修订值，和当时公布的初值可能略有差别。
    """
    week_monday = calendar.week_start(week_monday)
    cal_days = calendar.rule_trading_days()
    prev = cal_days[cal_days < week_monday][-1]  # 上周最后一个交易日：周五收盘后预测整周
    week = calendar.trading_days_of_week(week_monday)
    days = [prev, *week[:-1]]  # 本周最后一个交易日收盘后预测的是下一周，不属于这一周
    ready = calendar.DATA_READY
    tracker = Tracker(cfg, "backfill")
    try:
        todo = [d for d in days if not live.exists(cfg, d) and not live.backfill_exists(cfg, d)]
        if not todo:
            tracker.message("这一周没有需要补算的日子")
            tracker.close(ok=True)
            return tracker.run_id
        def at(d: pd.Timestamp) -> datetime:
            return datetime.combine(d.date(), ready)

        ds0 = build_dataset(cfg, at(prev))
        assert ds0.pred_anchor == prev, f"数据里没有 {prev.date()} 的收盘"
        tracker.message(f"事后补算：模型用 {prev.date()} 收盘为止的数据训练，补 {', '.join(str(d.date()) for d in todo)}")
        bundle = train_bundle(cfg, ds0, tracker, save=False, notes=f"backfill-{prev.date()}")
        for d in todo:
            ds = ds0 if d == prev else build_dataset(cfg, at(d))
            assert ds.pred_anchor == d, f"数据里没有 {d.date()} 的收盘"
            prediction, fan = _make_prediction(cfg, ds, bundle, tracker, {"alarm": False, "n": 0})
            prediction["backfill"] = True
            live.save_backfill(cfg, d, prediction, fan)
            tracker.message(f"补算 {d.date()} 收盘后 → {prediction['target']}：上涨概率 {prediction['p_up']:.1%}")
        tracker.close(ok=True)
    except Exception as e:
        tracker.message(f"❌ 失败：{e!r}")
        tracker.close(ok=False, error=repr(e))
        raise
    return tracker.run_id


def _make_prediction(cfg: dict, ds: Dataset, bundle: dict, tracker, drift: dict) -> tuple[dict, dict]:
    """用模型包预测 ds.pred_anchor 收盘后到本周最后一个交易日：返回 (prediction, fan)。每天流程和事后补算共用。"""
    target, days = target_days(ds.pred_anchor)
    models, cal = bundle["models"], bundle["cal"]
    preds = {k: m.predict(ds.X_pred).iloc[0] for k, m in models.items()}
    raw = preds[MAIN_MODEL]
    p, latent_info = raw, None
    if cfg["models"]["latent"]["enabled"]:
        p, latent_info = _apply_latent(cfg, bundle["oof_main"], bundle["Y"], raw)
    tracker.status(stage="生成扇面", progress=0.98)
    fan, S0 = _fan(cfg, ds.pred_anchor, p, cal)
    lo, hi = aci.band(p["p_up"], p["vol"], 1 - cfg["fan"]["target_coverage"], cal["M"], cal["kappa"])
    prediction = {
        "day": str(ds.pred_anchor.date()), "cutoff": str(ds.pred_anchor.date()), "target": str(target.date()),
        "h": len(days), "created_at": datetime.now().isoformat(timespec="seconds"), "run_id": tracker.run_id,
        "model_run": bundle["run_id"], "model_cutoff": str(bundle["cutoff"].date()), "model": MAIN_MODEL,
        "p_up": float(p["p_up"]), "p_crash": float(p["p_crash"]), "vol": float(p["vol"]),
        "p_up_std": float(p["p_up_std"]), "S0": S0,
        "kappa": cal["kappa"], "alpha": cal["alpha"], "s_res": cal["s_res"], "band80": [float(lo), float(hi)],
        "raw": {c: float(raw[c]) for c in ("p_up", "p_crash", "vol")}, "latent": latent_info,
        "baselines": {k: {c: float(v[c]) for c in ("p_up", "p_crash", "vol")} for k, v in preds.items()},
        "features": {k: (None if pd.isna(v) else float(v)) for k, v in ds.X_pred.iloc[0].items()},
        **_live_extras(cfg, bundle, models[MAIN_MODEL], ds, raw, days),
        "drift": drift,
    }
    return prediction, fan


def _live_extras(cfg: dict, bundle: dict, model, ds: Dataset, raw: pd.Series, days: list) -> dict:
    """每日预测的附加信息：有把握才出手的判断、逐日走向、今天各特征相对训练集的 z 分数（复盘用）。"""
    out: dict = {}
    oof = bundle["oof_main"]
    y = bundle["Y"].loc[oof.index]
    wk = oof.loc[(y["week_end"] == 1).to_numpy(), "p_up"] if "week_end" in y else oof["p_up"]
    c = cfg["confidence"]
    if len(wk) >= c["min_history"]:
        hi, lo = float(wk.quantile(c["hi_q"])), float(wk.quantile(c["lo_q"]))
        p = float(raw["p_up"])
        call = 1 if p >= hi else (-1 if p <= lo and p < 0.5 else 0)
        out["call"] = {"value": call, "label": {1: "有把握看涨", -1: "有把握看跌", 0: "不确定（默认偏涨）"}[call],
                       "hi": hi, "lo": lo}
    out["path"] = [{"day": str(d.date()), "k": k + 1, "p_up": float(raw[f"p_h{k + 1}"])}
                   for k, d in enumerate(days) if f"p_h{k + 1}" in raw]
    prep = getattr(model, "prep", None)
    if prep is not None:
        x = ds.X_pred.iloc[0].reindex(prep.cols)
        z = (x - prep.mean) / prep.std
        out["feature_z"] = {k: round(float(v), 3) for k, v in z.items() if pd.notna(v)}
    return out


# —— 逐周训练实验（底模 + 每周微调）与逐周追踪 ——

ONLINE_ARMS = {
    "W1": dict(gates=False, overfit=False, pollute=False, shuffle=False, desc="底模 + 逐周微调"),
    "W1G": dict(gates=True, overfit=False, pollute=False, shuffle=False, desc="W1 + 输入闸门/隐藏层剪枝"),
    "W2": dict(gates=False, overfit=True, pollute=True, shuffle=False, desc="先过拟合，再加污染逐周微调"),
    "W3": dict(gates=False, overfit=True, pollute=True, shuffle=True, desc="W2 + 随机打乱标签（对照）"),
}


def _online_model(cfg: dict, arm: str):
    from qqqnn.models.online import OnlineMLP

    m = make_model("mlp_online", cfg)
    assert isinstance(m, OnlineMLP)
    if ONLINE_ARMS[arm]["gates"]:
        m.params = {**m.params, "gates": {**m.params.get("gates", {}), "input": True, "hidden": True}}
    return m


def _run_online(cfg: dict, arm: str, ds: Dataset, start: str, end: str, tracker, noise_x: float = 0.0,
                flip_p: float = 0.0, snapshots: bool = False,
                label: str | None = None) -> tuple[pd.DataFrame, list[dict], float]:
    """底模在 start 之前结束的标签上训练，然后逐周：用当周已知的新标签微调 → 预测下一周。"""
    from qqqnn.models.online import shuffle_labels

    o, spec, pool = cfg["models"]["mlp_online"], ONLINE_ARMS[arm], _pool(cfg, None)
    v = cfg["validation"]
    folds = weekly_walk_forward(ds.Y, cfg, start, end)
    if not folds:
        raise RuntimeError(f"{start}–{end} 没有可测试的周")
    for f in folds:
        assert_no_holdout(f.test, cfg)
    m = _online_model(cfg, arm)
    train, val = _train_val(ds.Y["next_anchor"], pd.Timestamp(start), 0, v["inner_val_weeks"])
    (Xtr, Ytr), (Xva, Yva) = _rows(ds, train, pool), _rows(ds, val, pool)
    if spec["shuffle"]:
        Ytr, Yva = shuffle_labels(Ytr, 0), shuffle_labels(Yva, 1)
    label = label or f"逐周实验 {arm}"
    tracker.status(stage=f"{label}：训练底模（截至 {start}）", progress=0.0, **data_range(cfg, ds),
                   data_cursor=str(train[-1].date()))
    m.pretrain(Xtr, Ytr, Xva, Yva, tracker, overfit=spec["overfit"])
    n_qqq = len(train)  # _rows 把 QQQ 的行放在最前面
    base_auc = m.train_auc(Xtr.iloc[:n_qqq], Ytr.iloc[:n_qqq])  # 底模在「它训练时见过的标签」上的拟合程度

    rng = np.random.default_rng(cfg["random_seed"])
    seen = train.union(val)
    rows, snaps = [], []
    for i, fold in enumerate(folds):
        t = fold.test[0]
        known = fold.train.union(fold.val)
        if len(known.difference(seen)):  # 有新标签到达 → 微调
            recent = known[-o["recent_weeks"]:]
            older = known[:-o["recent_weeks"]]
            replay = pd.DatetimeIndex(rng.choice(older, min(len(older), len(recent)), replace=False))
            Xw, Yw = _rows(ds, recent.union(replay), pool)
            if spec["shuffle"]:
                Yw = shuffle_labels(Yw, i + 2)
            m.finetune(Xw, Yw, seed=i, noise_x=noise_x, flip_p=flip_p)
            seen = known
        pred = m.predict(ds.X.loc[[t]])
        ytr = ds.Y.loc[known]
        pred["base_up"] = ytr["y_up"].mean()
        pred["naive_vol"] = naive_vol(ds.X.loc[[t]], float(ytr["y_vol"].median()))
        rows.append(pred)
        if snapshots:
            snaps.append(m.snapshot(ds.X.loc[[t]]))
        if i % 10 == 0 or i == len(folds) - 1:
            tracker.status(stage=f"{label}：{t.date()}", progress=(i + 1) / len(folds), data_cursor=str(t.date()))
    return pd.concat(rows), snaps, base_auc


def _pollution_trial(lo: str, hi: str, nx: float, fp: float) -> pd.DataFrame:
    oof, _, _ = _run_online(_W["cfg"], "W2", _W["ds"], lo, hi, _W["tracker"], nx, fp)
    return oof


def _select_pollution(cfg: dict, ds: Dataset, tracker) -> tuple[float, float]:
    """只用 noise_select 验证期（默认 2011–2012）挑选污染强度，之后固定。各候选并行训练。"""
    o = cfg["models"]["mlp_online"]
    lo, hi = o["noise_select"]
    grid = [(nx, fp) for nx in o["noise_grid"] for fp in o["flip_grid"]]
    tracker.status(stage=f"挑选污染强度：{len(grid)} 个候选，{n_workers(cfg, len(grid))} 个进程并行", progress=0.0)
    n_done = [0]

    def on_done(i: int, _oof) -> None:
        n_done[0] += 1
        tracker.status(stage=f"挑选污染强度：完成 {n_done[0]}/{len(grid)}", progress=n_done[0] / len(grid))

    oofs = _pool_map(cfg, ds, tracker, _pollution_trial, [(lo, hi, nx, fp) for nx, fp in grid], on_done)
    best, choice = np.inf, (0.0, 0.0)
    for (nx, fp), oof in zip(grid, oofs, strict=True):
        y = ds.Y.loc[oof.index]
        loss = float(((oof["p_up"] - y["y_up"]) ** 2).mean()
                     + 0.5 * (np.log(oof["vol"]) - np.log(y["y_vol"])).abs().mean())
        tracker.message(f"污染强度 σ={nx}、翻转 {fp:.0%}：验证损失 {loss:.4f}")
        if loss < best:
            best, choice = loss, (nx, fp)
    return choice


def weekly_track(cfg: dict, ds: Dataset, oof: pd.DataFrame) -> pd.DataFrame:
    """逐周追踪表：每周的目标价、80% 区间（在线 ACI 校准）、主情景、实际收盘与是否命中。"""
    f = cfg["fan"]
    target, gamma = f["target_coverage"], f["aci_gamma"]
    close = store.load(cfg, "yahoo", cfg["target"]["symbol"])["Close"]
    rng = np.random.default_rng(cfg["random_seed"])
    eps, Z = rng.standard_normal(20000), rng.standard_normal(20000)
    alpha, resid, rows = 1 - target, [], []
    for t, r in oof.iterrows():
        y = ds.Y.loc[t]
        s = float(np.std(resid)) if len(resid) >= 26 else 0.45  # 只用已过去的样本外误差
        M = np.exp(s * eps - s**2 / 2) * Z
        kappa = aci.kappa_from_alpha(alpha, target, M)
        lo, hi = aci.band(r["p_up"], r["vol"], alpha, M)
        draws = simulate.drift(r["p_up"], kappa * r["vol"]) + kappa * r["vol"] * M
        p_up_sim = float((draws > 0).mean())
        main = "up" if p_up_sim >= 0.5 else "down"
        tgt = float(np.median(draws[draws > 0] if main == "up" else draws[draws <= 0]))
        S0 = float(close.loc[t])
        actual = float(np.log1p(y["y_ret"]))
        miss = not (lo <= actual <= hi)
        rows.append({
            "anchor": t, "next_anchor": y["next_anchor"], "S0": S0,
            "p_up": r["p_up"], "p_crash": r["p_crash"], "vol": r["vol"], "kappa": kappa,
            "median_price": S0 * float(np.exp(np.median(draws))), "target_price": S0 * float(np.exp(tgt)),
            "lo_price": S0 * float(np.exp(lo)), "hi_price": S0 * float(np.exp(hi)),
            "main": main, "main_prob": p_up_sim if main == "up" else 1 - p_up_sim,
            "actual_close": float(close.loc[y["next_anchor"]]), "actual_ret": float(y["y_ret"]),
            "hit": (main == "up") == (y["y_ret"] > 0), "in_band": not miss,
        })
        alpha = float(np.clip(alpha + gamma * ((1 - target) - float(miss)), *cfg["fan"]["aci_alpha_bounds"]))
        resid.append(float(np.log(y["y_vol"]) - np.log(r["vol"])))
    out = pd.DataFrame(rows).set_index("anchor")
    out["cum_hit"] = out["hit"].expanding().mean()
    out["cum_hit_base"] = (out["actual_ret"] > 0).expanding().mean()
    out["cum_in_band"] = out["in_band"].expanding().mean()
    return out


def save_snapshots(file, snaps: list[dict], weeks: pd.DatetimeIndex, features: list[str]) -> None:
    """把逐周网络快照压成一个 npz：W{k}[周, 出, 入]、b{k}、gate[周, 特征]、gamma{k}、mask{k}、act{k}。"""
    out = {"weeks": np.array([str(w.date()) for w in weeks]), "features": np.array(features)}
    for k in range(len(snaps[0]["W"])):
        out[f"W{k}"] = np.stack([s["W"][k] for s in snaps]).astype(np.float32)
        out[f"b{k}"] = np.stack([s["b"][k] for s in snaps]).astype(np.float32)
    for k in range(len(snaps[0]["mask"])):
        out[f"mask{k}"] = np.stack([s["mask"][k] for s in snaps]).astype(np.float32)
        if snaps[0]["gamma"] is not None:
            out[f"gamma{k}"] = np.stack([s["gamma"][k] for s in snaps]).astype(np.float32)
    if snaps[0]["input_gate"] is not None:
        out["gate"] = np.stack([s["input_gate"] for s in snaps]).astype(np.float32)
    for k in range(len(snaps[0]["acts"])):
        out[f"act{k}"] = np.stack([s["acts"][k] for s in snaps]).astype(np.float32)
    np.savez_compressed(file, **out)


def run_weekly_experiment(cfg: dict, arm: str, tracker, now: datetime, notes: str = "") -> pd.DataFrame:
    """逐周训练实验的一组：写评分卡（含训练集 AUC）、oof、逐周追踪表、网络快照。"""
    import json

    if arm not in ONLINE_ARMS:
        raise ValueError(f"未知实验组 {arm}，可选：{list(ONLINE_ARMS)}")
    ds = build_dataset(cfg, now, mode="weekly")  # 逐周训练实验与视频按周推进
    v = cfg["validation"]
    pollute = ONLINE_ARMS[arm]["pollute"]
    noise_x, flip_p = _select_pollution(cfg, ds, SubTracker(tracker, 0.0, 0.35)) if pollute else (0.0, 0.0)
    start, end = f"{v['first_test_year']}-01-01", f"{v['last_test_year']}-12-31"
    oof, snaps, base_auc = _run_online(cfg, arm, ds, start, end, SubTracker(tracker, 0.35 if pollute else 0.0, 1.0),
                                       noise_x, flip_p, snapshots=True)
    name = f"mlp[{arm}]"  # 逐周实验固定用 mlp 结构（闸门由实验组开关），与主模型无关
    period = f"{oof.index[0].year}-{oof.index[-1].year}"
    _record(cfg, tracker, name, oof, ds.Y, period, notes or ONLINE_ARMS[arm]["desc"],
            extra={"train_auc_up": base_auc})
    track = weekly_track(cfg, ds, oof)
    if getattr(tracker, "dir", None) is not None:
        track.to_parquet(tracker.dir / "weekly_track.parquet")
        save_snapshots(tracker.dir / "snapshots.npz", snaps, oof.index, list(ds.X.columns))
        (tracker.dir / "experiment.json").write_text(json.dumps({
            "arm": arm, "desc": ONLINE_ARMS[arm]["desc"], "noise_x": noise_x, "flip_p": flip_p,
            "train_auc_up": base_auc, "weeks": len(oof), "model": name, "base_end": start,
            **data_range(cfg, ds),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    tracker.message(f"{name}：底模训练集 AUC={base_auc:.3f}；逐周追踪命中率 {track['hit'].mean():.1%}"
                    f"（永远猜涨 {(track['actual_ret'] > 0).mean():.1%}），80% 区间覆盖 {track['in_band'].mean():.1%}")
    return track


def list_experiment_runs(cfg: dict) -> list[dict]:
    """有逐周追踪数据的实验 run（新的在前），供前端「逐周追踪」「训练视频」页面选择。"""
    import json

    from qqqnn.tracking import list_runs

    out = []
    for d in list_runs(cfg):
        meta = d / "experiment.json"
        if meta.exists() and (d / "weekly_track.parquet").exists():
            out.append({"dir": d, "run_id": d.name, **json.loads(meta.read_text(encoding="utf-8"))})
    return out


def prediction_context(cfg: dict, pred: dict) -> dict[str, float]:
    """这份预测在历史样本外预测中的分位（0–1），例如波动率 0.93 = 高于 93% 的历史同类预测。

    日度样本时只和「目标期同样长」（剩余交易日相同）的历史预测比，否则 1 天和 5 天的波动没法比。
    """
    from qqqnn.tracking import list_runs

    models = list(dict.fromkeys(m for m in (pred.get("model"), MAIN_MODEL) if m))  # 先用这周存档时的模型
    for model in models:
        for d in list_runs(cfg):
            for name in (model + "[pool]", model, model + "[C]", model + "[B]"):
                f = d / f"oof_{name}.parquet"
                if f.exists():
                    o = pd.read_parquet(f)
                    if pred.get("h"):
                        h = calendar.days_in_window(o.index, calendar.target_ends(o.index))
                        o = o[h.to_numpy() == pred["h"]] if (h == pred["h"]).sum() >= 50 else o
                    return {k: float((o[k] < pred[k]).mean()) for k in ("p_up", "vol", "p_crash") if k in pred}
    return {}


def experiment_summary(run_dir) -> dict:
    """逐周实验的追踪表 + 每周的输入重要性（闸门值，无闸门时用输入连接强度）与活跃神经元数。"""
    import json

    track = pd.read_parquet(run_dir / "weekly_track.parquet")
    meta = json.loads((run_dir / "experiment.json").read_text(encoding="utf-8"))
    z = np.load(run_dir / "snapshots.npz")
    weeks = pd.to_datetime(z["weeks"])
    if "gate" in z.files:
        imp, kind = z["gate"], "输入闸门 g"
    else:
        w = np.abs(z["W0"]).sum(axis=1)
        imp, kind = w / w.max(axis=1, keepdims=True), "输入连接强度（相对）"
    importance = pd.DataFrame(imp, index=weeks, columns=list(z["features"]))
    masks = sorted(k for k in z.files if k.startswith("mask"))
    active = pd.DataFrame({f"隐藏层 {int(k[4:]) + 1}": z[k].sum(axis=1) for k in masks}, index=weeks)
    return {"track": track, "meta": meta, "importance": importance, "importance_kind": kind, "active": active}


def list_videos(cfg: dict, run_id: str | None = None) -> list:
    d = path(cfg, "results") / "videos"
    if not d.exists():
        return []
    vids = sorted(d.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [v for v in vids if run_id is None or v.name.startswith(run_id)]


# —— 前端用的汇总（只读） ——

def feature_table(cfg: dict, features: dict[str, float]) -> pd.DataFrame:
    """预测存档里的特征快照 → 中文名、所属组、说明、数值。"""
    from qqqnn.features import labels
    from qqqnn.features.registry import FEATURES

    group_of = {f: g for g, fs in cfg["features"]["groups"].items() for f in fs}
    rows = []
    for name, v in features.items():
        c = labels.canonical(name)
        rows.append({"特征": labels.label(name), "组": GROUP_NAMES.get(group_of.get(c, ""), "其他"),
                     "说明": FEATURES[c].description if c in FEATURES else "", "数值": v})
    return pd.DataFrame(rows)


GROUP_NAMES = {"market": "市场", "macro": "宏观", "policy": "政策与日程", "volume": "量价", "calendar": "日历",
               "har": "HAR 波动", "rv5": "5 分钟波动"}


# —— 模型结构卡片：网络里都有什么、各占多少（前端「模型里有什么」页用）——

def save_model_card(cfg: dict, model, X: pd.DataFrame, path) -> dict | None:
    """把主模型的结构写成 JSON。只有带 anatomy() 的模型（神经网络系列）才写。"""
    import json

    if not hasattr(model, "anatomy"):
        return None
    card = {"model": MAIN_MODEL, "created_at": datetime.now().isoformat(timespec="seconds"),
            "train_start": str(X.index[0].date()), "train_end": str(X.index[-1].date()), **model.anatomy(X)}
    path.write_text(json.dumps(card, ensure_ascii=False, indent=1), encoding="utf-8")
    return card


def fit_model_card(cfg: dict, tracker, now: datetime | None = None) -> dict | None:
    """用每周流程同样的数据和固定超参数训练一次主模型，只为写出结构卡片（不做预测、不存档）。"""
    ds = build_dataset(cfg, now or calendar.now_ny())
    fold = live_fold(ds.Y, ds.pred_anchor, cfg)
    pool = _pool(cfg, None)
    tracker.status(stage="训练主模型（只为查看结构）", progress=0.1, **data_range(cfg, ds, True))
    m = make_model(MAIN_MODEL, cfg)
    m.fit(*_rows(ds, fold.train, pool), *_rows(ds, fold.val, pool), tracker, "card")
    return save_model_card(cfg, m, ds.X.loc[fold.train], tracker.dir / "model_card.json")


def latest_model_card(cfg: dict) -> dict | None:
    """最近一次写出的结构卡片（每周训练或 `qqq model-card` 都会写）。"""
    import json

    cards = sorted((path(cfg, "results") / "runs").glob("*/model_card.json"))
    if not cards:
        return None
    card = json.loads(cards[-1].read_text(encoding="utf-8"))
    card["run_id"] = cards[-1].parent.name
    return card


def model_card_tables(cfg: dict, card: dict) -> dict[str, pd.DataFrame]:
    """结构卡片 → 前端表格：输入特征、按组汇总、隐藏神经元、HAR 系数。占比都是 0–1 的小数。"""
    from qqqnn.features import labels
    from qqqnn.features.registry import FEATURES

    group_of = {c: g for g, cs in cfg["features"]["groups"].items() for c in cs}
    heads = card["heads"]
    inp = pd.DataFrame(card["inputs"])
    inp["综合"] = inp[heads].mean(axis=1)
    inp.insert(0, "特征", inp["feature"].map(labels.label))
    inp.insert(1, "组", inp["feature"].map(lambda c: GROUP_NAMES.get(group_of.get(labels.canonical(c), ""), "其他")))
    inp["说明"] = inp["feature"].map(lambda c: FEATURES[c].description if c in FEATURES else "")
    inp = inp.rename(columns={"gate": "闸门"}).sort_values("综合", ascending=False).reset_index(drop=True)
    groups = (inp.groupby("组")[[*heads, "综合"]].sum().assign(特征数=inp.groupby("组").size())
              .sort_values("综合", ascending=False))
    rows = []
    for n in card["neurons"]:
        row = {"层": f"第 {n['layer']} 层", "编号": n["id"], "激活率": n["active_rate"],
               "主要看": "、".join(f"{labels.label(c)} {w:.0%}" for c, w in n["top"])}
        if n.get("serves"):
            row["主要服务"] = max(n["serves"], key=n["serves"].get)
            row.update({f"给{h}": v for h, v in n["serves"].items()})
        rows.append(row)
    out = {"inputs": inp, "groups": groups, "neurons": pd.DataFrame(rows)}
    if card.get("har"):
        coef = pd.Series(card["har"]["coef"])
        out["har"] = pd.DataFrame({"分量": [labels.label(c) for c in coef.index], "系数": coef.to_numpy(),
                                   "占比": (coef.abs() / coef.abs().sum()).to_numpy()})
    return out


def scorecard_summary(cfg: dict) -> dict | None:
    """正式配置（主模型 + 联合训练 + 隐变量 z）的最近一次样本外成绩，以及几个基准，给前端「成绩单」用。"""
    f = path(cfg, "results") / "experiments.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    if "dir_hit_wk" in df and df["dir_hit_wk"].notna().any():
        df = df[df["dir_hit_wk"].notna()]  # 只看日度样本以后的记录（之前的周度结果不可比）
    main = None
    for name in (MAIN_MODEL + "[C]", MAIN_MODEL + "[pool]", MAIN_MODEL):
        rows = df[df["model"] == name]
        if len(rows):
            main = rows.iloc[-1]
            break
    if main is None:
        return None

    def weekly_view(r: dict) -> dict:
        """日度样本：命中率换成「周五 → 下周五」互不重叠的自然周，和永远猜涨公平比较；n_weeks 换成周数。"""
        if pd.isna(r.get("dir_hit_wk", np.nan)):
            return r
        n = r.get("n_wk")
        return {**r, "dir_hit_all": r["dir_hit"], "n_days": r["n_weeks"], "dir_hit": r["dir_hit_wk"],
                "dir_hit_base": r["dir_hit_base_wk"],
                "n_weeks": int(n) if pd.notna(n) and n else int(r["n_weeks"] // 5)}

    base = {}
    for name in ("always_up[pool]", "logistic[pool]", "gbm[pool]", "always_up", "logistic", "gbm"):
        rows = df[df["model"] == name]
        key = name.split("[")[0]
        if len(rows) and key not in base:
            base[key] = weekly_view(rows.iloc[-1].to_dict())
    return {"main": weekly_view(main.to_dict()), "baselines": base}


def report_data(cfg: dict) -> dict:
    """「模型成绩单」页需要的全部数据：主模型与基准的样本外预测、区间自我校正历史、对照实验。"""
    from qqqnn.tracking import list_runs

    runs = list_runs(cfg)
    out: dict = {"summary": scorecard_summary(cfg), "oofs": {}, "aci": None, "ablation": None}
    names = {MAIN_MODEL + "[C]": "神经网络（正式配置）", MAIN_MODEL + "[pool]": "神经网络（正式配置）",
             "logistic[pool]": "逻辑回归", "gbm[pool]": "梯度提升树", "always_up[pool]": "永远猜涨",
             "logistic": "逻辑回归", "gbm": "梯度提升树", "always_up": "永远猜涨"}
    for d in runs:
        for f in d.glob("oof_*.parquet"):
            name = f.stem.removeprefix("oof_")
            label = names.get(name)
            if label and label not in out["oofs"]:
                out["oofs"][label] = pd.read_parquet(f)
        if out["aci"] is None and (d / "aci_history.parquet").exists():
            out["aci"] = (d.name, pd.read_parquet(d / "aci_history.parquet"))
        if out["ablation"] is None and (d / "latent_z.parquet").exists():
            out["ablation"] = {"run": d.name, "z": pd.read_parquet(d / "latent_z.parquet"),
                               "params": pd.read_parquet(d / "latent_params.parquet")
                               if (d / "latent_params.parquet").exists() else None}
    f = path(cfg, "results") / "experiments.csv"
    out["experiments"] = pd.read_csv(f) if f.exists() else None
    return out


def data_status(cfg: dict, today: pd.Timestamp | None = None) -> pd.DataFrame:
    """本地缓存的每个数据序列：起止日期、行数、落后几个交易日、是否需要更新。"""
    today = (today or pd.Timestamp.now()).normalize()
    source_names = {"yahoo": "Yahoo 日线", "fred": "FRED 宏观", "intraday": "5 分钟 K 线", "alpaca": "Alpaca"}
    # 宏观数据按月/按周公布，落后一段时间是正常的
    allowed = {"fred": 45}
    rows = []
    for f in sorted(path(cfg, "data_raw").glob("*/*.parquet")):
        idx = pd.read_parquet(f).index
        if len(idx) == 0:
            continue
        last = pd.Timestamp(idx.max()).normalize()
        lag = max(len(pd.bdate_range(last, today)) - 1, 0)
        limit = allowed.get(f.parent.name, 3)
        rows.append({"来源": source_names.get(f.parent.name, f.parent.name), "序列": f.stem, "行数": len(idx),
                     "起始": str(pd.Timestamp(idx.min()).date()), "最新": str(last.date()),
                     "落后（交易日）": lag, "状态": "✅ 最新" if lag <= limit else "⚠️ 需要更新"})
    return pd.DataFrame(rows)


# —— 神经元开关比例调参（2026-12-10 预先登记，见 DECISIONS.md）——
# 主模型的输入闸门 L1 强度（越大关掉的输入越多）× 隐藏层剪枝阈值（越大剪掉的神经元越多）。
# 选择期 2013–2018 选出冠军，确认期 2019–2023 只跑「冠军 + 现行配置」各一次；保留集不动。

GATE_GRID = [(l1, th) for l1 in (0.01, 0.05, 0.2) for th in (0.05, 0.1, 0.25)]
GATE_CURRENT = (0.05, 0.1)
GATE_STAGES = {"select": (2013, 2018), "confirm": (2019, 2023)}


def _gate_cfg(cfg: dict, l1: float, th: float, years: tuple[int, int]) -> dict:
    import copy

    c = copy.deepcopy(cfg)
    c["models"]["mlp"]["gates"].update(l1_input=l1, l1_hidden=l1, prune_threshold=th)
    c["validation"].update(first_test_year=years[0], last_test_year=years[1])
    return c


def _gate_tag(l1: float, th: float) -> str:
    return f"[l1={l1:g},剪={th:g}]"


def _active_share(run_dir: Path, tag: str, sizes: list[int]) -> list[float]:
    """从训练日志里读出该配置每层平均还开着的神经元比例（各折、各种子平均）。"""
    import json

    acts = []
    for line in (run_dir / "progress.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e.get("kind") == "seed_done" and str(e.get("fold", "")).endswith(tag) and e.get("active"):
            acts.append(e["active"])
    if not acts:
        return []
    return [round(float(np.mean([a[i] for a in acts])) / n, 3) for i, n in enumerate(sizes)]


def run_gate_tuning(cfg: dict, tracker, stage: str, now: datetime | None = None) -> dict:
    """stage = select：9 个组合在选择期各跑一次；confirm：冠军与现行配置在确认期各跑一次。每段只能跑一次。"""
    import json

    f = path(cfg, "results") / "gate_tuning.json"
    rec = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if stage in rec:
        raise RuntimeError(f"{stage} 阶段已经跑过（{f}），按预先登记的规则不能重跑")
    if stage == "confirm" and "select" not in rec:
        raise RuntimeError("先跑 select")
    years = GATE_STAGES[stage]
    ds = build_dataset(cfg, now or calendar.now_ny())
    grid = GATE_GRID if stage == "select" else list(dict.fromkeys([tuple(rec["select"]["champion"]), GATE_CURRENT]))
    sizes = cfg["models"]["mlp"]["hidden"]
    rows = []
    for k, (l1, th) in enumerate(grid):
        sub = SubTracker(tracker, k / len(grid), (k + 1) / len(grid))
        tag = _gate_tag(l1, th)
        c = _gate_cfg(cfg, l1, th, years)
        names = [MAIN_MODEL] + (["always_up"] if k == 0 else [])
        oofs = run_backtest(c, names, sub, ds, notes=f"神经元开关调参 {stage} {tag}", suffix=tag)
        m = scorecard.score(oofs[MAIN_MODEL + tag], ds.Y, cfg["strategy"]["cost_bps"])
        rows.append({"l1": l1, "prune": th, "current": (l1, th) == GATE_CURRENT,
                     "active_share": _active_share(tracker.dir, tag, sizes),
                     **{key: (None if pd.isna(m[key]) else float(m[key])) for key in
                        ("dir_hit_wk", "dir_hit_base_wk", "dir_pvalue", "auc_up_wk", "auc_up", "brier_skill",
                         "vol_mae_log", "auc_crash", "n_wk")}})
        tracker.message(f"{tag}：整周命中 {m['dir_hit_wk']:.1%}（永远猜涨 {m['dir_hit_base_wk']:.1%}，"
                        f"p={m['dir_pvalue']:.3f}），波动误差 {m['vol_mae_log']:.3f}，大跌 AUC {m['auc_crash']:.3f}")
    out = {"years": list(years), "run_id": tracker.run_id, "rows": rows}
    if stage == "select":
        # 冠军：整周方向命中率最高；并列时看全部样本的 Brier 技能。波动与大跌不能比现行配置明显变差。
        cur = next(r for r in rows if r["current"])
        ok = [r for r in rows if r["vol_mae_log"] <= cur["vol_mae_log"] + 0.01
              and r["auc_crash"] >= cur["auc_crash"] - 0.02]
        best = max(ok, key=lambda r: (round(r["dir_hit_wk"], 4), r["brier_skill"]))
        out["champion"] = [best["l1"], best["prune"]]
    else:
        champ = next(r for r in rows if [r["l1"], r["prune"]] == rec["select"]["champion"])
        cur = next(r for r in rows if r["current"])
        out["passed"] = bool(champ["dir_hit_wk"] > champ["dir_hit_base_wk"]
                             and champ["dir_hit_wk"] >= cur["dir_hit_wk"]
                             and champ["vol_mae_log"] <= cur["vol_mae_log"] + 0.01
                             and champ["auc_crash"] >= cur["auc_crash"] - 0.02)
    rec[stage] = out
    f.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


# —— 网络结构调参（2026-12-10 预先登记，见 DECISIONS.md）——
# 候选在「选择期」各跑一次挑冠军，冠军在「确认期」与现行结构再比一次；每段只能跑一次，保留集不动。
# 方向已确认没有预测力，所以按模型真正有用的两项（波动、大跌）评判，方向和 Brier 只要求不明显变差。
ARCH_CANDIDATES: dict[str, dict] = {
    "现行": {},
    "种子10": {"seeds": list(range(10))},      # 集成从 5 个种子加到 10 个（堆叠训练后代价很小）
    "任务塔8": {"head_hidden": 8},              # 三个任务各一个 8 神经元的小输出塔
    "线性旁路": {"skip": True},                 # 输入直接线性连到输出（宽 + 深）
}
ARCH_STAGES = {"select": (2013, 2018), "confirm": (2019, 2023)}
ARCH_TOL = {"vol": 0.002, "crash": 0.005, "brier": 0.002, "dir": 0.01}  # 「不明显变差」的容差
ARCH_GAIN = {"vol": 0.003, "crash": 0.01}                               # 「变好」的最小幅度


def _arch_cfg(cfg: dict, overrides: dict, years: tuple[int, int]) -> dict:
    import copy

    c = copy.deepcopy(cfg)
    c["models"]["mlp"].update(copy.deepcopy(overrides))
    c["validation"].update(first_test_year=years[0], last_test_year=years[1])
    return c


def _arch_verdict(r: dict, cur: dict) -> dict:
    """相对现行结构：是否不变差、是否变好、综合得分（波动每好 0.01 记 1 分，大跌 AUC 每好 0.02 记 1 分）。"""
    t, g = ARCH_TOL, ARCH_GAIN
    no_worse = (r["vol_mae_log"] <= cur["vol_mae_log"] + t["vol"] and r["auc_crash"] >= cur["auc_crash"] - t["crash"]
                and r["brier_skill"] >= cur["brier_skill"] - t["brier"] and r["dir_hit_wk"] >= cur["dir_hit_wk"] - t["dir"])
    better = (r["vol_mae_log"] <= cur["vol_mae_log"] - g["vol"] or r["auc_crash"] >= cur["auc_crash"] + g["crash"])
    score = (cur["vol_mae_log"] - r["vol_mae_log"]) / 0.01 + (r["auc_crash"] - cur["auc_crash"]) / 0.02
    return {"no_worse": bool(no_worse), "better": bool(better), "score": float(score)}


def run_arch_tuning(cfg: dict, tracker, stage: str, now: datetime | None = None) -> dict:
    """stage = select：全部候选在选择期各跑一次；confirm：冠军与现行结构在确认期各跑一次。每段只能跑一次。"""
    import json

    f = path(cfg, "results") / "arch_tuning.json"
    rec = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if stage in rec:
        raise RuntimeError(f"{stage} 阶段已经跑过（{f}），按预先登记的规则不能重跑")
    if stage == "confirm" and "select" not in rec:
        raise RuntimeError("先跑 select")
    if stage == "confirm" and rec["select"].get("champion") is None:
        raise RuntimeError("选择期没有候选通过，没有需要确认的冠军")
    years = ARCH_STAGES[stage]
    ds = build_dataset(cfg, now or calendar.now_ny())
    tags = list(ARCH_CANDIDATES) if stage == "select" else list(dict.fromkeys(["现行", rec["select"]["champion"]]))
    rows = []
    for k, tag in enumerate(tags):
        sub = SubTracker(tracker, k / len(tags), (k + 1) / len(tags))
        suffix = f"[{tag}]"
        c = _arch_cfg(cfg, ARCH_CANDIDATES[tag], years)
        names = [MAIN_MODEL] + (["always_up"] if k == 0 else [])
        t0 = time.time()
        oofs = run_backtest(c, names, sub, ds, notes=f"网络结构调参 {stage} {tag}", suffix=suffix)
        m = scorecard.score(oofs[MAIN_MODEL + suffix], ds.Y, cfg["strategy"]["cost_bps"])
        rows.append({"tag": tag, "overrides": ARCH_CANDIDATES[tag], "seconds": round(time.time() - t0),
                     **{key: (None if pd.isna(m[key]) else float(m[key])) for key in
                        ("dir_hit_wk", "dir_hit_base_wk", "dir_pvalue", "auc_up_wk", "auc_up", "brier_skill",
                         "vol_mae_log", "auc_crash", "n_wk")}})
        tracker.message(f"{tag}：波动误差 {m['vol_mae_log']:.4f}，大跌 AUC {m['auc_crash']:.4f}，"
                        f"Brier 技能 {m['brier_skill']:+.4f}，整周命中 {m['dir_hit_wk']:.1%}")
    cur = next(r for r in rows if r["tag"] == "现行")
    for r in rows:
        r.update(_arch_verdict(r, cur))
    out = {"years": list(years), "run_id": tracker.run_id, "rows": rows}
    if stage == "select":  # 冠军：不变差且变好的候选里综合得分最高；没有就是 None
        ok = [r for r in rows if r["tag"] != "现行" and r["no_worse"] and r["better"]]
        out["champion"] = max(ok, key=lambda r: r["score"])["tag"] if ok else None
    else:
        champ = next(r for r in rows if r["tag"] == rec["select"]["champion"])
        out["passed"] = bool(champ["no_worse"] and champ["better"])
    rec[stage] = out
    f.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def arch_tuning(cfg: dict) -> dict | None:
    """前端用：读取网络结构调参的记录。"""
    import json

    f = path(cfg, "results") / "arch_tuning.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def gate_tuning(cfg: dict) -> dict | None:
    """前端用：读取神经元开关调参的记录。"""
    import json

    f = path(cfg, "results") / "gate_tuning.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


# —— 方向攻关实验（2026-12-10，已结束；候选模型代码已删除，只保留结果读取）——

DIR_NAMES = {"always_up": "永远猜涨", "mlp_har": "当时的主模型", "D1": "只学方向的网络", "D2": "文献变量逻辑回归",
             "D3": "回归收益再取符号", "D4": "浅层梯度提升树", "D5": "GRU 序列模型",
             "D6": "趋势过滤：200 日线上方猜涨，否则听 D1", "D7": "D1–D5 的上涨概率平均"}


def direction_study(cfg: dict) -> dict | None:
    """前端用：读取方向攻关实验的记录。"""
    import json

    f = path(cfg, "results") / "direction_study.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


# —— 自动挖因子与方向候选搜索（2026-12-11 预先登记，规则见 docs/DECISIONS.md）——

def run_mining(cfg: dict, tracker, now: datetime | None = None) -> dict:
    """挖因子：候选 → 只在挖掘期（标签在 mining.end 之前结束）筛选 → configs/mined_features.yaml。"""
    from qqqnn.features import mining
    from qqqnn.features.build import build_daily_features, load_panel
    from qqqnn.targets import make_targets_daily

    now = now or calendar.now_ny()
    panel = load_panel(cfg)
    days = panel["MAIN"].dropna().index
    anchors = calendar.complete_trading_days(days, now)
    Y = make_targets_daily(panel["TARGET"], anchors, calendar.target_ends(anchors), cfg["targets"]["crash_threshold"])
    groups = [g for g in cfg["features"]["enabled_groups"] if g != "mined"]
    existing = build_daily_features(panel, enabled_features(cfg, groups))
    tracker.status(stage="挖因子：计算候选并在挖掘期筛选", progress=0.1)
    res = mining.screen(cfg, panel, Y, existing, log=tracker.message)
    out_dir = path(cfg, "results")
    res["candidates"].to_csv(out_dir / "mining_candidates.csv", index=False, encoding="utf-8")
    mining.save(res)
    mining.register_mined()
    picked = res["picked"][["name", "ic", "t", "p", "bh", "same_sign"]]
    tracker.message("入选因子：\n" + picked.to_string(index=False))
    return {"window": res["window"], "n_weeks": res["n_weeks"], "n_candidates": len(res["candidates"]),
            "n_bh": int(res["candidates"]["bh"].sum()), "picked": picked.to_dict("records")}


_ARCH_VARIANTS = {
    "加宽": {"hidden": [64, 32]},
    "加深": {"hidden": [64, 32, 16]},
    "任务塔8": {"head_hidden": 8},
    "线性旁路": {"skip": True},
    "dropout0.1": {"dropout": 0.1},
    "dropout0.3": {"dropout": 0.3},
    "种子10": {"seeds": list(range(10))},
    "方向权重2": {"loss_weights": {"up": 2.0, "crash": 0.5, "vol": 0.5}},
    "方向权重3": {"loss_weights": {"up": 3.0, "crash": 0.5, "vol": 0.5}},
    "无标签平滑": {"label_smoothing": 0.0},
    "逐日头": {"n_path": 5},
}
NEW_GROUPS = ["mined", "crypto", "fx_risk", "liquidity"]
DIR_CANDIDATES: dict[str, dict] = {
    "现行": {"groups": [], "mlp": {}},
    "+挖掘": {"groups": ["mined"], "mlp": {}},
    "+加密": {"groups": ["crypto"], "mlp": {}},
    "+风险汇率": {"groups": ["fx_risk"], "mlp": {}},
    "+流动性": {"groups": ["liquidity"], "mlp": {}},
    "+全部新组": {"groups": NEW_GROUPS, "mlp": {}},
    **{k: {"groups": [], "mlp": v} for k, v in _ARCH_VARIANTS.items()},
    **{f"+挖掘·{k}": {"groups": ["mined"], "mlp": v} for k, v in _ARCH_VARIANTS.items()},
}
DIR_STAGES = {"select": ("2013", "2018"), "confirm": ("2019", "2023")}
DIR_RULES = {"min_cov": 0.15, "gain": 0.03, "p": 0.05, "tol_vol": 0.002, "tol_crash": 0.005}
DIR_KEYS = ("dir_hit_wk", "dir_hit_base_wk", "dir_pvalue", "auc_up_wk", "cov_conf", "hit_conf", "hit_conf_base",
            "conf_pvalue", "hit_policy", "vol_mae_log", "auc_crash", "brier_skill", "n_wk",
            *[f"hit_h{k}" for k in range(1, 6)], *[f"base_h{k}" for k in range(1, 6)])


def _stage_metrics(cfg: dict, oof: pd.DataFrame, Y: pd.DataFrame) -> dict:
    out = {}
    for stage, (a, b) in DIR_STAGES.items():
        m = scorecard.score(scorecard.period_slice(oof, a, b), Y, cfg["strategy"]["cost_bps"])
        out[stage] = {k: (None if k not in m or pd.isna(m[k]) else float(m[k])) for k in DIR_KEYS}
    return out


def _dir_search_file(cfg: dict) -> Path:
    return path(cfg, "results") / "dir_search.json"


def run_dir_search(cfg: dict, tracker, now: datetime | None = None, only: list[str] | None = None) -> dict:
    """方向候选搜索：每个候选在 2013–2023 回测一次，分别在选段（2013–2018）和确认段（2019–2023）评分。

    可断点续跑：已在 results/dir_search.json 里的候选跳过。冠军只按选段挑，确认段只用来验证（见 dir_verdict）。
    每个候选的回测都写入 experiments.csv，并在 results/postmortem/ 写一份复盘。
    """
    import copy
    import json

    from qqqnn import review

    f = _dir_search_file(cfg)
    rec = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"rows": {}}
    base_groups = [g for g in cfg["features"]["enabled_groups"] if g not in NEW_GROUPS]
    ds = build_dataset(cfg, now or calendar.now_ny(), base_groups + NEW_GROUPS)
    pm_dir = path(cfg, "results") / "postmortem"
    pm_dir.mkdir(parents=True, exist_ok=True)
    oof_dir = path(cfg, "results") / "dir_search_oof"  # 不入库（results/ 下除 experiments.csv、live/ 外都被忽略）
    oof_dir.mkdir(parents=True, exist_ok=True)
    tags = [t for t in (only or list(DIR_CANDIDATES)) if t not in rec["rows"]]
    jobs = (["_gbm"] if "_gbm" not in rec["rows"] else []) + tags
    for k, tag in enumerate(jobs):
        sub = SubTracker(tracker, k / len(jobs), (k + 1) / len(jobs))
        t0 = time.time()
        c = copy.deepcopy(cfg)
        if tag == "_gbm":  # 方向概率与 gbm 平均的事后组合要用；同时跑永远猜涨做对照
            spec, cols, names, suffix = {"groups": [], "mlp": {}}, enabled_features(cfg, base_groups), ["gbm", "always_up"], "[dir]"
        else:
            spec = DIR_CANDIDATES[tag]
            c["models"]["mlp"].update(copy.deepcopy(spec["mlp"]))
            cols = enabled_features(cfg, base_groups + spec["groups"])
            names, suffix = [MAIN_MODEL], f"[dir:{tag}]"
        ds_v = replace(ds, X=ds.X[cols], X_pred=ds.X_pred[cols],
                       extra={a: (Xa[cols], Ya) for a, (Xa, Ya) in ds.extra.items()})
        try:
            oofs = run_backtest(c, names, sub, ds_v, notes=f"方向候选搜索 {tag}", suffix=suffix)
        except Exception as e:  # 单个候选失败不影响其余候选；记录下来，早上复盘
            tracker.message(f"{tag} 失败：{e!r}")
            rec["rows"][tag] = {"error": repr(e)}
            f.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            continue
        for name, oof in oofs.items():
            key = tag if name == MAIN_MODEL + suffix else name.split("[")[0]
            oof.to_parquet(oof_dir / f"{key}.parquet")
            row = {"spec": spec, "seconds": round(time.time() - t0), **_stage_metrics(cfg, oof, ds.Y)}
            rec["rows"][key if tag == "_gbm" else tag] = row
            (pm_dir / f"dir_{key}.md").write_text(
                review.backtest_postmortem(oof, ds.Y, ds.X, f"方向候选 {key}（{tracker.run_id}）"), encoding="utf-8")
        if tag == "_gbm":
            rec["rows"]["_gbm"] = {"done": True}
        s = rec["rows"].get(tag, {}).get("select", {})
        tracker.message(f"{tag}：选段 出手 {s.get('cov_conf') or 0:.0%} 命中 {s.get('hit_conf') or float('nan'):.1%}"
                        f"（永远猜涨 {s.get('hit_conf_base') or float('nan'):.1%}），整周 {s.get('dir_hit_wk') or float('nan'):.1%}")
        f.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    rec["verdict"] = dir_verdict(cfg, rec, ds.Y)
    f.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return rec["verdict"]


def _blend_rows(cfg: dict, rec: dict, Y: pd.DataFrame, champion: str, ranked: list[str]) -> dict:
    """事后组合（不重新训练）：冠军与 gbm 的方向概率平均、选段前 3 名的平均。"""
    oof_dir = path(cfg, "results") / "dir_search_oof"
    rows = {}

    def load(t: str) -> pd.DataFrame | None:
        p = oof_dir / f"{t}.parquet"
        return pd.read_parquet(p) if p.exists() else None

    base = load(champion)
    combos = {}
    g = load("gbm")
    if base is not None and g is not None:
        combos[f"{champion}+gbm"] = [base, g]
    top = [o for o in (load(t) for t in ranked[:3]) if o is not None]
    if len(top) == 3:
        combos["前3平均"] = top
    for name, parts in combos.items():
        o = parts[0].drop(columns=["call", "conf_hi", "conf_lo"], errors="ignore").copy()
        o["p_up"] = np.mean([p["p_up"].reindex(o.index) for p in parts], axis=0)
        o = scorecard.add_calls(o, Y, cfg["confidence"])
        rows[name] = {"spec": {"blend": name}, **_stage_metrics(cfg, o, Y)}
    return rows


def dir_verdict(cfg: dict, rec: dict, Y: pd.DataFrame) -> dict:
    """预先登记的判定。选段：出手 ≥ 15%，波动、大跌不比现行差超过容差；按「出手命中 − 永远猜涨」挑冠军。
    确认段：冠军「出手命中 − 永远猜涨」≥ 3pp 且 p < 0.05，整套规则命中率 ≥ 永远猜涨，波动、大跌不比现行差超过容差。
    """
    r = DIR_RULES
    rows = {t: v for t, v in rec["rows"].items() if "select" in v and not t.startswith("_")}
    cur = rows.get("现行")
    if cur is None:
        return {"champion": None, "reason": "现行候选还没跑完"}

    def edge(v: dict, st: str) -> float:
        m = v[st]
        return (m["hit_conf"] - m["hit_conf_base"]) if m.get("hit_conf") is not None else -1.0

    def ok_select(v: dict) -> bool:
        m, c = v["select"], cur["select"]
        return ((m.get("cov_conf") or 0) >= r["min_cov"] and m["vol_mae_log"] <= c["vol_mae_log"] + r["tol_vol"]
                and m["auc_crash"] >= c["auc_crash"] - r["tol_crash"])

    ranked = sorted((t for t in rows if t in DIR_CANDIDATES and ok_select(rows[t])), key=lambda t: edge(rows[t], "select"),
                    reverse=True)
    if not ranked:
        return {"champion": None, "reason": "选段没有候选满足出手比例与容差"}
    blends = _blend_rows(cfg, rec, Y, ranked[0], ranked)
    rec["rows"].update(blends)
    for t, v in blends.items():
        if ok_select(v) and edge(v, "select") > edge(rows[ranked[0]], "select"):
            ranked.insert(0, t)
            rows[t] = v
    champ = ranked[0]
    m, c = rows[champ]["confirm"], cur["confirm"]
    checks = {
        "出手命中比永远猜涨高 3pp": edge(rows[champ], "confirm") >= r["gain"],
        "p < 0.05": (m.get("conf_pvalue") or 1.0) < r["p"],
        "整套规则命中 ≥ 永远猜涨": (m.get("hit_policy") or 0) >= (m.get("dir_hit_base_wk") or 1),
        "波动不变差": m["vol_mae_log"] <= c["vol_mae_log"] + r["tol_vol"],
        "大跌 AUC 不变差": m["auc_crash"] >= c["auc_crash"] - r["tol_crash"],
    }
    return {"champion": champ, "ranked_select": ranked[:10], "confirm": m, "checks": checks,
            "passed": bool(all(checks.values())),
            "target_63_68": bool(m.get("hit_conf") is not None and m["hit_conf"] >= 0.63)}


def dir_search(cfg: dict) -> dict | None:
    """前端用：读取方向候选搜索的记录。"""
    import json

    f = _dir_search_file(cfg)
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
