"""流程编排：唯一把各模块串起来的地方。CLI 和前端按钮都调用这里。

run_backtest  滚动前推回测 → 样本外预测（OOF）→ 评分卡 → experiments.csv
run_ablation  对照实验 A（市场+宏观）/ B（+政策代理）/ C（+隐变量 z）
run_weekly    拉数据 → 复盘已结束的周 → 回测（为 ACI 提供样本外偏差）→ 正式训练 → 预测 → 扇面 → 存档
"""

from __future__ import annotations

import os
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

MAIN_MODEL = "mlp_gated"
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

    import qqqnn.models.nn  # noqa: F401  先导入（它在导入时设定线程数），再覆盖为每进程的线程数
    torch.set_num_threads(int(cfg.get("compute", {}).get("threads_per_worker", 1)))
    _W.update(cfg=cfg, ds=ds, tracker=WorkerTracker(Path(run_dir) if run_dir else None))


def _fit_fold(base_name: str, fold, pool: bool, tag: str) -> pd.DataFrame:
    cfg, ds, tracker = _W["cfg"], _W["ds"], _W["tracker"]
    m = make_model(base_name, cfg)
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
        oof = pd.concat(preds[k * len(folds):(k + 1) * len(folds)])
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
    hist = aci.run_aci(records, f["target_coverage"], f["aci_gamma"], M)
    alpha = hist.attrs["next_alpha"]
    return {"s_res": s_res, "alpha": alpha, "kappa": aci.kappa_from_alpha(alpha, f["target_coverage"], M),
            "raw_coverage": float(1 - hist["raw_miss"].mean()), "aci_coverage": float(1 - hist["miss"].mean()),
            "M": M, "history": hist}


def _fan_inputs(cfg: dict, cutoff: pd.Timestamp, monday: pd.Timestamp) -> dict:
    """扇面模拟的全部输入（日内占比、隔夜占比、FOMC/CPI 倍数、时间网格、起点价）。只用 cutoff 及之前的数据。"""
    f = cfg["fan"]
    daily = store.load(cfg, "yahoo", "QQQ")
    daily = daily[daily.index <= cutoff]
    bars = load_intraday(cfg)
    if bars is not None:
        bars = bars[bars.index.normalize() <= cutoff]
    S0 = float(bars["Close"].iloc[-1]) if bars is not None and len(bars) else float(daily["Close"].iloc[-1])
    fomc = calendar.fomc_days()
    if bars is not None:
        shares_slot = intraday.slot_shares(bars, cutoff, f["intraday_lookback_years"], fomc)
        fomc_mult, fomc_n = intraday.fomc_multiplier(bars, cutoff, fomc, fallback=f["fomc_multiplier_fallback"])
    else:
        shares_slot, fomc_mult, fomc_n = np.ones(78) / 78, f["fomc_multiplier_fallback"], 0
    s_on = intraday.overnight_share(daily, cutoff, f["overnight_lookback_years"])
    cpi_mult, cpi_n = intraday.gap_multiplier(daily, cutoff, calendar.cpi_days(), f["cpi_multiplier_fallback"],
                                              f["cpi_lookback_years"])
    grid = simulate.week_grid(monday)
    return {"S0": S0, "grid": grid, "shares": simulate.step_shares(grid, shares_slot, s_on, fomc_mult, cpi_mult),
            "meta": dict(overnight_share=s_on, slot_shares=np.round(shares_slot, 5).tolist(),
                         fomc_multiplier=fomc_mult, fomc_events=fomc_n, cpi_multiplier=cpi_mult, cpi_events=cpi_n)}


def _paths(cfg: dict, inp: dict, p_up: float, vol: float, kappa: float, s_res: float, S0: float) -> np.ndarray:
    f = cfg["fan"]
    return simulate.simulate_paths(S0, p_up, vol, kappa, s_res, inp["shares"], f["student_t_df"], f["n_paths"])


def _fan(cfg: dict, ds: Dataset, monday: pd.Timestamp, pred: pd.Series, cal: dict) -> tuple[dict, float]:
    f = cfg["fan"]
    inp = _fan_inputs(cfg, ds.pred_anchor, monday)
    S0 = inp["S0"]
    paths = _paths(cfg, inp, pred["p_up"], pred["vol"], cal["kappa"], cal["s_res"], S0)
    fan = simulate.fan_summary(inp["grid"], paths, f["quantiles"], f["n_sample_paths"])
    fan.update(S0=S0, scenarios=simulate.scenarios(paths, S0), **inp["meta"])
    return fan, S0


def backfill_scenario(cfg: dict, monday: pd.Timestamp) -> dict | None:
    """给早于「情景收束」功能的存档周补算情景，写入新文件 scenario.json。

    只用存档里的预测参数和截止日之前的数据，确定性地重新模拟；prediction.json、fan.json 不动。
    """
    w = live.load_week(cfg, monday)
    p = w["prediction"]
    if p is None or (w["fan"] or {}).get("scenarios") or live.week_scenario(cfg, monday) is not None:
        return None
    inp = _fan_inputs(cfg, pd.Timestamp(p["cutoff"]), pd.Timestamp(monday))
    paths = _paths(cfg, inp, p["p_up"], p["vol"], p["kappa"], p["s_res"], p["S0"])
    sc = simulate.scenarios(paths, p["S0"])
    sc["backfilled"] = True
    live.save_scenario(cfg, monday, sc)
    return sc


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


def main_track_record(cfg: dict) -> dict | None:
    """主模型最近一次全量回测的方向命中率（情景收束的历史可信度），供前端展示。"""
    f = path(cfg, "results") / "experiments.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    if "dir_hit" not in df:
        return None
    df = df[df["model"].isin([MAIN_MODEL, MAIN_MODEL + "[pool]"]) & df["dir_hit"].notna()]
    if df.empty:
        return None
    r = df.iloc[-1]
    return {"model": r["model"], "period": r["period"], "n_weeks": int(r["n_weeks"]),
            "dir_hit": float(r["dir_hit"]), "dir_hit_base": float(r["dir_hit_base"])}


def backfill_all(cfg: dict, tracker=None) -> int:
    """给所有缺少情景的存档周补算 scenario.json。"""
    n = 0
    for monday in live.list_weeks(cfg):
        if backfill_scenario(cfg, monday) is not None:
            n += 1
            if tracker is not None:
                tracker.message(f"补算 {monday.date()} 这一周的情景收束（只用当时的存档参数）")
    return n


def review_completed(cfg: dict, now: datetime, tracker) -> list[dict]:
    qqq = store.load(cfg, "yahoo", "QQQ")
    anchors = calendar.complete_week_anchors(qqq.index, now)
    out = []
    for monday in live.list_weeks(cfg):
        r = live.review_week(cfg, monday, qqq["Adj Close"], anchors, load_intraday(cfg))
        if r:
            tracker.message(f"复盘 {monday.date()} 这一周：实际 {r['actual_return']:+.2%}，"
                            f"{'落在' if r['in_weekly_80'] else '跑出'} 80% 区间")
            out.append(r)
    return out


def run_weekly(cfg: dict, now: datetime | None = None, fetch: bool = True) -> str:
    now = now or calendar.now_ny()
    tracker = Tracker(cfg, "weekly")
    try:
        if fetch:
            tracker.status(stage="下载数据", progress=0.0)
            fetch_all(cfg, tracker.message)
        backfill_all(cfg, tracker)
        review_completed(cfg, now, tracker)
        ds = build_dataset(cfg, now)
        expected_anchor, monday = calendar.target_week(now)
        if ds.pred_anchor != expected_anchor:
            raise RuntimeError(f"数据只更新到 {ds.pred_anchor.date()}，而上一个交易周应结束于 "
                               f"{expected_anchor.date()}；请稍后数据源更新后再试")
        tracker.status(cutoff=str(ds.pred_anchor.date()), target_week=str(monday.date()))
        if live.exists(cfg, monday):
            tracker.message(f"{monday.date()} 这一周的预测已存在，无需重复训练")
            tracker.close(ok=True)
            return tracker.run_id
        tracker.message(f"训练截止 {ds.pred_anchor.date()} 收盘，预测 {monday.date()} 这一周；"
                        f"样本 {len(ds.X)} 周，特征 {ds.X.shape[1]} 个")
        oofs = run_backtest(cfg, [MAIN_MODEL, *BASELINES], tracker, ds, notes="weekly")
        lcfg = cfg["models"]["latent"]
        oof_main = oofs[MAIN_MODEL]
        if lcfg["enabled"]:
            # ACI 要用「修正后」的样本外预测，才与实际发布的预测一致
            oof_main, _ = latent.nested_correct(oof_main, ds.Y, lcfg)
        cal = _calibrate(cfg, oof_main, ds.Y)
        cal["history"].to_parquet(tracker.dir / "aci_history.parquet")
        tracker.message(f"ACI：原始 80% 区间覆盖率 {cal['raw_coverage']:.1%}，校准后 {cal['aci_coverage']:.1%}，"
                        f"宽度系数 κ={cal['kappa']:.2f}")

        tracker.status(stage="正式训练（全部历史）", progress=0.95, **data_range(cfg, ds, True),
                       data_cursor=str(ds.Y.index[-1].date()))
        fold = live_fold(ds.Y, ds.pred_anchor, cfg)
        pool = _pool(cfg, None)
        preds = {}
        for name in [MAIN_MODEL, *BASELINES]:
            m = make_model(name, cfg)
            m.fit(*_rows(ds, fold.train, pool), *_rows(ds, fold.val, pool), tracker, "live")
            preds[name] = m.predict(ds.X_pred).iloc[0]
        raw = preds[MAIN_MODEL]
        p, latent_info = raw, None
        if lcfg["enabled"]:
            p, latent_info = _apply_latent(cfg, oofs[MAIN_MODEL], ds.Y, raw)
            tracker.message(f"隐变量 z：{latent_info['z']}，上涨概率 {raw['p_up']:.1%} → {p['p_up']:.1%}，"
                            f"波动 {raw['vol']:.2%} → {p['vol']:.2%}")

        tracker.status(stage="生成扇面", progress=0.98)
        fan, S0 = _fan(cfg, ds, monday, p, cal)
        lo, hi = aci.band(p["p_up"], p["vol"], 1 - cfg["fan"]["target_coverage"], cal["M"], cal["kappa"])
        prediction = {
            "week": str(monday.date()), "cutoff": str(ds.pred_anchor.date()),
            "created_at": datetime.now().isoformat(timespec="seconds"), "run_id": tracker.run_id,
            "model": MAIN_MODEL, "p_up": float(p["p_up"]), "p_crash": float(p["p_crash"]),
            "vol": float(p["vol"]), "p_up_std": float(p["p_up_std"]), "S0": S0,
            "kappa": cal["kappa"], "alpha": cal["alpha"], "s_res": cal["s_res"],
            "weekly_band80": [float(lo), float(hi)],
            "raw": {c: float(raw[c]) for c in ("p_up", "p_crash", "vol")},
            "latent": latent_info,
            "baselines": {k: {c: float(v[c]) for c in ("p_up", "p_crash", "vol")} for k, v in preds.items()},
            "features": {k: (None if pd.isna(v) else float(v)) for k, v in ds.X_pred.iloc[0].items()},
        }
        live.save_prediction(cfg, monday, prediction, fan)
        tracker.message(f"✅ 已存档 {monday.date()} 这一周：上涨概率 {p['p_up']:.1%}，"
                        f"预测波动 {p['vol']:.2%}，大跌概率 {p['p_crash']:.1%}")
        tracker.close(ok=True)
    except Exception as e:
        tracker.message(f"❌ 失败：{e!r}")
        tracker.close(ok=False, error=repr(e))
        raise
    return tracker.run_id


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

    rng = np.random.default_rng(0)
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
    close = store.load(cfg, "yahoo", "QQQ")["Close"]
    rng = np.random.default_rng(0)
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
        alpha = float(np.clip(alpha + gamma * ((1 - target) - float(miss)), aci.ALPHA_MIN, aci.ALPHA_MAX))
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
    ds = build_dataset(cfg, now)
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
    """本周预测在历史样本外预测中的分位（0–1），例如波动率 0.93 = 高于 93% 的历史周。"""
    from qqqnn.tracking import list_runs

    for d in list_runs(cfg):
        for name in (MAIN_MODEL + "[pool]", MAIN_MODEL):
            f = d / f"oof_{name}.parquet"
            if f.exists():
                o = pd.read_parquet(f)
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
