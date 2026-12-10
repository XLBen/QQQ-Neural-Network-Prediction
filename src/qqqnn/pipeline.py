"""流程编排：唯一把各模块串起来的地方。CLI 和前端按钮都调用这里。

run_backtest  滚动前推回测 → 样本外预测（OOF）→ 评分卡 → experiments.csv
run_ablation  对照实验 A（市场+宏观）/ B（+政策代理）/ C（+隐变量 z）
run_weekly    拉数据 → 复盘已结束的周 → 回测（为 ACI 提供样本外偏差）→ 正式训练 → 预测 → 扇面 → 存档
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime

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
from qqqnn.tracking import Tracker
from qqqnn.validation import scorecard
from qqqnn.validation.splits import assert_no_holdout, live_fold, walk_forward

MAIN_MODEL = "mlp"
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


def run_backtest(cfg: dict, models: list[str], tracker, ds: Dataset,
                 unlock_holdout: bool = False, notes: str = "", suffix: str = "",
                 record: bool = True, pool: bool | None = None) -> dict[str, pd.DataFrame]:
    """suffix 用于区分同一模型的不同配置（如对照实验的 [A]/[B]）；record=False 时不写评分卡。

    pool：是否多资产联合训练（None 表示按配置）。测试永远只在 QQQ 上做。
    """
    pool = _pool(cfg, pool)
    folds = walk_forward(ds.Y, cfg, unlock_holdout)
    total, done = len(folds) * len(models), 0
    oofs = {}
    for base_name in models:
        name = base_name + suffix
        parts = []
        for fold in folds:
            tag = fold.name + suffix
            tracker.status(stage=f"回测 {name}：测试年份 {fold.name}", progress=done / total,
                           model=name, fold=tag)
            if not unlock_holdout:
                assert_no_holdout(fold.test, cfg)
            m = make_model(base_name, cfg)
            m.fit(*_rows(ds, fold.train, pool), *_rows(ds, fold.val, pool), tracker, tag)
            pred = m.predict(ds.X.loc[fold.test])
            ytr = ds.Y.loc[fold.train.union(fold.val)]
            pred["base_up"] = ytr["y_up"].mean()
            pred["naive_vol"] = naive_vol(ds.X.loc[fold.test], float(ytr["y_vol"].median()))
            parts.append(pred)
            fold_metrics = scorecard.score(pred, ds.Y, cfg["strategy"]["cost_bps"])
            tracker.log(kind="fold_done", model=name, fold=fold.name, **fold_metrics)
            done += 1
        oof = pd.concat(parts)
        oofs[name] = oof
        if record:
            _record(cfg, tracker, name, oof, ds.Y, f"{folds[0].name}-{folds[-1].name}", notes)
    return oofs


def _record(cfg: dict, tracker, name: str, oof: pd.DataFrame, Y: pd.DataFrame, period: str, notes: str) -> dict:
    """保存 OOF、写评分卡、打日志。"""
    if isinstance(tracker, Tracker):
        oof.join(Y).to_parquet(tracker.dir / f"oof_{name}.parquet")
    metrics = scorecard.score(oof, Y, cfg["strategy"]["cost_bps"])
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
    oof_a = run_backtest(cfg, [MAIN_MODEL], tracker, ds_a, suffix="[A]", record=False)[MAIN_MODEL + "[A]"]
    oof_b = run_backtest(cfg, [MAIN_MODEL], tracker, ds, suffix="[B]", record=False)[MAIN_MODEL + "[B]"]
    tracker.status(stage="拟合隐变量 z（逐年滚动）")
    lcfg = cfg["models"]["latent"]
    oof_c, params = latent.nested_correct(oof_b, ds.Y, lcfg)
    if isinstance(tracker, Tracker):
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

        tracker.status(stage="正式训练（全部历史）", progress=0.95)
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
