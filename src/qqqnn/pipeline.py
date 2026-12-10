"""流程编排：唯一把各模块串起来的地方。CLI 和前端按钮都调用这里。

run_backtest  滚动前推回测 → 样本外预测（OOF）→ 评分卡 → experiments.csv
run_weekly    拉数据 → 复盘已结束的周 → 回测（为 ACI 提供样本外偏差）→ 正式训练 → 预测 → 扇面 → 存档
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from qqqnn import live
from qqqnn.data import calendar, store
from qqqnn.data.sources import fetch_all, load_intraday
from qqqnn.fan import aci, intraday, simulate
from qqqnn.features.build import Dataset, build_dataset
from qqqnn.models.base import make_model
from qqqnn.models.baselines import naive_vol
from qqqnn.tracking import Tracker
from qqqnn.validation import scorecard
from qqqnn.validation.splits import assert_no_holdout, live_fold, walk_forward

MAIN_MODEL = "mlp"
BASELINES = ["always_up", "logistic", "gbm"]


def run_backtest(cfg: dict, models: list[str], tracker, ds: Dataset,
                 unlock_holdout: bool = False, notes: str = "") -> dict[str, pd.DataFrame]:
    folds = walk_forward(ds.Y, cfg, unlock_holdout)
    total, done = len(folds) * len(models), 0
    oofs = {}
    for name in models:
        parts = []
        for fold in folds:
            tracker.status(stage=f"回测 {name}：测试年份 {fold.name}", progress=done / total,
                           model=name, fold=fold.name)
            if not unlock_holdout:
                assert_no_holdout(fold.test, cfg)
            m = make_model(name, cfg)
            m.fit(ds.X.loc[fold.train], ds.Y.loc[fold.train], ds.X.loc[fold.val], ds.Y.loc[fold.val],
                  tracker, fold.name)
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
        if isinstance(tracker, Tracker):
            oof.join(ds.Y).to_parquet(tracker.dir / f"oof_{name}.parquet")
        metrics = scorecard.score(oof, ds.Y, cfg["strategy"]["cost_bps"])
        period = f"{folds[0].name}-{folds[-1].name}"
        scorecard.append_experiment(cfg, tracker.run_id, name, period, metrics, notes)
        tracker.log(kind="model_done", model=name, period=period, **metrics)
        tracker.message(f"{name}：AUC={metrics['auc_up']:.3f}  Brier 技能={metrics['brier_skill']:+.4f}  "
                        f"波动率误差={metrics['vol_mae_log']:.3f}（朴素 {metrics['vol_mae_naive']:.3f}）")
    return oofs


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


def _fan(cfg: dict, ds: Dataset, monday: pd.Timestamp, pred: pd.Series, cal: dict) -> tuple[dict, float]:
    f = cfg["fan"]
    cutoff = ds.pred_anchor
    daily = store.load(cfg, "yahoo", "QQQ")
    daily = daily[daily.index <= cutoff]
    bars = load_intraday(cfg)
    if bars is not None:
        bars = bars[bars.index.normalize() <= cutoff]
    S0 = float(bars["Close"].iloc[-1]) if bars is not None and len(bars) else float(daily["Close"].iloc[-1])
    shares_slot = intraday.slot_shares(bars, cutoff) if bars is not None else np.ones(78) / 78
    s_on = intraday.overnight_share(daily, cutoff, f["overnight_lookback_years"])
    grid = simulate.week_grid(monday)
    shares = simulate.step_shares(grid, shares_slot, s_on, f["fomc_multiplier"])
    paths = simulate.simulate_paths(S0, pred["p_up"], pred["vol"], cal["kappa"], cal["s_res"], shares,
                                    f["student_t_df"], f["n_paths"])
    fan = simulate.fan_summary(grid, paths, f["quantiles"], f["n_sample_paths"])
    fan.update(S0=S0, overnight_share=s_on, slot_shares=np.round(shares_slot, 5).tolist())
    return fan, S0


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
        cal = _calibrate(cfg, oofs[MAIN_MODEL], ds.Y)
        cal["history"].to_parquet(tracker.dir / "aci_history.parquet")
        tracker.message(f"ACI：原始 80% 区间覆盖率 {cal['raw_coverage']:.1%}，校准后 {cal['aci_coverage']:.1%}，"
                        f"宽度系数 κ={cal['kappa']:.2f}")

        tracker.status(stage="正式训练（全部历史）", progress=0.95)
        fold = live_fold(ds.Y, ds.pred_anchor, cfg)
        preds = {}
        for name in [MAIN_MODEL, *BASELINES]:
            m = make_model(name, cfg)
            m.fit(ds.X.loc[fold.train], ds.Y.loc[fold.train], ds.X.loc[fold.val], ds.Y.loc[fold.val],
                  tracker, "live")
            preds[name] = m.predict(ds.X_pred).iloc[0]
        p = preds[MAIN_MODEL]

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
