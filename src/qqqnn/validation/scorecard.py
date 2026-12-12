"""评分卡：所有模型用同一套指标比较。结果追加到 results/experiments.csv。"""

from __future__ import annotations

import csv
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from qqqnn.config import path

COLUMNS = [
    "time", "run_id", "model", "period", "n_weeks",
    "auc_up", "brier_up", "brier_base", "brier_skill",
    "vol_mae_log", "vol_mae_naive", "auc_crash",
    "strat_sharpe", "bh_sharpe", "strat_maxdd", "bh_maxdd",
    "dir_hit", "dir_hit_base", "dir_pvalue", "dir_hit_wk", "dir_hit_base_wk", "auc_up_wk", "n_wk", "train_auc_up",
    # 有把握才出手（add_calls）：出手比例、出手时命中率、同期永远猜涨的命中率、单侧二项检验 p 值、
    # 「只在有把握看跌时判跌，其余判涨」这一整套规则的全体命中率
    "cov_conf", "hit_conf", "hit_conf_base", "conf_pvalue", "hit_policy",
    # 逐日走向（周五锚点 → 下周第 k 个交易日收盘相对周五收盘）：命中率与永远猜涨
    *[f"hit_h{k}" for k in range(1, 6)], *[f"base_h{k}" for k in range(1, 6)],
    "notes",
]


def _maxdd(equity: pd.Series) -> float:
    return float((equity / equity.cummax() - 1).min())


def _sharpe(r: pd.Series) -> float:
    return float(r.mean() / r.std() * np.sqrt(52)) if r.std() > 0 else 0.0


def strategy_returns(p_up: pd.Series, y_ret: pd.Series, cost_bps: float) -> pd.Series:
    """简单择时策略：预测上涨概率 > 0.5 则持有下一周，否则空仓；每次切换扣成本。"""
    pos = (p_up > 0.5).astype(float)
    turn = pos.diff().abs().fillna(pos.iloc[0])
    return pos * y_ret - turn * cost_bps / 1e4


def dir_pvalue(p_up: pd.Series, y_up: pd.Series) -> float:
    """方向命中率是否显著高于「永远猜涨」：单侧配对二项检验（McNemar 精确版）。

    只有模型判「跌」的周两者才不同：猜对（真跌）记 b，猜错（其实涨了）记 c；H0 下 b ~ Binom(b+c, 0.5)。
    """
    from scipy.stats import binom

    down = p_up <= 0.5
    b = int((down & (y_up == 0)).sum())
    c = int((down & (y_up == 1)).sum())
    return float(binom.sf(b - 1, b + c, 0.5)) if b + c else 1.0


def add_calls(oof: pd.DataFrame, Y: pd.DataFrame, conf: dict) -> pd.DataFrame:
    """有把握才出手：call = 1（有把握看涨）/ -1（有把握看跌）/ 0（不确定）。

    阈值只用「此前」互不重叠整周上的 p_up 分布（扩张窗口分位数，至少 min_history 周）：
    p_up ≥ 过去 hi_q 分位 → 看涨；p_up ≤ 过去 lo_q 分位且 < 0.5 → 看跌。不看任何标签，所以不会泄漏。
    """
    y = Y.loc[oof.index]
    wk = (y["week_end"] == 1).to_numpy() if "week_end" in y else np.ones(len(y), dtype=bool)
    s = oof.loc[wk, "p_up"]
    ex = s.expanding(conf["min_history"])

    def thr(q: float) -> pd.Series:
        return ex.quantile(q).reindex(oof.index).ffill().shift(1)

    hi, lo = thr(conf["hi_q"]), thr(conf["lo_q"])
    p = oof["p_up"]
    call = np.where(p >= hi, 1.0, np.where((p <= lo) & (p < 0.5), -1.0, 0.0))
    return oof.assign(call=call, conf_hi=hi, conf_lo=lo)


def _conf_metrics(o: pd.DataFrame, yy: pd.DataFrame) -> dict:
    from scipy.stats import binom

    out: dict = {}
    if "call" in o and len(o):
        up = yy["y_up"].astype(bool).to_numpy()
        call = o["call"].to_numpy()
        made = call != 0
        right = ((call == 1) & up) | ((call == -1) & ~up)
        base = float(up.mean())
        k, n = int(right[made].sum()), int(made.sum())
        out.update(cov_conf=float(made.mean()), hit_conf=float(k / n) if n else np.nan, hit_conf_base=base,
                   conf_pvalue=float(binom.sf(k - 1, n, base)) if n else np.nan,
                   hit_policy=float(np.where(call == -1, ~up, up).mean()))
    for k in range(1, 6):
        if f"p_h{k}" in o and f"y_up_h{k}" in yy:
            ok = yy[f"y_up_h{k}"].notna().to_numpy()
            yk = yy[f"y_up_h{k}"].to_numpy()[ok]
            out[f"hit_h{k}"] = float(((o[f"p_h{k}"].to_numpy()[ok] > 0.5) == (yk == 1)).mean()) if ok.any() else np.nan
            out[f"base_h{k}"] = float(yk.mean()) if ok.any() else np.nan
    return out


def period_slice(oof: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """取出测试年份 start–end（含两端）的样本外预测。"""
    y = oof.index.year
    return oof[(y >= int(start)) & (y <= int(end))]


def score(oof: pd.DataFrame, Y: pd.DataFrame, cost_bps: float) -> dict:
    """oof：样本外预测（p_up, p_crash, vol, base_up, naive_vol），索引为周锚点。"""
    y = Y.loc[oof.index]
    brier = float(((oof["p_up"] - y["y_up"]) ** 2).mean())
    brier_base = float(((oof["base_up"] - y["y_up"]) ** 2).mean())
    strat = strategy_returns(oof["p_up"], y["y_ret"], cost_bps)
    bh = y["y_ret"]
    return {
        "n_weeks": len(oof),
        "auc_up": float(roc_auc_score(y["y_up"], oof["p_up"])) if y["y_up"].nunique() > 1 else np.nan,
        "brier_up": brier,
        "brier_base": brier_base,
        "brier_skill": 1 - brier / brier_base,
        "vol_mae_log": float((np.log(oof["vol"]) - np.log(y["y_vol"])).abs().mean()),
        "vol_mae_naive": float((np.log(oof["naive_vol"]) - np.log(y["y_vol"])).abs().mean()),
        "auc_crash": float(roc_auc_score(y["y_crash"], oof["p_crash"])) if y["y_crash"].nunique() > 1 else np.nan,
        "strat_sharpe": _sharpe(strat),
        "bh_sharpe": _sharpe(bh),
        "strat_maxdd": _maxdd((1 + strat).cumprod()),
        "bh_maxdd": _maxdd((1 + bh).cumprod()),
        # 情景收束的方向命中率：p_up > 0.5 判为偏涨；对照「永远猜涨」
        "dir_hit": float(((oof["p_up"] > 0.5) == y["y_up"].astype(bool)).mean()),
        "dir_hit_base": float(y["y_up"].mean()),
        **_week_metrics(oof, y),
    }


def _week_metrics(oof: pd.DataFrame, y: pd.DataFrame) -> dict:
    """日度样本：只取「周五 → 下周五」的完整自然周（互不重叠）算命中率和显著性，与永远猜涨公平比较。

    周度样本时这些行就是全部行。dir_pvalue 一律只在互不重叠的行上算，避免重叠样本夸大显著性。
    """
    wk = y["week_end"] == 1 if "week_end" in y else pd.Series(True, index=y.index)
    o, yy = oof[wk.to_numpy()], y[wk]
    if len(o) == 0:
        return {"dir_pvalue": np.nan, "dir_hit_wk": np.nan, "dir_hit_base_wk": np.nan, "auc_up_wk": np.nan, "n_wk": 0}
    return {
        "dir_pvalue": dir_pvalue(o["p_up"], yy["y_up"]),
        "dir_hit_wk": float(((o["p_up"] > 0.5) == yy["y_up"].astype(bool)).mean()),
        "dir_hit_base_wk": float(yy["y_up"].mean()),
        "auc_up_wk": float(roc_auc_score(yy["y_up"], o["p_up"])) if yy["y_up"].nunique() > 1 else np.nan,
        "n_wk": int(len(o)),
        **_conf_metrics(o, yy),
    }


def append_experiment(cfg: dict, run_id: str, model: str, period: str, metrics: dict, notes: str = "") -> None:
    f = path(cfg, "results") / "experiments.csv"
    new = not f.exists()
    row = {"time": datetime.now().isoformat(timespec="seconds"), "run_id": run_id,
           "model": model, "period": period, "notes": notes, **metrics}
    if not new and f.open(encoding="utf-8").readline().strip().split(",") != COLUMNS:
        pd.read_csv(f).reindex(columns=COLUMNS).to_csv(f, index=False)  # 新增指标列：旧行留空
    with f.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items() if k in COLUMNS})


def calibration_table(p: pd.Series, y: pd.Series, bins: int = 10) -> pd.DataFrame:
    """校准曲线数据：按预测概率分组，比较平均预测与实际频率。"""
    q = pd.qcut(p, bins, duplicates="drop")
    return pd.DataFrame({"pred": p, "actual": y}).groupby(q, observed=True).agg(
        pred=("pred", "mean"), actual=("actual", "mean"), n=("actual", "size")
    ).reset_index(drop=True)
