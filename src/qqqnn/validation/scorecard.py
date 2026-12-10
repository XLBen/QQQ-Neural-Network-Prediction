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
    "dir_hit", "dir_hit_base", "dir_pvalue", "dir_hit_wk", "dir_hit_base_wk", "auc_up_wk", "n_wk", "train_auc_up", "notes",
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
