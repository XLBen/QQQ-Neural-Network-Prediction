"""仅评价已揭晓的开发周。主分数用统一分位网格。"""

import numpy as np
import pandas as pd

from .contracts import guard


def crps(q, levels, actual):
    q, t, y = np.asarray(q, float), np.asarray(levels, float), np.asarray(actual, float)
    if (
        q.shape != (len(t), len(y))
        or not len(y)
        or not np.isfinite(q).all()
        or not np.isfinite(y).all()
        or np.any(np.diff(q, axis=0) < 0)
        or not np.array_equal(t, np.r_[0.01, np.arange(1, 20) / 20, 0.99])
    ):
        raise ValueError("预测网格不一致或分位数交叉")
    loss = np.maximum(t[:, None] * (y - q), (t[:, None] - 1) * (y - q))
    return float(((loss[1:] + loss[:-1]) * np.diff(t)[:, None]).sum(0).mean())


def fair(draws, actual):
    x = np.sort(np.asarray(draws, float), axis=0)
    n = len(x)
    if n < 2:
        raise ValueError("至少两条独立路径")
    correction = (2 * np.arange(n) + 1 - n) @ x / (n * (n - 1))
    return float((np.abs(x - actual).mean(axis=0) - correction).mean())


def score(pred, truth, cfg):
    guard(pred["target_end"], cfg)
    if (
        truth["times"] != pred["times"]
        or truth["forecast_id"] != pred["forecast_id"]
        or truth["target_end"] != pred["target_end"]
        or not truth["times"]
        or pd.Timestamp(truth["available_at"]) < pd.Timestamp(truth["times"][-1])
    ):
        raise ValueError("真值未就绪或预测不匹配")
    y = np.asarray(truth["log_returns"])
    if len(y) != len(truth["times"]):
        raise ValueError("真值网格长度错误")
    q = np.array(pred["log_quantiles"])
    loss = crps(q, pred["levels"], y)
    lo, hi = truth["grid_min"], truth["grid_max"]
    if not (lo <= y.min() and hi >= y.max()):
        raise ValueError("极值未覆盖实际路径")

    def scalar(key, v):
        return crps(np.array(pred[key])[:, None], pred["levels"], [v])

    return dict(
        forecast_id=pred["forecast_id"],
        truth_id=truth["truth_id"],
        scorer_version=2,
        valid_points=len(y),
        target_end=pred["target_end"],
        week_end=pred["week_end"],
        model_id=pred["model_id"],
        crps=loss,
        grid_brier=float((pred["grid_down"] - float(lo <= np.log1p(cfg["crash"]))) ** 2),
        min_crps=scalar("min_quantiles", lo),
        max_crps=scalar("max_quantiles", hi),
        range_crps=scalar("range_quantiles", hi - lo),
        coverage80=float(((q[2] <= y) & (y <= q[-3])).mean()),
        coverage50=float(((q[5] <= y) & (y <= q[-6])).mean()),
        width80=float((q[-3] - q[2]).mean()),
        brier=float((pred["p_crash"] - float(y[-1] < np.log1p(cfg["crash"]))) ** 2),
    )


def compare(rows, cfg, candidate="M1"):
    """按同一目标周配对，循环分块，分母跨零不报分。"""
    weekly = pd.DataFrame(rows)
    guard(weekly.target_end.max(), cfg)
    weekly = weekly[weekly.week_end].sort_values("target_end")
    table = weekly.pivot(index="target_end", columns="model_id", values="crps")
    aligned = table.reindex(columns=["B0", "B1", candidate, "O"]).dropna()
    n = len(aligned)
    length = cfg["block_length"]
    result = dict(weeks=n, excluded=len(table) - n, skill=None)
    if n < 2 * length:
        return result
    b, h, m, o = aligned.to_numpy().T
    rng = np.random.default_rng(cfg["seed"])
    starts = rng.integers(n, size=(cfg["replicates"], (n + length - 1) // length))
    indices = ((starts[:, :, None] + np.arange(length)) % n).reshape(len(starts), -1)[:, :n]

    def means(x):
        return x[indices].mean(1)

    num, den = means(b - m), means(b - o)
    result.update(
        har_gain=float((h - m).mean()),
        har_lower=float(np.quantile(means(h - m), 0.05)),
        denominator_ci=np.quantile(den, [0.025, 0.975]).tolist(),
    )
    if (b - o).mean() > 0 and result["denominator_ci"][0] > 0:
        result.update(
            skill=float(100 * (b - m).mean() / (b - o).mean()),
            skill_ci=np.quantile(100 * num[den > 0] / den[den > 0], [0.025, 0.975]).tolist(),
            target_lower=float(np.quantile(num - 0.7 * den, 0.05)),
        )
    return result
