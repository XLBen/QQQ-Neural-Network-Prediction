"""仅评价已揭晓的开发周。主分数用统一分位网格。"""

import numpy as np
import pandas as pd

from .contracts import guard
from .inference import tests as paired_tests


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


def kernel_score(paths, actual, bandwidths):
    """高斯核经验分布得分，距离按有效点数归一。越低越好。"""
    x, y = np.asarray(paths, float), np.asarray(actual, float)
    if (
        x.ndim != 2
        or not x.size
        or x.shape[1:] != y.shape
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("联合路径无效")
    norm = np.sum(x * x, axis=1)
    d = np.maximum(norm[:, None] + norm - 2 * x @ x.T, 0) / len(y)
    obs = np.mean((x - y) ** 2, axis=1)
    scores = []
    for h in bandwidths:
        if h <= 0:
            raise ValueError("核带宽必须为正")
        scores.append(
            0.5 + 0.5 * np.exp(-d / (2 * h * h)).mean() - np.exp(-obs / (2 * h * h)).mean()
        )
    return float(np.mean(scores))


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
    mask = np.asarray(truth.get("observed", [True] * len(y)))
    if mask.shape != y.shape or mask.dtype.kind != "b" or not mask[-1]:
        raise ValueError("无效的成交观测掩码")
    loss = crps(q[:, mask], pred["levels"], y[mask])
    lo, hi = truth["grid_min"], truth["grid_max"]
    if not (lo <= y.min() and hi >= y.max()):
        raise ValueError("极值未覆盖实际路径")

    def scalar(key, v):
        return crps(np.array(pred[key])[:, None], pred["levels"], [v])

    q = q[:, mask]
    y = y[mask]
    return dict(
        forecast_id=pred["forecast_id"],
        truth_id=truth["truth_id"],
        scorer_version=4,
        kernel=kernel_score(np.asarray(pred["joint_paths"])[:, mask], y, cfg["kernel_bandwidths"]),
        skipped_points=int((~mask).sum()),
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
    # 只有完整连续周才允许循环分块。隔离周不可把相距数月的观测拼成相邻周。
    weeks = pd.DatetimeIndex(aligned.index).to_period("W-FRI").asi8
    shape = (cfg["replicates"], (n + length - 1) // length)
    result["har_gain"] = float((h - m).mean())
    if np.any(np.diff(weeks) != 1):
        result["warning"] = "共同评分周不连续，暂停循环分块推断与偏差分"
        return result
    result.update(paired_tests(b, h, m, o, cfg["hac_lags"]))
    sensitivity = {}
    for size in cfg["sensitivity_blocks"]:
        if n >= 2 * size:
            r = np.random.default_rng(cfg["seed"])
            heads = r.integers(n, size=(cfg["replicates"], (n + size - 1) // size))
            idx = ((heads[:, :, None] + np.arange(size)) % n).reshape(len(heads), -1)[:, :n]
            sensitivity[str(size)] = np.quantile((h - m)[idx].mean(1), [0.025, 0.975]).tolist()
    result["har_block_ci"] = sensitivity
    starts = rng.integers(n, size=shape)
    indices = ((starts[:, :, None] + np.arange(length)) % n).reshape(len(starts), -1)[:, :n]

    def means(x):
        return x[indices].mean(1)

    num, den = means(b - m), means(b - o)
    result.update(
        har_gain=float((h - m).mean()),
        har_lower=float(np.quantile(means(h - m), 0.05)),
        denominator_ci=np.quantile(den, [0.025, 0.975]).tolist(),
    )
    if (
        (b - o).mean() > 0
        and result["denominator_ci"][0] > 0
        and result["fieller"]["kind"] == "有界"
    ):
        result.update(
            skill=float(100 * (b - m).mean() / (b - o).mean()),
            skill_ci=result["fieller"]["intervals"][0],
            target_lower=float(np.quantile(num - 0.7 * den, 0.05)),
        )
    return result
