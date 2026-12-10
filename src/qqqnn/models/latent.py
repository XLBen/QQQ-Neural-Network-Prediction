"""隐变量 z：用模型过去的**样本外**偏差，推断市场里「看不见的力量」，并修正下一次预测。

对每个任务（上涨、大跌、波动率）维护一个一维隐状态，它就是一个最小的循环单元：

    z_t = λ·z_{t-1} + (1−λ)·e_{t-1}          e = 实际 − 预测（波动率用对数）
    修正：logit(p') = logit(p) + β·z_t       （波动率：log σ' = log σ + β·z_t）

- λ 控制记忆长度（λ=0 只看上一周，λ=0.9 约看 10 周），β 控制修正力度
- 每个任务只有 2 个参数：符合「更新越频繁的部分自由度越小」的原则，几乎不会过拟合
- 训练（拟合 λ、β）用的偏差全部来自滚动前推的样本外预测；
  回测时再套一层滚动：第 Y 年的 λ、β 只用 Y 年以前的样本外偏差拟合（nested walk-forward）
- e_{t-1} 是上一周的偏差，在本周锚点收盘时已经知道，不含未来信息
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

TASKS = ("up", "crash", "vol")
EPS = 1e-4


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def residuals(pred: pd.DataFrame, Y: pd.DataFrame) -> pd.DataFrame:
    y = Y.loc[pred.index]
    return pd.DataFrame({
        "up": y["y_up"] - pred["p_up"],
        "crash": y["y_crash"] - pred["p_crash"],
        "vol": np.log(y["y_vol"]) - np.log(pred["vol"]),
    }, index=pred.index)


def state(e: pd.Series, lam: float, z0: float = 0.0) -> pd.Series:
    """z_t 只用 t 之前的偏差。返回与 e 同索引的序列，以及最后一步之后的下一个状态（attrs['next']）。"""
    z, out = z0, []
    for v in e.to_numpy():
        out.append(z)
        z = lam * z + (1 - lam) * v
    s = pd.Series(out, index=e.index)
    s.attrs["next"] = z
    return s


def _corrected(task: str, base: np.ndarray, z: np.ndarray, beta: float) -> np.ndarray:
    if task == "vol":
        return base * np.exp(beta * z)
    return _sigmoid(_logit(base) + beta * z)


def _loss(task: str, pred: np.ndarray, y: np.ndarray) -> float:
    if task == "vol":
        return float(((np.log(pred) - np.log(y)) ** 2).mean())
    p = np.clip(pred, EPS, 1 - EPS)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


_COLS = {"up": ("p_up", "y_up"), "crash": ("p_crash", "y_crash"), "vol": ("vol", "y_vol")}


def fit_params(pred: pd.DataFrame, Y: pd.DataFrame, lambda_grid: list[float], beta_bound: float,
               tasks: list[str] | tuple[str, ...] = TASKS) -> dict:
    """对每个任务在 λ 网格上搜索，β 用一维有界优化。返回 {task: {"lam", "beta", "gain"}}。

    不在 tasks 里的任务不修正（β=0）。
    """
    res = residuals(pred, Y)
    y = Y.loc[pred.index]
    out = {}
    for task in TASKS:
        pc, yc = _COLS[task]
        base, target = pred[pc].to_numpy(), y[yc].to_numpy()
        base_loss = _loss(task, base, target)
        best = {"lam": 0.0, "beta": 0.0, "loss": base_loss}
        for lam in (lambda_grid if task in tasks else []):
            z = state(res[task], lam).to_numpy()
            def objective(b, task=task, base=base, z=z, target=target):
                return _loss(task, _corrected(task, base, z, b), target)

            r = minimize_scalar(objective, bounds=(-beta_bound, beta_bound), method="bounded")
            if r.fun < best["loss"]:
                best = {"lam": lam, "beta": float(r.x), "loss": float(r.fun)}
        out[task] = {"lam": best["lam"], "beta": best["beta"], "gain": base_loss - best["loss"]}
    return out


def apply(pred: pd.DataFrame, z: pd.DataFrame, params: dict) -> pd.DataFrame:
    """用给定的隐状态 z（列 up/crash/vol）和参数修正预测。"""
    out = pred.copy()
    for task in TASKS:
        pc, _ = _COLS[task]
        out[pc] = _corrected(task, pred[pc].to_numpy(), z[task].to_numpy(), params[task]["beta"])
    return out


def states(res: pd.DataFrame, params: dict) -> pd.DataFrame:
    return pd.DataFrame({t: state(res[t], params[t]["lam"]) for t in TASKS})


def nested_correct(oof: pd.DataFrame, Y: pd.DataFrame, cfg_latent: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """回测中的严格用法：第 Y 年用 Y 年以前的样本外偏差拟合 λ、β，再修正第 Y 年。第一年只用于热身。

    返回 (修正后的 OOF（从第二年起）, 每年参数表)。
    """
    oof = oof.sort_index()
    res = residuals(oof, Y)
    years = sorted(set(oof.index.year))
    parts, rows = [], []
    for year in years[1:]:
        past = oof[oof.index.year < year]
        params = fit_params(past, Y, cfg_latent["lambda_grid"], cfg_latent["beta_bound"], cfg_latent["tasks"])
        z = states(res, params)  # 状态在整条序列上递推，但每个时点只用到之前的偏差
        cur = oof.index.year == year
        parts.append(apply(oof[cur], z[cur], params))
        rows.append({"year": year, **{f"{t}_{k}": params[t][k] for t in TASKS for k in ("lam", "beta")}})
    return pd.concat(parts), pd.DataFrame(rows).set_index("year")
