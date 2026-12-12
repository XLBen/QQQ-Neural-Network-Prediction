"""历史日块、一次性校准与同源概率。"""

import numpy as np
import pandas as pd

from qqqnn.data import calendar


def eligible_records(records, cutoff):
    eligible = {}
    for r in records:
        if r["origin"] not in ("oof", "live"):
            continue
        if max(pd.Timestamp(r["available_at"]), pd.Timestamp(r["target_end"])) > pd.Timestamp(
            cutoff
        ):
            continue
        key = r["forecast_id"]
        if key in eligible and eligible[key] != r:
            raise ValueError("复盘重复且不一致")
        eligible[key] = r
    return sorted(eligible.values(), key=lambda r: (r["available_at"], r["forecast_id"]))


def feedback(pool, cfg, path=False):
    """只回放实际发出区间的错失，路径包络和期末分别更新。"""
    target = 1 - cfg["coverage"]
    alpha = target
    values = []
    for r in pool:
        if path:
            if "path_ratio" not in r:
                continue
            ratio = r["path_ratio"]
            miss = r.get("path_miss")
        else:
            err = r["actual_log_return"] - r["center"]
            radius = r.get("left_radius" if err < 0 else "right_radius", r["raw_radius"])
            if radius <= 0:
                raise ValueError("原始预测半径无效")
            ratio = abs(err) / radius
            miss = r.get("miss")
        if not np.isfinite(ratio) or ratio < 0:
            raise ValueError("校准记录无效")
        values.append(ratio)
        if miss is not None:
            alpha = float(
                np.clip(alpha + cfg["aci_step"] * (target - int(miss)), *cfg["aci_bounds"])
            )
    n = len(values)
    if n < cfg["min_calibration"]:
        return None, alpha, n
    k = min(n, int(np.ceil((n + 1) * (1 - alpha))))
    scale = float(np.sort(values)[k - 1])
    if scale <= 0:
        raise ValueError("校准尺度无效")
    return scale, alpha, n


def adaptive(records, cutoff, h, anchor, cfg):
    pool = [r for r in eligible_records(records, cutoff) if r["h"] == h]
    group = [r for r in pool if r["week_end"] == anchor]
    fallback = len(group) < cfg["min_calibration"]
    scale, alpha, n = feedback(pool if fallback else group, cfg)
    band, band_alpha, band_n = feedback(group, cfg, path=True)
    return dict(
        scale=scale or 1.0,
        alpha=alpha,
        count=n,
        band=band,
        band_alpha=band_alpha,
        band_count=band_n,
        mode="未校准" if scale is None else ("同期限" if fallback else "同期限同锚点"),
    )


def calibration(records, cutoff, h, anchor, cfg):
    state = adaptive(records, cutoff, h, anchor, cfg)
    return state["scale"], state["mode"], state["count"]


def band_inputs(grid, slots, scale, info):
    # 先消除期末校准的作用，防止同步包络被二次放宽。
    drift = info["center"] * (np.asarray(slots) + 1) / grid.shape[1]
    raw = (grid[:, slots] - drift) / scale + drift
    lo, mid, hi = np.quantile(raw, [0.1, 0.5, 0.9], axis=0)
    width = np.maximum((hi - lo) / 2, 1.0e-10)
    return dict(
        mid=mid.tolist(),
        width=width.tolist(),
        left_radius=float(drift[-1] - lo[-1]),
        right_radius=float(hi[-1] - drift[-1]),
    )


def feedback_row(pred, truth):
    y = np.asarray(truth["log_returns"])
    mask = np.asarray(truth["observed"], bool)
    b = pred["band_inputs"]
    ratio = float(np.max(np.abs(y - np.asarray(b["mid"]))[mask] / np.asarray(b["width"])[mask]))
    bound = pred["aci"]["band"]
    q = pred["log_quantiles"]
    return dict(
        left_radius=b["left_radius"],
        right_radius=b["right_radius"],
        miss=not (q[2][-1] <= y[-1] <= q[-3][-1]),
        path_ratio=ratio,
        path_miss=None if bound is None else ratio > bound,
        variance=pred["variance"],
    )


def simulate(history, days, variance, cfg, events=None, scale=1.0, flat=False):
    if not history or not len(days) or history[-1].date >= days[0] or variance <= 0 or scale <= 0:
        raise ValueError("路径输入无效")
    expected = calendar.rule_trading_days(str(history[0].date.date()), str(days[-1].date()))
    if not expected.equals(pd.DatetimeIndex([d.date for d in history] + list(days))):
        raise ValueError("历史日块或预测期不连续")
    horizon = len(days)
    events = events or {}
    target = tuple(events.get(d, "") for d in days)
    lengths = [len(calendar.session_slots(d)) + 1 for d in days]
    candidates = []
    matched = []
    # 先按日标准化，按历史连续块抽取，保留隔夜与日内顺序。
    for i in range(len(history) - horizon + 1):
        block = history[i : i + horizon]
        if [len(d.steps) for d in block] != lengths:
            continue
        candidates.append(i)
        if tuple(d.event for d in block) == target:
            matched.append(i)
    fallback = len(matched) < cfg["min_blocks"]
    pool = candidates if fallback else matched
    if len(pool) < cfg["min_blocks"]:
        raise ValueError("同盘长历史块不足")
    # 用前期尺度而非当日真实波动标准化，避免锁死单路径方差。
    rv = np.array([d.variance for d in history])
    local = pd.Series(rv).shift().rolling(cfg["windows"][-1], min_periods=1).mean().to_numpy()
    pool = [i for i in pool if i > 0 and np.isfinite(local[i : i + horizon]).all()]
    if len(pool) < cfg["min_blocks"]:
        raise ValueError("尺度预热不足")
    blocks = np.stack(
        [
            np.concatenate([history[j].steps / np.sqrt(local[j]) for j in range(i, i + horizon)])
            for i in pool
        ]
    )
    centered = blocks - blocks.mean(0)
    if flat:
        # 保留隔夜位置，盘中步使用统一的历史尺度。
        intraday = np.ones(centered.shape[1], dtype=bool)
        intraday[np.cumsum([0] + lengths[:-1])] = False
        deviations = centered[:, intraday].std(axis=0)
        centered[:, intraday] *= np.sqrt(np.mean(deviations**2)) / deviations.clip(1e-12)
    energy = np.mean(np.sum(centered**2, axis=1))
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError("抽样池无有效波动")
    rng = np.random.default_rng(cfg["seed"])
    drift = np.mean([d.steps.sum() for d in history if not d.issue]) * horizon
    draws = (
        centered[rng.integers(len(pool), size=cfg["paths"])] * np.sqrt(variance / energy) * scale
    )
    draws += drift / draws.shape[1]
    grid = np.cumsum(draws, axis=1)
    slots = []
    times = []
    offset = 0
    for day, n in zip(days, lengths, strict=True):
        slots.extend(range(offset + 3, offset + n, 3))
        times.extend(str(t + pd.Timedelta(minutes=5)) for t in calendar.session_slots(day)[2::3])
        offset += n
    return (
        grid,
        slots,
        dict(times=times, blocks=len(pool), event_fallback=fallback, center=float(drift)),
    )


def summary(grid, slots, spot, cfg):
    if spot <= 0 or not np.isfinite(grid).all() or slots[-1] != grid.shape[1] - 1:
        raise ValueError("价格网格无效")
    final = grid[:, -1]
    levels = np.r_[0.01, np.arange(1, 20) / 20, 0.99]
    quantiles = np.quantile(grid[:, slots], levels, axis=0)
    return dict(
        p_up=float((final > 0).mean()),
        p_crash=float((final < np.log1p(cfg["crash"])).mean()),
        spot=float(spot),
        levels=levels.tolist(),
        log_quantiles=quantiles.tolist(),
        # 模拟行独立同分布，固定前缀让所有候选共用相同的路径编号。
        joint_paths=grid[: cfg["kernel_paths"], slots].tolist(),
        range_quantiles=np.quantile(np.ptp(grid, axis=1), levels).tolist(),
        min_quantiles=np.quantile(grid.min(1), levels).tolist(),
        max_quantiles=np.quantile(grid.max(1), levels).tolist(),
        grid_down=float((grid.min(1) <= np.log1p(cfg["crash"])).mean()),
    )
