"""历史日块、一次性校准与同源概率。"""

import numpy as np
import pandas as pd

from qqqnn.data import calendar


def calibration(records, cutoff, h, anchor, cfg):
    eligible = {}
    for r in records:
        if r["origin"] not in ("oof", "live") or r["h"] != h:
            continue
        if max(pd.Timestamp(r["available_at"]), pd.Timestamp(r["target_end"])) > pd.Timestamp(
            cutoff
        ):
            continue
        key = r["forecast_id"]
        if key in eligible and eligible[key] != r:
            raise ValueError("复盘重复且不一致")
        eligible[key] = r
    pool = list(eligible.values())
    group = [r for r in pool if r["week_end"] == anchor]
    if len(group) < cfg["min_calibration"]:
        group = pool
    if len(group) < cfg["min_calibration"]:
        return 1.0, "未校准", len(group)
    if any(r["raw_radius"] <= 0 for r in group):
        raise ValueError("原始预测半径无效")
    ratios = np.array([abs(r["actual_log_return"] - r["center"]) / r["raw_radius"] for r in group])
    if not np.isfinite(ratios).all() or (ratios < 0).any():
        raise ValueError("校准记录无效")
    k = min(len(group), int(np.ceil((len(group) + 1) * cfg["coverage"])))
    scale = float(np.sort(ratios)[k - 1])
    if scale <= 0:
        raise ValueError("校准尺度无效")
    return scale, "同期限" if group == pool else "同期限同锚点", len(group)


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
    pool = [i for i in pool if i > 0]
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
    drift = np.mean([d.steps.sum() for d in history]) * horizon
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
        range_quantiles=np.quantile(np.ptp(grid, axis=1), levels).tolist(),
        min_quantiles=np.quantile(grid.min(1), levels).tolist(),
        max_quantiles=np.quantile(grid.max(1), levels).tolist(),
        grid_down=float((grid.min(1) <= np.log1p(cfg["crash"])).mean()),
    )
