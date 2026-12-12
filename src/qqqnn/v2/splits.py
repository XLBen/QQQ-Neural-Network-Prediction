"""按完整目标周分组。所有清除条件均使用标签结束日。"""

import numpy as np
import pandas as pd

from .contracts import guard


def weights(rows):
    return 1 / rows.groupby("target_end").target_end.transform("size").to_numpy()


def before(rows, cutoff, cfg):
    guard(cutoff, cfg)
    known = rows[rows.target_end < pd.Timestamp(cutoff)].sort_values("cutoff")
    ends = known.target_end.unique()
    n = cfg["embargo_weeks"]
    return known[known.target_end.isin(ends[: max(0, len(ends) - n)])]


def split(rows, cutoff, cfg):
    fit = before(rows, cutoff, cfg)
    ends = fit.target_end.unique()
    if len(ends) < cfg["min_weeks"] + cfg["validation_weeks"] + cfg["embargo_weeks"] + 1:
        raise ValueError("完整周数不足，不能缩短预热期")
    val = fit[fit.target_end.isin(ends[-cfg["validation_weeks"] :])]
    train = before(fit, val.cutoff.min(), cfg)
    if train.target_end.nunique() < cfg["min_weeks"]:
        raise ValueError("清除重叠后的周数不足")
    return train, val


def inner_blocks(rows, cfg):
    ends = np.sort(rows.target_end.unique())
    step = cfg["inner_refit_weeks"]
    for start in range(cfg["inner_min_weeks"] + cfg["embargo_weeks"] + 1, len(ends), step):
        block = rows[rows.target_end.isin(ends[start : start + step])]
        yield before(rows, block.cutoff.min(), cfg), block
