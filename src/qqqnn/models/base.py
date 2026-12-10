"""模型统一接口与注册表。

每个模型都做三个任务，predict 返回同样的列：
    p_up      下周上涨概率
    p_crash   下周大跌概率
    vol       下周波动率（周化，小数）
    p_up_std  模型内部的分歧（集成模型的种子间标准差；单模型为 0）

加新模型：继承 Model，实现 fit / predict，用 @register("名字") 注册，并在 configs/model.yaml 加超参数。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

MODELS: dict[str, type[Model]] = {}


def register(name: str):
    def deco(cls):
        cls.name = name
        MODELS[name] = cls
        return cls

    return deco


class Model:
    name = "base"

    def __init__(self, params: dict[str, Any]):
        self.params = params or {}

    def fit(self, Xtr: pd.DataFrame, Ytr: pd.DataFrame, Xva: pd.DataFrame, Yva: pd.DataFrame,
            tracker, fold: str) -> None:
        raise NotImplementedError

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError


def horizon_scale(X: pd.DataFrame) -> np.ndarray:
    """目标期长度对波动的缩放：sqrt(剩余交易日 / 5)。方差随天数线性累积，所以波动按平方根缩放。

    日度样本里目标期是 1–5 天，所有模型都先把波动换算成「5 天等效」再学、预测后再换算回来，
    这样 1 天和 5 天的样本可以放在一起学。没有 days_left 列（或缺失）时按 5 天，即不缩放。
    """
    if "days_left" not in X:
        return np.ones(len(X))
    return np.sqrt(X["days_left"].fillna(5).clip(lower=1).to_numpy(dtype=float) / 5)


def to_weekly(X: pd.DataFrame, Y: pd.DataFrame) -> pd.DataFrame:
    """标签里的波动换算成 5 天等效（见 horizon_scale）。"""
    return Y.assign(y_vol=Y["y_vol"].to_numpy() / horizon_scale(X))


def make_model(name: str, cfg: dict) -> Model:
    from qqqnn.models import baselines, gbm, har, nn, online  # noqa: F401  导入即注册

    cls = MODELS[name]
    params = cfg["models"].get(name, {})
    if getattr(cls, "params_from", None):  # 变体模型继承基础模型的超参数，再叠加自己的
        params = {**cfg["models"][cls.params_from], **params}
    return cls(params)


class Prep:
    """标准化 + 缺失值填补。统计量只在训练集上拟合（铁律）。"""

    def fit(self, X: pd.DataFrame) -> Prep:
        self.cols = list(X.columns)
        self.median = X.median()
        Xf = X.fillna(self.median)
        self.mean = Xf.mean()
        self.std = Xf.std().replace(0, 1).fillna(1)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Xf = X[self.cols].fillna(self.median)
        Z = ((Xf - self.mean) / self.std).clip(-5, 5)
        return Z.fillna(0).to_numpy(dtype=np.float32)
