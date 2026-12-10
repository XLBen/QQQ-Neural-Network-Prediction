"""基准模型：任何复杂模型都必须先打赢它们。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

from qqqnn.models.base import Model, Prep, horizon_scale, register, to_weekly


def naive_vol(X: pd.DataFrame, fallback: float) -> np.ndarray:
    """「目标期波动 ≈ 最近 4 周的周波动 × √(剩余交易日 / 5)」的朴素预测（周度样本时剩余就是 5 天）。"""
    scale = np.sqrt(X["days_left"].fillna(5).to_numpy() / 5) if "days_left" in X else 1.0
    if "own_rv_4w" in X:
        return X["own_rv_4w"].fillna(fallback).to_numpy() * scale
    return np.full(len(X), fallback) * scale


@register("always_up")
class AlwaysUp(Model):
    """永远给出训练期的历史上涨频率；波动率用最近 4 周的波动。"""

    def fit(self, Xtr, Ytr, Xva, Yva, tracker, fold):
        Y = pd.concat([Ytr, Yva])
        self.p_up, self.p_crash = Y["y_up"].mean(), Y["y_crash"].mean()
        self.vol_mean = float(np.exp(np.log(Y["y_vol"]).mean()))

    def predict(self, X):
        return pd.DataFrame({
            "p_up": self.p_up, "p_crash": self.p_crash,
            "vol": naive_vol(X, self.vol_mean), "p_up_std": 0.0,
        }, index=X.index)


@register("logistic")
class Logistic(Model):
    """带正则化的逻辑回归（涨跌、大跌）+ 岭回归（对数波动率）。"""

    def fit(self, Xtr, Ytr, Xva, Yva, tracker, fold):
        X = pd.concat([Xtr, Xva])
        Y = pd.concat([Ytr, Yva])
        self.prep = Prep().fit(X)
        Z = self.prep.transform(X)
        C = self.params.get("C", 0.1)
        self.up = LogisticRegression(C=C, max_iter=2000).fit(Z, Y["y_up"])
        self.crash = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(Z, Y["y_crash"])
        self.crash_rate = Y["y_crash"].mean()
        self.vol = Ridge(alpha=1 / C).fit(Z, np.log(to_weekly(X, Y)["y_vol"]))

    def predict(self, X):
        Z = self.prep.transform(X)
        p_crash = self.crash.predict_proba(Z)[:, 1]
        # class_weight 会把概率整体抬高，这里按先验比例拉回到真实频率附近
        odds = p_crash / (1 - p_crash) * self.crash_rate / (1 - self.crash_rate)
        return pd.DataFrame({
            "p_up": self.up.predict_proba(Z)[:, 1],
            "p_crash": odds / (1 + odds),
            "vol": np.exp(self.vol.predict(Z)) * horizon_scale(X),
            "p_up_std": 0.0,
        }, index=X.index)
