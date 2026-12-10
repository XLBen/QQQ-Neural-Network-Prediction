"""HAR 波动率模型（Corsi 2009）及其与神经网络的组合。

HAR：下周对数波动 = a + b_d·日分量 + b_w·周分量 + b_m·月分量 (+ c·log VIX)，线性、只有几个参数，
是业内预测波动率的标准基准，样本外通常很难被复杂模型明显打败。

- har：只用 HAR 预测波动；大跌概率用「预测波动 → 大跌」的逻辑回归；上涨概率用训练期上涨频率。
- mlp_har：主模型（带闸门的神经网络）照常预测方向与大跌，波动率取神经网络与 HAR 的对数平均。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

from qqqnn.models.base import Model, Prep, horizon_scale, register
from qqqnn.models.nn import GatedMLP


class HARVol:
    """对数波动率的 HAR 回归。缺失值用训练集中位数填补（Prep，只在训练集上拟合）。"""

    def __init__(self, features: list[str], alpha: float = 1.0):
        self.features, self.alpha = features, alpha

    def fit(self, X: pd.DataFrame, y_vol: pd.Series) -> HARVol:
        missing = [c for c in self.features if c not in X]
        if missing:
            raise KeyError(f"HAR 缺少特征 {missing}：请在 configs/features.yaml 启用 har 组")
        Xh = X[self.features]
        ok = Xh.notna().all(axis=1)
        self.prep = Prep().fit(Xh[ok])
        y = np.log(y_vol[ok].to_numpy() / horizon_scale(X[ok]))  # 5 天等效波动
        self.reg = Ridge(alpha=self.alpha).fit(self.prep.transform(Xh[ok]), y)
        return self

    def predict_log(self, X: pd.DataFrame) -> np.ndarray:
        return self.reg.predict(self.prep.transform(X[self.features])) + np.log(horizon_scale(X))

    def coef(self) -> dict[str, float]:
        return {f: round(float(c), 4) for f, c in zip(self.features, self.reg.coef_, strict=True)}


@register("har")
class HAR(Model):
    def fit(self, Xtr, Ytr, Xva, Yva, tracker, fold):
        X, Y = pd.concat([Xtr, Xva]), pd.concat([Ytr, Yva])
        self.vol = HARVol(self.params["vol_features"], self.params.get("alpha", 1.0)).fit(X, Y["y_vol"])
        lv = self.vol.predict_log(X).reshape(-1, 1)
        self.crash = LogisticRegression(max_iter=1000).fit(lv, Y["y_crash"])
        self.p_up = float(Y["y_up"].mean())
        tracker.log(kind="message", text=f"HAR {fold}：系数 {self.vol.coef()}")

    def predict(self, X):
        lv = self.vol.predict_log(X)
        return pd.DataFrame({"p_up": self.p_up, "p_crash": self.crash.predict_proba(lv.reshape(-1, 1))[:, 1],
                             "vol": np.exp(lv), "p_up_std": 0.0}, index=X.index)


@register("mlp_har")
class MLPHar(GatedMLP):
    """神经网络（带闸门）+ HAR：方向与大跌来自神经网络，波动率取二者的对数加权平均。

    权重 blend 事先固定（默认 0.5，不在回测上调），避免用测试集挑参数。
    nn_drop：神经网络不看的列（HAR 专用的分量），让两部分分工清楚：网络的输入与原主模型相同。
    """

    params_from = "mlp"

    def _nn(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=[c for c in self.params.get("nn_drop", []) if c in X])

    def fit(self, Xtr, Ytr, Xva, Yva, tracker, fold):
        super().fit(self._nn(Xtr), Ytr, self._nn(Xva), Yva, tracker, fold)
        X, Y = pd.concat([Xtr, Xva]), pd.concat([Ytr, Yva])
        self.har = HARVol(self.params["har_features"], self.params.get("har_alpha", 1.0)).fit(X, Y["y_vol"])

    def anatomy(self, X: pd.DataFrame, top: int = 3) -> dict:
        """神经网络部分的结构 + HAR 部分的系数（系数对应标准化后的特征，可以直接比大小）。"""
        out = super().anatomy(self._nn(X), top)
        out["har"] = {"blend_nn": float(self.params.get("blend", 0.5)), "coef": self.har.coef()}
        return out

    def predict(self, X):
        out = super().predict(self._nn(X))
        w = float(self.params.get("blend", 0.5))
        out["vol"] = np.exp(w * np.log(out["vol"].to_numpy()) + (1 - w) * self.har.predict_log(X))
        return out
