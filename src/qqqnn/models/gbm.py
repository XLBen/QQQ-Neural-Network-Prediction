"""梯度提升树（scikit-learn 实现）：表格数据上通常最强的传统模型，是神经网络必须打赢的对手。

用 sklearn 而不是 LightGBM：后者在 macOS 上需要额外安装系统库 libomp，见 docs/DECISIONS.md。
早停方式：在时间上靠后的验证集上逐棵树评估损失，取最优棵数后重训。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import log_loss

from qqqnn.models.base import Model, Prep, horizon_scale, register, to_weekly


def _best_n_classifier(model, Z, y) -> int:
    if len(np.unique(y)) < 2:
        return model.n_estimators
    losses = [log_loss(y, p[:, 1], labels=[0, 1]) for p in model.staged_predict_proba(Z)]
    return int(np.argmin(losses)) + 1


def _best_n_regressor(model, Z, y) -> int:
    losses = [float(((p - y) ** 2).mean()) for p in model.staged_predict(Z)]
    return int(np.argmin(losses)) + 1


@register("gbm")
class GBM(Model):
    def _p(self):
        return {**self.params, "random_state": 0}

    def fit(self, Xtr, Ytr, Xva, Yva, tracker, fold):
        self.prep = Prep().fit(Xtr)
        Ztr, Zva = self.prep.transform(Xtr), self.prep.transform(Xva)
        Z = np.vstack([Ztr, Zva])
        Ytr, Yva = to_weekly(Xtr, Ytr), to_weekly(Xva, Yva)
        Y = pd.concat([Ytr, Yva])
        best = {}
        self.models = {}
        for task, cls, target in [("up", GradientBoostingClassifier, "y_up"),
                                  ("crash", GradientBoostingClassifier, "y_crash"),
                                  ("vol", GradientBoostingRegressor, "y_vol")]:
            ytr, yva, yall = Ytr[target].to_numpy(), Yva[target].to_numpy(), Y[target].to_numpy()
            if task == "vol":
                ytr, yva, yall = np.log(ytr), np.log(yva), np.log(yall)
            m = cls(**self._p()).fit(Ztr, ytr)
            n = _best_n_regressor(m, Zva, yva) if task == "vol" else _best_n_classifier(m, Zva, yva)
            best[task] = n
            # 用最优棵数在「训练 + 验证」上重训，充分利用最近的数据
            self.models[task] = cls(**{**self._p(), "n_estimators": n}).fit(Z, yall)
        tracker.log(kind="fold_info", model="gbm", fold=fold, best_iter=best)

    def predict(self, X):
        Z = self.prep.transform(X)
        return pd.DataFrame({
            "p_up": self.models["up"].predict_proba(Z)[:, 1],
            "p_crash": self.models["crash"].predict_proba(Z)[:, 1],
            "vol": np.exp(self.models["vol"].predict(Z)) * horizon_scale(X),
            "p_up_std": 0.0,
        }, index=X.index)
