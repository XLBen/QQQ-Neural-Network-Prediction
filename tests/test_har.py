"""HAR 波动率模型：合成数据上能找回真实系数；有缺失行时也能正常预测。"""

import numpy as np
import pandas as pd
import pytest

from qqqnn.models.har import HARVol


def _data(n: int = 600, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"own_har_1d": rng.normal(-3.5, 0.4, n), "own_har_1w": rng.normal(-3.5, 0.3, n),
                      "own_har_1m": rng.normal(-3.5, 0.2, n)},
                     index=pd.date_range("2010-01-01", periods=n, freq="W-FRI"))
    log_vol = -0.5 + 0.1 * X["own_har_1d"] + 0.4 * X["own_har_1w"] + 0.35 * X["own_har_1m"] + rng.normal(0, 0.05, n)
    return X, np.exp(log_vol)


def test_har_recovers_coefficients():
    X, y = _data()
    m = HARVol(list(X.columns), alpha=1e-6).fit(X, y)
    # Prep 先标准化，所以换回原尺度：系数 / 标准差
    raw = m.reg.coef_ / X.std(ddof=0).to_numpy()
    np.testing.assert_allclose(raw, [0.1, 0.4, 0.35], atol=0.03)


def test_har_handles_missing_rows():
    X, y = _data()
    X.iloc[:50, 0] = np.nan  # 例如 5 分钟数据开始之前
    m = HARVol(list(X.columns)).fit(X, y)
    pred = m.predict_log(X)
    assert np.isfinite(pred).all()


def test_vol_scales_with_days_left():
    """日度样本：波动按 sqrt(剩余天数/5) 换算；同样的特征，剩 1 天的预测波动 = 剩 5 天的 sqrt(1/5)。"""
    from qqqnn.models.base import horizon_scale, to_weekly
    from qqqnn.models.har import HARVol

    rng = np.random.default_rng(0)
    n = 600
    X = pd.DataFrame({"a": rng.normal(size=n), "days_left": rng.integers(1, 6, n).astype(float)})
    Y = pd.DataFrame({"y_vol": np.exp(0.3 * X["a"] - 3) * np.sqrt(X["days_left"] / 5)})
    assert np.allclose(to_weekly(X, Y)["y_vol"], np.exp(0.3 * X["a"] - 3))
    assert np.allclose(horizon_scale(X.drop(columns="days_left")), 1.0)
    h = HARVol(["a"], alpha=1e-6).fit(X, Y["y_vol"])
    x1 = pd.DataFrame({"a": [0.5, 0.5], "days_left": [1.0, 5.0]})
    v = np.exp(h.predict_log(x1))
    assert v[0] / v[1] == pytest.approx(np.sqrt(1 / 5), rel=1e-6)
