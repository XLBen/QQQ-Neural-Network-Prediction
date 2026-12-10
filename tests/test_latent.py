"""隐变量 z 的性质：只用过去的偏差、能抓住持续偏差、对纯噪声不乱修正。"""

import numpy as np
import pandas as pd
import pytest

from qqqnn.models import latent

LCFG = {"lambda_grid": [0.0, 0.5, 0.8, 0.9], "beta_bound": 5.0, "tasks": ["vol", "crash"]}


def test_state_uses_only_past_residuals():
    e = pd.Series([1.0, 0.0, 0.0, 5.0])
    z = latent.state(e, 0.5)
    assert z.iloc[0] == 0.0               # 第一周没有历史
    assert z.iloc[1] == pytest.approx(0.5)
    assert z.iloc[3] == pytest.approx(0.125)  # 第 4 周的大偏差不影响第 4 周自己
    assert z.attrs["next"] == pytest.approx(0.125 * 0.5 + 2.5)


def _frame(n, vol_true, vol_pred, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2013-01-04", periods=n, freq="W-FRI")
    Y = pd.DataFrame({"y_up": rng.integers(0, 2, n).astype(float), "y_crash": 0.0,
                      "y_vol": vol_true, "y_ret": 0.0, "next_anchor": idx + pd.Timedelta(days=7)}, index=idx)
    Y.iloc[::10, Y.columns.get_loc("y_crash")] = 1.0
    pred = pd.DataFrame({"p_up": 0.5, "p_crash": 0.1, "vol": vol_pred}, index=idx)
    return pred, Y


def test_latent_learns_persistent_vol_bias():
    """真实波动是一个缓慢变化的水平，而模型预测恒定：z 应该能显著降低误差。"""
    n = 300
    level = np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.08, n)))
    pred, Y = _frame(n, 0.03 * level, 0.03)
    params = latent.fit_params(pred, Y, LCFG["lambda_grid"], LCFG["beta_bound"])
    assert params["vol"]["gain"] > 0.01 and params["vol"]["beta"] > 0


def test_latent_does_not_hurt_on_noise():
    pred, Y = _frame(300, np.exp(np.random.default_rng(2).normal(np.log(0.03), 0.3, 300)), 0.03)
    params = latent.fit_params(pred, Y, LCFG["lambda_grid"], LCFG["beta_bound"])
    assert params["vol"]["gain"] < 0.01  # 纯噪声下几乎学不到东西


def test_nested_correct_skips_first_year_and_uses_past_only():
    pred, Y = _frame(260, 0.03, 0.03)
    fixed, params = latent.nested_correct(pred, Y, LCFG)
    assert fixed.index.year.min() == 2014
    assert list(params.index) == sorted(set(pred.index.year))[1:]


def test_disabled_task_is_not_corrected():
    pred, Y = _frame(200, 0.03, 0.03)
    params = latent.fit_params(pred, Y, LCFG["lambda_grid"], LCFG["beta_bound"], ["vol"])
    assert params["up"]["beta"] == 0.0 and params["crash"]["beta"] == 0.0
