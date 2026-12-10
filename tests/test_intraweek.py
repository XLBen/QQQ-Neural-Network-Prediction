"""漂移形状与典型走法：不看未来、不改旧结果。"""

import numpy as np
import pandas as pd

from qqqnn.fan import intraday, simulate


def _daily(n: int = 1500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-04", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, n)))
    open_ = close * np.exp(rng.normal(0.0003, 0.004, n))
    hi = np.maximum(open_, close) * 1.003
    lo = np.minimum(open_, close) * 0.997
    return pd.DataFrame({"Open": open_, "High": hi, "Low": lo, "Close": close}, index=idx)


def test_drift_profile_ignores_future():
    d = _daily()
    cutoff = d.index[1000]
    a = intraday.drift_profile(None, d, cutoff, set(), set())
    d2 = d.copy()
    d2.iloc[1001:, :] *= 3.0  # 改动 cutoff 之后的数据
    b = intraday.drift_profile(None, d2, cutoff, set(), set())
    assert a["overnight"] == b["overnight"]
    assert a["weekday"] == b["weekday"]


def test_shrunk_drops_unstable_effects():
    rng = np.random.default_rng(1)
    noise = pd.Series(rng.normal(0, 1, 400))
    assert abs(intraday._shrunk(noise)["kept"]) < abs(intraday._shrunk(noise)["mean"]) + 1e-12
    flip = pd.Series(np.r_[np.full(200, 1.0), np.full(200, -0.5)] + rng.normal(0, 0.1, 400))
    assert intraday._shrunk(flip)["kept"] == 0.0  # 前后两半符号相反：归零


def test_simulate_without_base_matches_old():
    shares = np.full(390, 1 / 390)
    a = simulate.simulate_paths(100.0, 0.55, 0.03, 1.2, 0.3, shares, 4, 200, seed=3)
    b = simulate.simulate_paths(100.0, 0.55, 0.03, 1.2, 0.3, shares, 4, 200, seed=3, base=None)
    np.testing.assert_array_equal(a, b)
    base = np.zeros(390)
    base[::78] = 0.0004
    c = simulate.simulate_paths(100.0, 0.55, 0.03, 1.2, 0.3, shares, 4, 200, seed=3, base=base)
    # 总漂移不变：终点的对数收益均值与不带形状时一致
    np.testing.assert_allclose(np.log(c[:, -1] / 100).mean(), np.log(a[:, -1] / 100).mean(), atol=1e-12)


def test_typical_path_is_deterministic_and_central():
    rng = np.random.default_rng(0)
    paths = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (500, 50)), axis=1))
    t1, t2 = simulate.typical_path(paths), simulate.typical_path(paths)
    np.testing.assert_array_equal(t1, t2)
    assert abs(t1[-1] - np.median(paths[:, -1])) < np.std(paths[:, -1])
