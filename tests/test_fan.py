"""扇面与 ACI 的基本性质。"""

import numpy as np
import pandas as pd
import pytest

from qqqnn.fan import aci, simulate


def test_week_grid_handles_holidays_and_early_close():
    g = simulate.week_grid(pd.Timestamp("2026-12-21"))  # 12-24 提前收盘，12-25 休市
    days = sorted(set(g.normalize()))
    assert pd.Timestamp("2026-12-25") not in days
    assert len(g[g.normalize() == pd.Timestamp("2026-12-24")]) == 42  # 09:30-12:55
    assert len(simulate.week_grid(pd.Timestamp("2026-12-07"))) == 390


def test_step_shares_sum_to_one():
    g = simulate.week_grid(pd.Timestamp("2026-12-07"))
    s = simulate.step_shares(g, np.ones(78) / 78, 0.3, 3.0)
    assert s.sum() == pytest.approx(1.0)


def test_simulated_up_probability_matches_p_up():
    g = simulate.week_grid(pd.Timestamp("2026-12-07"))
    s = simulate.step_shares(g, np.ones(78) / 78, 0.3, 1.0)
    paths = simulate.simulate_paths(100, 0.7, 0.03, 1.0, 0.3, s, 4, 8000)
    assert (paths[:, -1] > 100).mean() == pytest.approx(0.7, abs=0.03)


def test_aci_widens_after_misses():
    M = simulate.mixing_draws(0.3, 20000)
    rec = pd.DataFrame({"p_up": 0.5, "vol": 0.01, "actual": 0.2},
                       index=pd.date_range("2020-01-03", periods=30, freq="W-FRI"))
    h = aci.run_aci(rec, 0.8, 0.02, M)
    assert h.attrs["next_alpha"] < 0.2
    assert aci.kappa_from_alpha(h.attrs["next_alpha"], 0.8, M) > 1.0
