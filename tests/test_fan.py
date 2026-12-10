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


def test_cpi_day_gap_is_amplified():
    g = simulate.week_grid(pd.Timestamp("2026-12-07"))  # 12-10（周四）是 CPI 发布日
    cpi = simulate.step_shares(g, np.ones(78) / 78, 0.3, 1.0, 3.0)
    thu_open = list(g).index(pd.Timestamp("2026-12-10 09:30"))
    wed_open = list(g).index(pd.Timestamp("2026-12-09 09:30"))
    # 第一根 K 线 = 日内部分 + 隔夜跳空部分；只有隔夜部分放大 3 倍
    intraday_part, gap = 0.7 / 78, 0.3
    expected = (intraday_part + 3 * gap) / (intraday_part + gap)
    assert cpi[thu_open] / cpi[wed_open] == pytest.approx(expected, rel=1e-6)
