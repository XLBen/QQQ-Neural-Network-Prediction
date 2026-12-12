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


def _paths(p_up: float, n: int = 4000) -> tuple[np.ndarray, float]:
    g = simulate.week_grid(pd.Timestamp("2026-12-07"))
    shares = simulate.step_shares(g, np.ones(78) / 78, 0.3, 1.0)
    return simulate.simulate_paths(100.0, p_up, 0.03, 1.0, 0.3, shares, 4, n), 100.0


@pytest.mark.parametrize("p_up", [0.3, 0.52, 0.7])
def test_scenarios_split_paths_by_direction(p_up):
    paths, S0 = _paths(p_up)
    sc = simulate.scenarios(paths, S0)
    assert sc["up"]["prob"] + sc["down"]["prob"] == pytest.approx(1.0)
    assert abs(sc["up"]["prob"] - p_up) < 0.03
    assert sc["up"]["final_median"] > S0 > sc["down"]["final_median"]
    assert sc["main"] == ("up" if p_up >= 0.5 else "down")
    m = sc[sc["main"]]
    assert m["final_q25"] <= m["final_median"] <= m["final_q75"]
    assert sc["weak"] == (abs(sc["up"]["prob"] - 0.5) < simulate.WEAK_STRENGTH)


def test_video_renders_frames(tmp_path):
    """训练回放视频：用合成快照渲染几帧，检查分辨率与帧数（没有 ffmpeg 时跳过）。"""
    import json
    import shutil
    import subprocess
    from pathlib import Path

    from qqqnn.pipeline import save_snapshots
    from qqqnn.viz import video

    if shutil.which("ffmpeg") is None and not __import__("pathlib").Path("/opt/homebrew/bin/ffmpeg").exists():
        pytest.skip("没有 ffmpeg")
    rng = np.random.default_rng(0)
    weeks = pd.date_range("2013-01-04", periods=4, freq="W-FRI")
    snaps = [{"W": [rng.normal(size=(6, 5)), rng.normal(size=(3, 6))], "b": [np.zeros(6), np.zeros(3)],
              "input_gate": rng.random(5), "gamma": [rng.random(6)], "mask": [np.r_[np.ones(4), 0, 0]],
              "acts": [rng.normal(size=5), rng.random(6), rng.normal(size=3)]} for _ in weeks]
    save_snapshots(tmp_path / "snapshots.npz", snaps, weeks, ["own_ret_1w", "vix_log", "a", "b", "c"])
    S0 = 100 + np.arange(4.0)
    pd.DataFrame({"S0": S0, "next_anchor": weeks + pd.Timedelta(days=7), "p_up": 0.55, "p_crash": 0.1, "vol": 0.02,
                  "kappa": 1.0, "median_price": S0, "target_price": S0 + 1, "lo_price": S0 - 3, "hi_price": S0 + 3,
                  "main": "up", "main_prob": 0.55, "actual_close": S0 + 0.5, "actual_ret": 0.005, "hit": True,
                  "in_band": True}, index=weeks).to_parquet(tmp_path / "weekly_track.parquet")
    out = video.render(tmp_path, tmp_path / "t.mp4", "9x16", frames_per_week=2, fps=10)
    ffmpeg = Path(video.ffmpeg_path())
    ffprobe = ffmpeg.with_name("ffprobe" + ffmpeg.suffix)
    info = json.loads(subprocess.run([str(ffprobe), "-v", "error", "-show_entries",
                                      "stream=width,height,nb_frames", "-of", "json", str(out)],
                                     capture_output=True, text=True).stdout)["streams"][0]
    assert (info["width"], info["height"]) == (1080, 1920)
    assert int(info["nb_frames"]) == 10 + 4 * 2 + 30  # 片头 1 秒 + 每周 2 帧 + 片尾 3 秒
