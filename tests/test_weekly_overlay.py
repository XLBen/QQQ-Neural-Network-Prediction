import json

import pandas as pd
import pytest

from qqqnn.viz import weekly


def test_weekend_alignment():
    now = pd.Timestamp("2026-12-12")
    cutoff, grid = weekly.window(now)
    assert cutoff == "2026-12-04"
    assert len(grid) == 390
    q = pd.DataFrame(index=grid)
    closes = pd.Series([1, 2, 3], index=grid[[0, 2, 3]])
    f = weekly.align(q, closes, grid[3])
    assert f.index[0] == pd.Timestamp("2026-12-07 09:35")
    assert f.actual.dropna().tolist() == [1, 2]
    assert f.actual.isna().iloc[1]


def test_replay_source_and_grid(tmp_path):
    now = pd.Timestamp("2026-12-12")
    day, grid = weekly.window(now)
    p = dict(cutoff=day, target="2026-12-11", S0=100, created_at="2026-12-11")
    fan = dict(
        S0=100,
        times=grid.astype(str).tolist(),
        quantiles={k: [100] * len(grid) for k in ("0.10", "0.25", "0.50", "0.75", "0.90")},
    )
    folder = tmp_path / "backfill" / day
    folder.mkdir(parents=True)
    (folder / "prediction.json").write_text(json.dumps(p))
    (folder / "fan.json").write_text(json.dumps(fan))
    _, q, source = weekly.weekly_archive(tmp_path, now)
    assert source == "事后补算"
    f = weekly.align(q, pd.Series([99], index=grid[:1]), now)
    fig = weekly.chart(f, 100, True)
    assert fig.data[-1].y[0] == pytest.approx(-1)
    assert len(fig.data[-1].y) == 390
    fan["times"].reverse()
    (folder / "fan.json").write_text(json.dumps(fan))
    with pytest.raises(ValueError):
        weekly.weekly_archive(tmp_path, now)
