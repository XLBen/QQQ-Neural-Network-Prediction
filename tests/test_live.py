"""每周存档与复盘的保护逻辑。"""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from qqqnn import live
from qqqnn.data import calendar


@pytest.fixture
def cfg(tmp_path):
    return {"paths": {"results": str(tmp_path)}, "targets": {"crash_threshold": -0.03}}


def _archive(cfg):
    pred = {"week": "2026-12-07", "cutoff": "2026-12-04", "p_up": 0.5, "vol": 0.03,
            "weekly_band80": [-0.05, 0.05]}
    live.save_prediction(cfg, pd.Timestamp("2026-12-07"), pred, {"times": [], "quantiles": {}})


def test_archive_is_immutable(cfg):
    _archive(cfg)
    with pytest.raises(live.ArchiveExistsError):
        _archive(cfg)


def test_review_waits_for_full_week_data(cfg):
    _archive(cfg)
    days = pd.bdate_range("2026-11-30", "2026-12-09")  # 数据只到周三
    close = pd.Series(np.linspace(100, 102, len(days)), index=days)
    anchors = calendar.complete_week_anchors(days, datetime(2026, 12, 12, 10))
    assert live.review_week(cfg, pd.Timestamp("2026-12-07"), close, anchors, None) is None
    days = pd.bdate_range("2026-11-30", "2026-12-11")  # 数据完整到周五
    close = pd.Series(np.linspace(100, 102, len(days)), index=days)
    anchors = calendar.complete_week_anchors(days, datetime(2026, 12, 12, 10))
    r = live.review_week(cfg, pd.Timestamp("2026-12-07"), close, anchors, None)
    assert r is not None and r["actual_up"]
    assert live.review_week(cfg, pd.Timestamp("2026-12-07"), close, anchors, None) is None  # 只复盘一次


def test_backfill_scenario_is_deterministic_and_keeps_archive(cfg, monkeypatch, tmp_path):
    """补算情景只写新文件 scenario.json，prediction.json / fan.json 一个字节都不变；同样输入结果相同。"""
    from qqqnn import pipeline
    from qqqnn.fan import simulate

    g = simulate.week_grid(pd.Timestamp("2026-12-07"))
    inp = {"S0": 100.0, "grid": g, "shares": simulate.step_shares(g, np.ones(78) / 78, 0.3, 1.0), "meta": {}}
    monkeypatch.setattr(pipeline, "_fan_inputs", lambda *a, **k: inp)
    full = {**cfg, "fan": {"student_t_df": 4, "n_paths": 500}}

    results = []
    for sub in ("a", "b"):
        c = {**full, "paths": {"results": str(tmp_path / sub)}}
        pred = {"week": "2026-12-07", "cutoff": "2026-12-04", "p_up": 0.6, "vol": 0.03, "kappa": 1.2,
                "s_res": 0.4, "S0": 100.0, "weekly_band80": [-0.05, 0.05]}
        d = live.save_prediction(c, pd.Timestamp("2026-12-07"), pred, {"times": [], "quantiles": {}})
        before = {f: (d / f).read_bytes() for f in ("prediction.json", "fan.json")}
        sc = pipeline.backfill_scenario(c, pd.Timestamp("2026-12-07"))
        assert sc["backfilled"] and (d / "scenario.json").exists()
        assert {f: (d / f).read_bytes() for f in before} == before
        assert pipeline.backfill_scenario(c, pd.Timestamp("2026-12-07")) is None  # 已有就不再补算
        assert live.week_scenario(c, pd.Timestamp("2026-12-07")) == {**sc}
        results.append(sc)
    assert results[0] == results[1]
