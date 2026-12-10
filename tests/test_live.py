"""每天的存档与复盘的保护逻辑。"""

import numpy as np
import pandas as pd
import pytest

from qqqnn import live


@pytest.fixture
def cfg(tmp_path):
    return {"paths": {"results": str(tmp_path)}, "targets": {"crash_threshold": -0.03}}


def _archive(cfg, day="2026-12-08", target="2026-12-11"):
    pred = {"day": day, "cutoff": day, "target": target, "h": 3, "p_up": 0.6, "vol": 0.03, "p_crash": 0.1,
            "S0": 100.0, "band80": [-0.05, 0.05], "raw": {"p_up": 0.6, "vol": 0.03, "p_crash": 0.1}}
    live.save_prediction(cfg, pd.Timestamp(day), pred, {"times": [], "quantiles": {},
                                                        "final_close_quantiles": {"0.10": 95, "0.90": 105}})


def test_archive_is_immutable(cfg):
    _archive(cfg)
    with pytest.raises(live.ArchiveExistsError):
        _archive(cfg)


def test_review_waits_for_target_day(cfg):
    _archive(cfg)
    days = pd.bdate_range("2026-12-01", "2026-12-10")  # 数据只到周四
    close = pd.Series(np.linspace(100, 102, len(days)), index=days)
    assert live.review_day(cfg, pd.Timestamp("2026-12-08"), close, None) is None
    days = pd.bdate_range("2026-12-01", "2026-12-11")  # 数据到目标日周五
    close = pd.Series(np.linspace(100, 102, len(days)), index=days)
    r = live.review_day(cfg, pd.Timestamp("2026-12-08"), close, None)
    assert r is not None and r["actual_up"] and r["direction_hit"]
    assert live.review_day(cfg, pd.Timestamp("2026-12-08"), close, None) is None  # 只复盘一次
    assert len(live.live_residuals(cfg)) == 1


def test_same_target_groups_days_of_one_week(cfg):
    _archive(cfg, "2026-12-08", "2026-12-11")
    _archive(cfg, "2026-12-09", "2026-12-11")
    _archive(cfg, "2026-12-11", "2026-12-18")
    assert live.same_target(cfg, pd.Timestamp("2026-12-09")) == [pd.Timestamp("2026-12-08"),
                                                                   pd.Timestamp("2026-12-09")]
