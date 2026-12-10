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
