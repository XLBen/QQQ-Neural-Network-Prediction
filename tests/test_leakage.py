"""防泄漏测试：这些测试守护的是 CLAUDE.md 里的铁律，任何改动都不能让它们失败。"""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from qqqnn.data import calendar
from qqqnn.features import macro, market  # noqa: F401  注册特征
from qqqnn.features.build import build_daily_features
from qqqnn.features.registry import FEATURES
from qqqnn.models.base import Prep
from qqqnn.targets import make_targets
from qqqnn.validation.splits import HoldoutLockedError, assert_no_holdout, live_fold, walk_forward

CFG = {"validation": {"first_test_year": 2013, "last_test_year": 2023, "embargo_weeks": 1,
                      "inner_val_weeks": 104, "holdout_start": "2024-01-01"}}


def _fake_panel(n=900, seed=0):
    days = pd.bdate_range("2020-01-01", periods=n)
    rng = np.random.default_rng(seed)
    names = {d for f in FEATURES.values() for d in f.deps}
    return {k: pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), index=days) for k in names}


def _weekly_Y(start="2008-01-04", end="2026-11-27"):
    days = pd.bdate_range(start, end)
    close = pd.Series(np.linspace(100, 300, len(days)), index=days)
    anchors = calendar.complete_week_anchors(days, datetime(2026, 12, 10))
    return make_targets(close, anchors, -0.03)


def test_features_do_not_use_future():
    """改动某日之后的数据，该日及以前的所有特征值必须完全不变。"""
    panel = _fake_panel()
    cut = panel["MAIN"].index[600]
    base = build_daily_features(panel, list(FEATURES))
    shocked = {k: v.where(v.index <= cut, v * 3.0) for k, v in panel.items()}
    after = build_daily_features(shocked, list(FEATURES))
    pd.testing.assert_frame_equal(base.loc[:cut], after.loc[:cut])


def test_complete_week_anchors_exclude_running_week():
    days = pd.bdate_range("2026-11-30", "2026-12-09")
    # 周四凌晨：本周（12-07 起）尚未结束
    a = calendar.complete_week_anchors(days, datetime(2026, 12, 10, 0, 0))
    assert a[-1] == pd.Timestamp("2026-12-04")
    # 周五收盘后：本周结束
    days = pd.bdate_range("2026-11-30", "2026-12-11")
    a = calendar.complete_week_anchors(days, datetime(2026, 12, 11, 16, 30))
    assert a[-1] == pd.Timestamp("2026-12-11")
    a = calendar.complete_week_anchors(days, datetime(2026, 12, 11, 15, 0))
    assert a[-1] == pd.Timestamp("2026-12-04")


def test_target_week_for_this_week():
    anchor, monday = calendar.target_week(datetime(2026, 12, 10, 0, 0))
    assert anchor == pd.Timestamp("2026-12-04") and monday == pd.Timestamp("2026-12-07")


def test_walk_forward_has_no_overlap_and_respects_holdout():
    Y = _weekly_Y()
    folds = walk_forward(Y, CFG)
    assert [f.name for f in folds][0] == "2013" and folds[-1].name == "2023"
    for f in folds:
        # 训练和验证的标签窗口必须在测试期开始前结束
        assert Y.loc[f.train, "next_anchor"].max() < f.val[0]
        assert Y.loc[f.val, "next_anchor"].max() < f.test[0]
        # 测试集不得触碰保留集
        assert Y.loc[f.test, "next_anchor"].max() < pd.Timestamp("2024-01-01")


def test_holdout_guard():
    with pytest.raises(HoldoutLockedError):
        assert_no_holdout(pd.DatetimeIndex(["2024-03-01"]), CFG)


def test_live_fold_only_uses_known_targets():
    Y = _weekly_Y()
    pred_anchor = pd.Timestamp("2026-12-04")
    f = live_fold(Y, pred_anchor, CFG)
    assert Y.loc[f.train.union(f.val), "next_anchor"].max() <= pred_anchor


def test_targets_match_hand_calculation():
    days = pd.bdate_range("2026-11-02", "2026-11-13")
    close = pd.Series(np.arange(100.0, 100.0 + len(days)), index=days)
    anchors = calendar.complete_week_anchors(days, datetime(2026, 12, 1))
    Y = make_targets(close, anchors, -0.03)
    a = pd.Timestamp("2026-11-06")
    assert Y.loc[a, "y_ret"] == pytest.approx(close["2026-11-13"] / close["2026-11-06"] - 1)
    assert Y.loc[a, "y_up"] == 1.0
    lr = np.log(close / close.shift(1)).loc["2026-11-09":"2026-11-13"]
    assert Y.loc[a, "y_vol"] == pytest.approx(np.sqrt((lr**2).sum()))


def test_prep_fits_on_train_only():
    tr = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    te = pd.DataFrame({"a": [100.0]})
    p = Prep().fit(tr)
    assert p.mean["a"] == pytest.approx(2.0)
    assert p.transform(te)[0, 0] == pytest.approx(5.0)  # 被截断在 ±5，且不受测试集影响


def test_pooled_rows_respect_fold_dates():
    """多资产联合训练：其他资产的样本也只能来自训练折的周锚点。"""
    from qqqnn.features.build import Dataset
    from qqqnn.pipeline import _rows

    Y = _weekly_Y()
    X = pd.DataFrame({"f": 0.0}, index=Y.index)
    ds = Dataset(X=X, Y=Y, X_pred=X.iloc[[-1]], pred_anchor=Y.index[-1], anchors=Y.index,
                 extra={"SPY": (X.copy(), Y.copy())})
    fold = walk_forward(Y, CFG)[3]
    Xtr, Ytr = _rows(ds, fold.train, pool=True)
    assert len(Xtr) == 2 * len(fold.train)
    assert Ytr["next_anchor"].max() < fold.val[0]
    Xno, _ = _rows(ds, fold.train, pool=False)
    assert len(Xno) == len(fold.train)


def test_weekly_walk_forward_uses_only_known_labels():
    """逐周前推：每个测试周 t 的训练/验证标签必须在 t 收盘时已知；不触碰保留集。"""
    from qqqnn.validation.splits import weekly_walk_forward

    Y = _weekly_Y()
    folds = weekly_walk_forward(Y, CFG, "2013-01-01", "2023-12-31")
    assert len(folds) > 500
    for f in folds[:: 25] + folds[-3:]:
        t = f.test[0]
        known = f.train.union(f.val)
        assert Y.loc[known, "next_anchor"].max() <= t
        assert t not in known
        assert Y.loc[f.train, "next_anchor"].max() < f.val[0]
    assert all(Y.loc[f.test, "next_anchor"].max() < pd.Timestamp("2024-01-01") for f in folds)


# —— 日度样本（每天一行，目标是自然周最后一个交易日）——

def _daily_Y(start="2008-01-02", end="2026-11-27"):
    from qqqnn.targets import make_targets_daily

    days = calendar.rule_trading_days(start, end)
    close = pd.Series(np.linspace(100, 300, len(days)), index=days)
    return make_targets_daily(close, days, calendar.target_ends(days), -0.03)


def test_daily_targets_match_hand_calculation():
    from qqqnn.targets import make_targets_daily

    days = pd.DatetimeIndex(["2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11",
                             "2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18"])
    close = pd.Series([100, 101, 99, 102, 104, 103, 105, 104, 106, 108.0], index=days)
    Y = make_targets_daily(close, days, calendar.target_ends(days), -0.03)
    assert Y.loc["2026-12-08", "next_anchor"] == pd.Timestamp("2026-12-11")  # 周二 → 本周五
    assert Y.loc["2026-12-08", "y_ret"] == pytest.approx(104 / 101 - 1)
    assert Y.loc["2026-12-08", "h"] == 3 and Y.loc["2026-12-08", "week_end"] == 0
    assert Y.loc["2026-12-11", "next_anchor"] == pd.Timestamp("2026-12-18")  # 周五 → 下周五
    assert Y.loc["2026-12-11", "week_end"] == 1 and Y.loc["2026-12-11", "h"] == 5
    assert pd.Timestamp("2026-12-14") in Y.index and pd.Timestamp("2026-12-18") not in Y.index  # 最后一天没有下一周


def test_daily_walk_forward_purges_overlapping_labels():
    """日度样本的标签窗口互相重叠：训练和验证的标签都必须在测试年开始之前结束，且留出 embargo。"""
    Y = _daily_Y()
    folds = walk_forward(Y, CFG)
    assert folds
    for f in folds:
        start = f.test[0]
        assert Y.loc[f.train, "next_anchor"].max() < start
        assert Y.loc[f.val, "next_anchor"].max() < start
        assert Y.loc[f.train, "next_anchor"].max() < f.val[0]  # 训练标签不伸进验证期
        assert len(f.val) == CFG["validation"]["inner_val_weeks"] * 5
        assert (Y.loc[f.test, "next_anchor"] < pd.Timestamp("2024-01-01")).all()


def test_target_window_features_use_only_schedule():
    """日历类特征只依赖提前公布的日程：截断行情数据不影响已有日期的取值。"""
    panel = _fake_panel()
    names = ["fomc_next_week", "cpi_next_week", "opex_next_week", "month_end_next_week", "short_week_next",
             "days_left"]
    full = build_daily_features(panel, names)
    cut = panel["MAIN"].index[500]
    short = build_daily_features({k: v[v.index <= cut] for k, v in panel.items()}, names)
    pd.testing.assert_frame_equal(full.loc[:cut], short)


def test_target_days_for_midweek_and_friday():
    from qqqnn.pipeline import target_days

    end, days = target_days(pd.Timestamp("2026-12-09"))  # 周三 → 本周五，剩周四、周五
    assert end == pd.Timestamp("2026-12-11") and days == [pd.Timestamp("2026-12-10"), pd.Timestamp("2026-12-11")]
    end, days = target_days(pd.Timestamp("2026-12-24"))  # 圣诞前周四是本周最后一个交易日 → 下一周
    assert end == pd.Timestamp("2026-12-31") and len(days) == 4
