"""挖因子、逐日走向标签、出手规则的防泄漏测试。"""

import numpy as np
import pandas as pd

from qqqnn.data import calendar
from qqqnn.features import mining
from qqqnn.targets import PATH_COLS, make_targets_daily
from qqqnn.validation.scorecard import add_calls

MCFG = {"mining": {"end": "2016-01-01", "fdr_q": 0.1, "min_same_sign": 0.5, "min_coverage": 0.5,
                   "max_corr": 0.7, "top_k": 5},
        "sample_start": "2010-01-01", "target": {"symbol": "QQQ"},
        "data": {"yahoo_daily": {"QQQ": {}, "SPY": {}, "XLK": {}, "^VIX": {}}, "fred": {}}}


def _panel(seed=0):
    days = pd.bdate_range("2009-01-01", "2018-12-31")
    rng = np.random.default_rng(seed)
    p = {k: pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days)))), index=days)
         for k in ("TARGET", "SPY", "XLK")}
    p["^VIX"] = pd.Series(20 + rng.normal(0, 1, len(days)).cumsum() * 0.1, index=days)
    return p, days


def _Y(close, days):
    anchors = calendar.complete_trading_days(days, pd.Timestamp("2019-01-10"))
    return make_targets_daily(close, anchors, calendar.target_ends(anchors), -0.03)


def test_mining_ignores_labels_after_end():
    """挖掘期之后的标签怎么变，筛选结果都必须完全一样。"""
    p, days = _panel()
    Y = _Y(p["TARGET"], days)
    ex = pd.DataFrame(index=days)
    a = mining.screen(MCFG, p, Y, ex, log=lambda *_: None)
    Y2 = Y.copy()
    late = Y2["next_anchor"] >= pd.Timestamp(MCFG["mining"]["end"])
    Y2.loc[late, "y_ret"] = -Y2.loc[late, "y_ret"] * 5
    b = mining.screen(MCFG, p, Y2, ex, log=lambda *_: None)
    pd.testing.assert_frame_equal(a["candidates"], b["candidates"])


def test_path_labels_stay_inside_target_window():
    p, days = _panel()
    Y = _Y(p["TARGET"], days)
    for k, c in enumerate(PATH_COLS, start=1):
        assert Y.loc[Y["h"] < k, c].isna().all()  # 目标期之外不标注
        ok = Y["h"] >= k
        assert Y.loc[ok, c].notna().all()
    # 周五锚点：5 天都有标签，第 5 天就是整周涨跌
    fri = Y[(Y["week_end"] == 1) & (Y["h"] == 5)]
    assert (fri["y_up_h5"] == fri["y_up"]).all()


def test_calls_use_only_past_predictions():
    idx = pd.bdate_range("2012-01-06", periods=400, freq="W-FRI")
    rng = np.random.default_rng(1)
    oof = pd.DataFrame({"p_up": rng.uniform(0.4, 0.7, len(idx))}, index=idx)
    Y = pd.DataFrame({"week_end": 1.0, "y_up": 1.0}, index=idx)
    conf = {"hi_q": 0.75, "lo_q": 0.1, "min_history": 52}
    a = add_calls(oof, Y, conf)
    cut = idx[200]
    oof2 = oof.copy()
    oof2.loc[oof2.index > cut, "p_up"] = 0.99
    b = add_calls(oof2, Y, conf)
    pd.testing.assert_frame_equal(a.loc[:cut], b.loc[:cut])
    assert (a["call"].iloc[:52] == 0).all()  # 历史不足时不出手
