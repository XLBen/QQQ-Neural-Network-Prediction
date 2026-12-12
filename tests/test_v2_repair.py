"""成交缺口、跨日收益及修订隔离均用合成行情。"""

import numpy as np
import pandas as pd
import pytest

from qqqnn.data import calendar
from qqqnn.v2 import repair
from qqqnn.v2.contracts import config
from qqqnn.v2.evaluation import score
from qqqnn.v2.paths import summary
from qqqnn.v2.snapshot import session


def bars(index):
    return pd.DataFrame(
        dict(Open=100.0, Close=100.0, High=101.0, Low=99.0, Volume=10.0), index=index
    )


@pytest.mark.parametrize(
    "date,indices",
    [
        ("2020-03-09", (1, 2)),
        ("2020-03-12", (2, 3)),
        ("2020-03-16", (1, 2)),
        ("2020-03-18", (42, 43)),
    ],
)
def test_halt_only_whole_intervals(date, indices):
    slots = pd.DatetimeIndex(calendar.session_slots(pd.Timestamp(date)))
    data = bars(slots)
    data.loc[slots[indices[-1] + 1], "Close"] = 101.0
    data = data.drop(slots[list(indices)])
    halt = config()["market_halts"][date]
    out = session(date, data, 99.0, 100.0, 0.003, halt=halt)
    assert out.halted == indices
    assert not out.steps[np.array(indices) + 1].any()
    assert out.steps[indices[-1] + 2] == pytest.approx(np.log(1.01))
    with pytest.raises(ValueError):
        session(date, data.drop(slots[indices[-1] + 1]), 99.0, 100.0, 0.003, halt=halt)


def test_close_bridge():
    date = "2020-03-13"
    slots = calendar.session_slots(pd.Timestamp(date))
    data = bars(slots)
    pair = config()["reviewed_close"][config()["symbol"]][date]
    data.loc[slots[-1], ["Low", "High", "Close"]] = [190.0, 195.0, pair[1]]
    with pytest.raises(ValueError):
        session(date, data, 190.0, pair[0], 0.003)
    out = session(date, data, 190.0, pair[0], 0.003, reviewed=pair)
    assert out.reviewed and out.steps.sum() == pytest.approx(np.log(pair[0] / 190))
    with pytest.raises(ValueError):
        session(date, data, 190.0, pair[0] - 0.05, 0.003, reviewed=pair)
    data.loc[slots[-1], "Low"] = 193.0
    with pytest.raises(ValueError):
        session(date, data, 190.0, pair[0], 0.003, reviewed=pair)


def test_patch_no_overwrite(monkeypatch, tmp_path):
    day = pd.Timestamp("2016-02-02")
    slots = pd.DatetimeIndex(calendar.session_slots(day))
    data = bars(slots.delete(22))
    raw = data.copy()
    minutes = bars(pd.date_range(slots[21], periods=15, freq="min"))
    monkeypatch.setattr(repair, "results", lambda: tmp_path)
    monkeypatch.setattr(repair, "_fetch", lambda *_: minutes)
    dates = pd.DatetimeIndex([day])
    patched = repair.overlay(data, dates, config(), fetch=True)
    assert patched.index.equals(slots) and patched.at[slots[22], "Volume"] == 50
    pd.testing.assert_frame_equal(data, raw)
    pd.testing.assert_frame_equal(patched, repair.overlay(data, dates, config()))
    with pytest.raises(ValueError):
        repair.aggregate(minutes.iloc[:-1], data, slots[22:23])
    minutes.loc[minutes.index[0], "Open"] = 99.5
    with pytest.raises(ValueError):
        repair.aggregate(minutes, data, slots[22:23])


def test_masked_crps():
    times = ["2020-03-09 09:45:00", "2020-03-09 10:00:00"]
    base = dict(times=times, target_end="2020-03-09", forecast_id="test")
    pred = (
        base
        | summary(np.zeros((3, 2)), [0, 1], 100.0, config())
        | dict(week_end=False, model_id="M1")
    )
    truth = base | dict(
        available_at=times[-1],
        truth_id="truth",
        log_returns=[0.1, 0.0],
        observed=[False, True],
        grid_min=0.0,
        grid_max=0.1,
    )
    row = score(pred, truth, config())
    assert row["crps"] == 0 and row["skipped_points"] == row["valid_points"] == 1
    with pytest.raises(ValueError):
        score(pred, truth | dict(observed=[True, False]), config())


def test_missing_week_blocks_inference():
    from qqqnn.v2.evaluation import compare

    rows = [
        dict(target_end=str(d.date()), week_end=True, model_id=m, crps=x)
        for d in pd.date_range("2022-01-07", periods=21, freq="W-FRI").delete(10)
        for m, x in zip(["B0", "B1", "M1", "O"], [10, 8, 6.5, 5], strict=True)
    ]
    result = compare(rows, config())
    assert result["skill"] is None and "warning" in result
