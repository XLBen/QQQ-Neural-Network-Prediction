import numpy as np
import pandas as pd
import pytest

from qqqnn import audit23 as a


def test_feature_and_label_embargo():
    hist = a.History()
    days = pd.date_range("2022-01-07", periods=6, freq="W-FRI")
    hist.advance(days[0])
    hist.settle(days[1], np.ones(6), np.array([0.01]), 4.0, np.array([1.0, 2.0]))
    assert not hist.paths and not hist.ratios
    hist.advance(days[1])
    assert len(hist.paths) == 1 and not hist.y and not hist.ratios
    hist.settle(days[2], np.ones(6), np.array([-0.1]), 2.0, np.ones(2))
    hist.advance(days[2])
    assert hist.y == [1.0] and hist.crashes == 0
    assert np.array_equal(hist.ratios[0], [4.0, 2.0])
    hist.settle(days[3], None, np.array([0.1]), 1.0, np.ones(2))
    hist.advance(days[4])
    assert not hist.paths and hist.crashes == 1
    with pytest.raises(ValueError):
        hist.advance(days[4])


def test_block_unsettled():
    state = a.History()
    state.advance(pd.Timestamp("2023-01-06"))
    state.settle(pd.Timestamp("2023-01-20"), None, np.ones(2), 1.0, np.ones(2))
    with pytest.raises(ValueError):
        state.advance(pd.Timestamp("2023-01-13"))
    assert not state.paths and state.n == 0


def test_logistic_prior_and_warm_start():
    y = np.array([0.0] * 20 + [1.0] * 60)
    x = np.zeros((80, 6))
    x[:, 0] = 1.0
    beta, freq = a.logistic(x, y, np.zeros(6))
    assert a.restore_prior(beta[0], freq) == pytest.approx(0.75)
    assert 0.5 < a.restore_prior(-0.2, freq) < freq
    x[:, 1] = y * 2 - 1
    beta, freq = a.logistic(x, y, beta)
    assert a.restore_prior(x[0] @ beta, freq) < 0.5 < a.restore_prior(x[-1] @ beta, freq)
    assert np.allclose(beta, a.logistic(x, y, np.ones(6) * 0.1)[0])
    with pytest.raises(ValueError):
        a.logistic(x, np.ones(80), beta)


def test_independent_scales_and_tail():
    h = a.History()
    h.ratios.extend([np.array([0.5, 2.0])] * 26)
    h.n = 26
    x, (prob, freq, v, rate) = h.predict(np.array([2.0, 3.0]))
    assert (x, prob, freq) == (None, None, None)
    assert np.allclose(v, [1.5, 4.5])
    assert rate == pytest.approx(0.5 / 27)


def test_calendar_and_missing_window(monkeypatch):
    assert len(a.anchors()) == 243
    monkeypatch.setattr(a, "paired_weeks", lambda: iter([]))
    with pytest.raises(ValueError):
        a.audit()


def test_half_day_grid():
    start, end = pd.Timestamp("2023-11-22"), pd.Timestamp("2023-11-24")
    times = [str(x + pd.Timedelta(minutes=5)) for x in a.calendar.session_slots(end)[2::3]]
    assert len(times) == 14
    pred = dict(times=times, h=1, p_up=0.5, p_crash=0.1, variance=1.0)
    t = dict(
        times=times,
        cutoff="2023-11-22",
        model_id="B1",
        observed=[True] * 14,
        log_returns=[0.1] * 14,
        realized_variance=1.0,
    )
    assert len(a.validate_grid(start, end, pred, pred, t)) == 14
    with pytest.raises(ValueError):
        a.validate_grid(start, end, pred, pred, t | dict(times=times[::-1]))
    with pytest.raises(ValueError):
        a.validate_grid(start, end, pred, pred, t | dict(observed=[True] * 13 + [False]))
