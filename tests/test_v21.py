"""研究功能的无训练验收。"""

import json
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

from qqqnn.data import calendar
from qqqnn.v2 import kaggle, repair, service
from qqqnn.v2.contracts import config
from qqqnn.v2.evaluation import kernel_score
from qqqnn.v2.inference import fieller, hac
from qqqnn.v2.paths import adaptive
from qqqnn.v2.snapshot import Day
from qqqnn.v2.tail import pot
from qqqnn.v2.training import Progress


def records(n):
    return [
        dict(
            available_at=str(d),
            target_end=str(d.date()),
            h=5,
            week_end=True,
            origin="oof",
            forecast_id=str(i),
            center=0.0,
            raw_radius=0.01,
            actual_log_return=-0.001 * (i + 1),
            variance=0.0001,
            path_ratio=(i + 1) * 0.2,
        )
        for i, d in enumerate(pd.date_range("2016-01-01", periods=n, freq="W-FRI"))
    ]


def test_feedback():
    rows = records(40)
    cfg = config()
    initial = adaptive(rows, "2023", 5, True, cfg)
    misses = [r | dict(miss=True, path_miss=False) for r in rows]
    revised = adaptive(misses + misses, "2023", 5, True, cfg)
    assert revised["count"] == 40
    assert revised["scale"] > initial["scale"]
    assert revised["band"] < initial["band"]
    assert adaptive(misses, "2015", 5, True, cfg)["band"] is None
    assert adaptive(misses, "2023", 3, False, cfg)["count"] == 0


def test_tail():
    cfg = config()
    assert pot(records(5), "2023", 0.0001, 0, cfg)["p_crash"] is None
    rows = records(350)
    quantiles = (np.arange(len(rows)) + 0.5) / len(rows)
    for r, z in zip(rows, -np.log1p(-quantiles), strict=True):
        r["actual_log_return"] = -0.01 * z
    out = pot(rows, "2023", 0.0001, 0, cfg)
    assert 0 < out["p_crash"] < 0.1 and out["es_loss"] > out["var_loss"]
    assert pot(rows, "2023", 0.01, 0, cfg)["p_crash"] is None


def test_joint():
    x = np.array([[1, 1], [-1, -1]]) * 0.01
    opposite = x * [1, -1]
    assert np.array_equal(np.sort(x, axis=0), np.sort(opposite, axis=0))

    def loss(paths):
        return sum(kernel_score(paths, y, [0.01]) for y in x)

    assert loss(x) < loss(opposite)


def test_dual():
    idx = pd.date_range("2016-02-02 11:15", periods=15, freq="min")
    minutes = pd.DataFrame(dict(Open=1.0, Low=0.9, High=1.1, Close=1.0, Volume=20), index=idx)
    existing = minutes.iloc[[0, 10]]
    gap = idx[5:6]
    assert len(repair.verify_sources(minutes, minutes, existing, gap)) == 1
    other = minutes.copy()
    other.loc[idx[9], "Close"] = 1.05
    with pytest.raises(ValueError, match="冲突"):
        repair.verify_sources(minutes, other, existing, gap)


def test_secondary(tmp_path, monkeypatch):
    monkeypatch.setattr(repair, "ROOT", tmp_path)
    folder = tmp_path / service.load_config()["paths"]["data_raw"] / "alpha_vantage"
    folder.mkdir(parents=True)
    p = folder / "TEST_2016-02-02_1min_raw.csv"
    p.write_text("timestamp,open,high,low,close,volume\n2016-02-02 16:20:00+00:00,10,11,9,10,99\n")
    df = repair.secondary("TEST", pd.Timestamp("2016-02-02"))
    assert df.index[0].hour == 11


def test_ratios():
    assert fieller([7, 10], np.zeros((2, 2)))["intervals"][0] == pytest.approx([70, 70])
    assert fieller([1, 0], np.diag([0.0, 1.0]))["kind"] == "分裂"
    assert fieller([0, 0], np.eye(2))["kind"] == "全实数"
    assert fieller([1, 0], np.zeros((2, 2)))["kind"] == "空集"
    assert np.all(np.linalg.eigvalsh(hac(np.arange(60).reshape(-1, 3), 3)) >= -1e-10)


def test_resume(tmp_path):
    import torch

    old = Progress(tmp_path / "old", "window1")
    old.save("select", dict(epoch=2, weights=torch.tensor([1.0])))
    new = Progress(tmp_path / "new", "window1", old.path)
    assert new.load("select")["epoch"] == 2
    assert new.load("refit") is None
    new.save("select", dict(epoch=3))
    assert new.load("select")["epoch"] == 3
    with pytest.raises(ValueError):
        Progress(tmp_path / "new", "wrong-window").load("select")


def test_batch(tmp_path, monkeypatch):
    cfg = config() | dict(device="cpu", min_weeks=5, inner_min_weeks=2, validation_weeks=3)
    days = [
        Day(d, np.full(79, 0.0001)) for d in calendar.rule_trading_days("2023-01-03", "2023-08-04")
    ]
    monkeypatch.setattr(service, "_snapshot", lambda *args: (days, 100.0))
    monkeypatch.setattr(kaggle, "results", lambda: tmp_path)
    monkeypatch.setattr(kaggle, "config", lambda: cfg)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(sys, "path", list(sys.path))
    path = kaggle.prepare("2023-08-04", "M1", "2023-07-21")
    ns = {}
    for c in json.loads(path.read_text(encoding="utf8"))["cells"]:
        if c["cell_type"] == "code":
            assert not ns.get("APPROVE_TRAINING")
            ns["fit"] = lambda *a, **k: pytest.fail("未允许拟合")
            exec("".join(c["source"]), ns)
    assert len(ns["job"]["tasks"]) == 3
    for task in ns["job"]["tasks"]:
        subset, d = ns["window"](task)
        assert subset.target_end.max() <= d
    assert not ns["cfg"]["training_enabled"]
