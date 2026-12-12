"""离线预检和手写权重结构的导入测试。不运行拟合。"""

import json
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from qqqnn.data import calendar
from qqqnn.v2 import kaggle, service
from qqqnn.v2.contracts import config
from qqqnn.v2.snapshot import Day, features, samples
from qqqnn.v2.training import resolve_device


def history():
    dates = calendar.rule_trading_days("2023-01-03", "2023-08-04")
    return [Day(dt, np.full(79, 0.00001 * (1 + i % 9))) for i, dt in enumerate(dates)]


def test_quarantine():
    cfg = config()
    days = history()
    missing = days[52].date
    days[52] = replace(days[52], steps=np.empty(0), issue="缺失")
    data = samples(days, cfg)
    assert not ((data.cutoff <= missing) & (data.target_end >= missing)).any()
    assert not data.cutoff.isin([x.date for x in days[52:74]]).any()
    with pytest.raises(ValueError, match="隔离"):
        features(days[:60], pd.DatetimeIndex([days[60].date]), cfg)


def test_devices():
    assert resolve_device("auto", False) == "cpu"
    assert resolve_device("auto", True) == "cuda"
    assert resolve_device("cpu", True) == "cpu"
    with pytest.raises(RuntimeError):
        resolve_device("cuda", False)


def test_cross_year():
    with pytest.raises(PermissionError):
        kaggle.prepare("2023-12-29")


def test_offline(tmp_path, monkeypatch):
    cfg = config() | dict(device="cpu", min_weeks=5, inner_min_weeks=2, validation_weeks=3)
    days = history()
    monkeypatch.setattr(service, "_snapshot", lambda date, settings: (days, 100.0))
    monkeypatch.setattr(service, "results", lambda: tmp_path)
    monkeypatch.setattr(kaggle, "results", lambda: tmp_path)
    monkeypatch.setattr(kaggle, "config", lambda: cfg)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    notebook = kaggle.prepare("2023-08-04", "M1")
    assert notebook == kaggle.prepare("2023-08-04", "M1")
    ns = {}
    for c in service.read(notebook)["cells"]:
        if c["cell_type"] == "code":
            if "APPROVE_TRAINING" in ns:
                assert ns["APPROVE_TRAINING"] is False
            if "fit" in ns:
                ns["fit"] = lambda *a: pytest.fail("禁止训练")
            exec("".join(c["source"]), ns)
    assert not ns["cfg"]["training_enabled"] and "model" not in ns
    assert "curve" not in ns["rows"].columns
    assert set(ns["job"]["modules"]) == {"training.py", "contracts.py", "splits.py"}
    assert ns["rows"].target_end.max() <= pd.Timestamp("2023-08-04")
    meta = ns["meta"]
    layers = [(np.zeros((o, i)).tolist(), [0] * o) for i, o in [(10, 32), (32, 16), (16, 1)]]
    model = dict(
        variant="M1",
        train_end=meta["train_end"],
        har=dict(center=[0] * 5, scale=[1] * 5, coef=[0] * 5, intercept=0),
        net=dict(transform=dict(center=[0] * 10, scale=[1] * 10), layers=layers),
    )
    output = tmp_path / "model.json"
    bundle = dict(model=model, meta=meta, job_sha256=ns["CHECKSUM"])
    output.write_text(json.dumps(bundle))
    kaggle.restore(output)
    with pytest.raises(FileExistsError):
        kaggle.restore(output)
    model["net"]["layers"][0][1].pop()
    output.write_text(json.dumps(bundle))
    with pytest.raises(ValueError):
        kaggle.restore(output)
