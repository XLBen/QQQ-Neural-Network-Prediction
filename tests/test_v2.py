"""只用手工样本和临时文件。不运行拟合、回测、下载或真实预测。"""

import numpy as np
import pandas as pd
import pytest

from qqqnn.data import calendar
from qqqnn.v2 import service
from qqqnn.v2.contracts import config, guard, require_training, validate, write_once
from qqqnn.v2.evaluation import compare, crps, fair, score
from qqqnn.v2.paths import calibration, simulate, summary
from qqqnn.v2.snapshot import Day, asof, samples, schedule, session
from qqqnn.v2.splits import split, weights
from qqqnn.v2.training import qlike


def test_locked(tmp_path, monkeypatch):
    cfg = config()
    assert not cfg["training_enabled"]
    with pytest.raises(PermissionError):
        require_training(cfg | {"training_enabled": True})
    with pytest.raises(PermissionError):
        guard("2024-01-01", cfg)
    with pytest.raises(ValueError):
        validate({"schema": 1}, cfg)
    monkeypatch.setattr(service, "results", lambda: tmp_path)
    with pytest.raises(ValueError, match="不执行自动训练"):
        service.predict("2023-07-03", "2023-06-30", "M1")
    assert not list(tmp_path.iterdir())


def test_no_overwrite(tmp_path):
    path = tmp_path / "sub" / "file.json"
    write_once(path, {"a": 1})
    with pytest.raises(FileExistsError):
        write_once(path, {"a": 2})
    assert service.read(path) == {"a": 1}


def test_late_revision():
    rows = pd.DataFrame(
        dict(
            symbol=["x"] * 2,
            event_at=["2023-01-01"] * 2,
            source=["test"] * 2,
            revision=[1, 2],
            hash=["aa", "bb"],
            available_at=["2023-01-03T20:00Z", "2023-01-03T23:00Z"],
        )
    )
    assert asof(rows, "2023-01-03 16:15").revision.tolist() == [1]


def test_half_session():
    day = pd.Timestamp("2023-11-24")
    slots = calendar.session_slots(day)
    assert len(slots) == 42
    bars = pd.DataFrame({"Open": 101.0, "Close": 102.0}, index=slots)
    d = session(day, bars, 100.0, 102.0, 0.001)
    assert d.variance == pytest.approx(np.log(1.01) ** 2 + np.log(102 / 101) ** 2)
    with pytest.raises(ValueError):
        session(day, bars.iloc[:-1], 100.0, 102.0, 0.001)
    with pytest.raises(ValueError):
        session(day, bars, 100.0, 105.0, 0.001)
    assert len(schedule("2023-11-17")) == 4


def fake_days():
    return [
        Day(day, np.full(1 + len(calendar.session_slots(day)), 0.0001 * (i % 5 + 1)))
        for i, day in enumerate(calendar.rule_trading_days("2023-08-01", "2023-11-17"))
    ]


def test_week_split():
    cfg = config() | dict(min_weeks=2, validation_weeks=2)
    data = samples(fake_days(), cfg)
    train, val = split(data, "2023-11-17", cfg)
    assert train.target_end.max() < val.cutoff.min()
    assert set(train.target_end).isdisjoint(val.target_end)
    assert weights(train).sum() == pytest.approx(train.target_end.nunique())


def test_generated_grid():
    hist = fake_days()
    hist = hist[: next(i for i, x in enumerate(hist) if x.date == pd.Timestamp("2023-11-03")) + 1]
    cfg = config() | dict(paths=10)
    grid, slots, info = simulate(hist, schedule("2023-11-03"), 0.002, cfg)
    assert grid.shape == (10, 395)
    assert len(slots) == len(info["times"]) == 130
    assert info["times"][0].endswith("09:45:00")
    assert slots[-1] == 394


def test_probabilities():
    grid = np.array([[-0.1, 0.02], [0.0, -0.05], [0.02, 0.01], [0.01, -0.01]])
    m = summary(grid, [0, 1], 100.0, config())
    assert m["p_up"] == 0.5 and m["p_crash"] == 0.25 and m["grid_down"] == 0.5
    assert len(m["levels"]) == 21
    assert crps(np.zeros((21, 2)), m["levels"], [0.0, 0.0]) == 0
    assert fair(np.zeros((5, 2)), [0.0, 0.0]) == 0
    assert qlike(1, 1) == 0
    with pytest.raises(ValueError):
        qlike(-1, 2)


def test_calibration_clock():
    cfg = config() | dict(min_calibration=1)
    row = dict(
        origin="oof",
        forecast_id="a",
        available_at="2023-11-03 16:00",
        target_end="2023-11-03",
        center=0.0,
        actual_log_return=-0.04,
        raw_radius=0.02,
        h=5,
        week_end=True,
    )
    assert calibration([row], "2023-11-03 15:59", 5, True, cfg) == (1.0, "未校准", 0)
    assert calibration([row, row], "2023-11-03 16:01", 5, True, cfg)[::2] == (2.0, 1)
    assert calibration([row], "2023-11-03 16:01", 4, False, cfg)[2] == 0


def test_score_boundaries():
    cfg = config()
    with pytest.raises(PermissionError):
        score(dict(target_end="2024-01-05"), {}, cfg)
    rows = [
        dict(target_end=str(d.date()), week_end=True, model_id=m, crps=x)
        for d in pd.date_range("2022-01-07", periods=20, freq="W-FRI")
        for m, x in zip(["B0", "B1", "M1", "O"], [10, 8, 6.5, 5], strict=True)
    ]
    assert compare(rows, cfg)["skill"] == pytest.approx(70.0)
    for r in rows:
        if r["model_id"] == "O":
            r["crps"] = 10
    assert compare(rows, cfg)["skill"] is None


def test_pages(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from qqqnn.config import ROOT

    monkeypatch.setattr(service, "results", lambda: tmp_path)
    page = AppTest.from_file(str(ROOT / "app" / "Home.py"), default_timeout=20).run()
    assert not page.exception
    page.button[0].click().run()
    assert not page.exception and page.title[0].value == "研究方法与参考文献"
    assert page.selectbox[0].value == "路径与校准"
    for tab in ["验证报告", "训练流程", "预测存档", "方法论文", "预测工作台"]:
        page.sidebar.radio[0].set_value(tab).run()
        assert not page.exception
    assert not list(tmp_path.iterdir())


def test_shadow_contract_without_model(tmp_path, monkeypatch):
    from qqqnn.v2.contracts import digest

    monkeypatch.setattr(service, "results", lambda: tmp_path)
    cfg = config() | dict(paths=20, min_blocks=2)
    monkeypatch.setattr(service, "config", lambda: cfg)
    days = fake_days()
    cutoff = "2023-11-03"
    past = [d for d in days if d.date <= pd.Timestamp(cutoff)]
    monkeypatch.setattr(
        service, "_snapshot", lambda d, c: ([s for s in days if s.date <= d], 100.0)
    )
    monkeypatch.setattr(service, "predict_variance", lambda model, rows: np.array([0.001]))
    meta = dict(
        schema=2,
        cutoff=cutoff,
        train_end="2023-10-01",
        model_id="M1",
        seed=cfg["seed"],
        config_hash=digest(cfg),
        data_hash=service._hash(past),
        feature_hash=service._version(),
        git_sha="test",
        calendar_version=service._calendar_hash(),
    )
    root = tmp_path / "v2"
    write_once(root / "bundles" / cutoff / "M1.json", dict(meta=meta, model=dict(variant="M1")))
    service.predict(cutoff, cutoff, "M1")
    service.make_truth(cutoff, "M1")
    source = root / "truth" / cutoff / "M1.json"
    service.evaluate(source)
    rows = service.archive("验证")
    assert {r["model_id"] for r in rows} == {"M1", "B0", "O"}
    assert len(service.report(rows, True)["rows"]) == 3
    with pytest.raises(FileExistsError):
        service.evaluate(source)
    assert not (tmp_path / "live").exists()
