import hashlib
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from qqqnn import challenger as c
from qqqnn import paired_job
from qqqnn.v2 import kaggle, service


def test_embargo_and_continuity():
    o = c.Online()
    days = pd.date_range("2020-01-03", periods=6, freq="W-FRI")
    o.advance(days[0])
    o.settle(days[1], np.ones(4), 0.01, 3, 1)
    assert not o.returns and not o.ratios
    o.advance(days[1])
    assert len(o.returns) == 1 and not o.ratios and o.xtx[0, 0] == 0
    o.settle(days[2], None, -0.01, 1, 1)
    o.advance(days[2])
    assert list(o.ratios) == [3] and o.xtx[0, 0] == 1
    assert o.predict(1, 4)[4] == pytest.approx(2 * 29 / 27)
    o.settle(days[3], None, 0.02, 1, 1)
    o.advance(days[4])
    assert not o.returns
    with pytest.raises(ValueError):
        o.advance(days[4])


def test_no_unrevealed_labels():
    o = c.Online()
    o.advance(pd.Timestamp("2021-01-08"))
    o.settle(pd.Timestamp("2021-01-22"), None, 0.02, 2, 1)
    with pytest.raises(ValueError):
        o.advance(pd.Timestamp("2021-01-15"))
    assert not o.ratios and not o.returns


def test_degenerate_direction():
    d = c.direction([0.6, 0.7, 0.8], [True, False, True])
    assert d["degenerate"] and d["balanced_accuracy"] == 0.5 and d["down_recall"] == 0


def test_scale_inversion():
    drift, q = c.unscaled(
        dict(
            times=["2023-03-06 09:45", "2023-03-06 10:00", "2023-03-07 09:45"],
            scale=2,
            center=0.011,
            log_quantiles=[[0.006, 0.009, 0.013]],
        )
    )
    assert np.allclose(drift, [0.004, 0.007, 0.011])
    assert np.allclose(q, [0.005, 0.008, 0.012])


def test_paired_preflight_and_export(tmp_path, monkeypatch):
    def fake(day, v, first):
        p = tmp_path / v / "x.ipynb"
        meta = dict(model_id=v, cutoff=day, train_end="2023-11-17")
        service.write_once(p.parent / "manifest.json", dict(tasks=[meta], job_sha256=v))
        service.write_once(
            p, dict(cells=[kaggle.cell("title", False), kaggle.cell("APPROVE_TRAINING=False")])
        )
        return p

    monkeypatch.setattr(kaggle, "prepare", fake)
    day = "2023-12-01"
    nb = service.read(paired_job.prepare(day))
    env = dict(
        json=json, output=tmp_path, write_once=service.write_once, hashlib=hashlib, CHECKSUM="M1"
    )
    for cell in nb["cells"][1:]:
        exec("".join(cell["source"]), env)
    assert not list(tmp_path.glob("*.zip"))
    task = env["BASE_TASKS"][0] | dict(model_id="M1")
    src = tmp_path / f"qqq-{day}-M1.json"
    service.write_once(
        src,
        dict(
            job_sha256="M1",
            meta=task,
            model=dict(har={"x": 1}, variant="M1", train_end=task["train_end"]),
        ),
    )
    env.update(APPROVE_TRAINING=True, job=dict(tasks=[task]))
    exec(paired_job.EXPORT, env)
    with zipfile.ZipFile(tmp_path / "paired-M1.zip") as z:
        assert len(z.namelist()) == 2
        assert json.loads(z.read(f"qqq-{day}-B1.json"))["model"]["har"] == {"x": 1}
    env["BASE_TASKS"][0]["cutoff"] = "2023-11-24"
    with pytest.raises(ValueError):
        exec(paired_job.EXPORT, env)


def test_missing_weeks_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "results", lambda: tmp_path)
    with pytest.raises(ValueError, match="52"):
        c.compare()
