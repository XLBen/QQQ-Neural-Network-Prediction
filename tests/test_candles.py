"""逐根 K 线：合成、防泄漏、选线、存档与 Kaggle 导入。只用合成行情和极小网络。"""

import hashlib
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from qqqnn.candles import data, decode, job, score, service
from qqqnn.candles import model as net
from qqqnn.data import calendar


def tiny():
    cfg = data.settings()
    cfg["model"] |= dict(dim=16, layers=1, heads=2)
    cfg["train"] |= dict(max_epochs=2, validation_weeks=8)
    cfg["decode"] |= dict(samples=6)
    return cfg


def bars(start="2023-01-03", end="2023-08-04", seed=0):
    rng = np.random.default_rng(seed)
    times = pd.DatetimeIndex([t for d in calendar.rule_trading_days(start, end) for t in calendar.session_slots(d)])
    close = 300 * np.exp(np.cumsum(rng.standard_t(4, len(times)) * 5e-4))
    o = np.r_[300, close[:-1]] * np.exp(rng.normal(0, 1e-4, len(times)))
    wick = np.abs(rng.normal(0, 3e-4, (2, len(times))))
    return pd.DataFrame(
        dict(
            Open=o,
            High=np.maximum(o, close) * np.exp(wick[0]),
            Low=np.minimum(o, close) * np.exp(-wick[1]),
            Close=close,
            Volume=rng.lognormal(12, 0.4, len(times)),
        ),
        index=times,
    )


@pytest.fixture
def market(monkeypatch, tmp_path):
    frames = {}

    def load(cfg, source, name):
        return frames.setdefault(name, bars(seed=len(frames)))

    monkeypatch.setattr(data.store, "load", load)
    cfg = tiny() | dict(start="2023-01-03")
    for module in (data, job, service):
        monkeypatch.setattr(module, "settings", lambda: json.loads(json.dumps(cfg)))
    monkeypatch.setattr(job, "folder", lambda: tmp_path)
    monkeypatch.setattr(service, "ROOT", tmp_path)
    return frames


def view_of(cutoff, assets=False):
    cfg = data.settings()
    return net.Panel(data.panel(cutoff, cfg, assets=assets), cfg)


def test_aggregate_matches_raw_and_half_day():
    raw = bars("2023-06-30", "2023-07-07")
    g = data.grid("2023-06-30", pd.Timestamp("2023-07-07"), 3)
    out = data.aggregate(raw, g["time"], 15)
    assert (g["day"] == 1).sum() == 14  # 07-03 半日市 13:00 收盘
    assert (g["day"] == 0).sum() == 26
    first = raw.iloc[:3]
    assert out[:, 0] == pytest.approx([first.Open.iloc[0], first.High.max(), first.Low.min(), first.Close.iloc[-1], first.Volume.sum()])


def test_components_rebuild_exact_candles(market):
    view = view_of("2023-07-28")
    d = int(np.flatnonzero(view.date == net.day_number("2023-07-21"))[0])
    parts, _, mask = view.batch(np.array([[0, d]]))
    part = score.target(view, d, 5)
    assert int(mask.sum()) == 130 and mask[0, :520].sum() == 0
    made = decode.rebuild(
        parts[:, 520:].numpy().astype(float), view.close[0, view.end[d] - 1], view.sigma[0, d],
        view.volume_base[0, d][view.slot[part]], view.cfg["model"]["wick_eps"],
    )[0]
    assert made == pytest.approx(view.raw["values"][0][:, part], rel=2e-5)


def test_future_prices_never_change_the_forecast(market):
    cutoff = "2023-06-16"
    network = net.CandleNet(data.settings()).eval()

    def run(view):
        d = int(np.flatnonzero(view.date == net.day_number(cutoff))[0])
        return net.rollout(network, view, 0, d, 4, 5, 1), view.sigma[0, d], view.range_base[0, d]

    a = run(view_of("2023-07-28"))  # 面板里含截止日之后的行情
    b = run(view_of(cutoff))  # 面板在截止日截断
    market["QQQ_5m"].loc["2023-06-17":] *= 3
    c = run(view_of("2023-07-28"))
    for other in (b, c):
        for x, y in zip(a, other, strict=True):
            np.testing.assert_array_equal(x, y)
    assert a[0].shape == (5, 104, 5)  # 六月节那周只有 4 个交易日


def test_cached_rollout_equals_full_pass(market):
    import torch

    view = view_of("2023-07-28")
    network = net.CandleNet(view.cfg).eval()
    parts, x, _ = view.batch(np.array([[0, 100]]))
    inputs = torch.cat([net.feed(parts), x], -1)
    size = (1, 2, inputs.shape[1], 8)
    cache = [(torch.zeros(size), torch.zeros(size))]
    with torch.no_grad():
        full = network.hidden(inputs)
        split = [network.hidden(inputs[:, :520], cache, 0)]
        split += [network.hidden(inputs[:, i : i + 1], cache, i) for i in range(520, 530)]
    torch.testing.assert_close(torch.cat(split, 1), full[:, :530], atol=1e-5, rtol=1e-4)


def test_training_windows_stop_at_cutoff(market):
    view = view_of("2023-07-28")
    end = net.day_number("2023-06-16")
    pairs = view.windows(end)
    assert len(pairs) and (view.date[pairs[:, 1] + 5] <= end).all()
    assert view.date[pairs[:, 1] + 5].max() == end


def test_decode_rule():
    assert decode.medoid(np.array([[0.0, 0], [1, 1], [10, 10]])) == 1
    rng = np.random.default_rng(0)
    parts = rng.normal(0, 1, (40, 30, 5))
    made = decode.rebuild(parts, 100, 0.001, np.full(30, 12.0), 0.02)
    out = decode.choose(made)
    o, h, lo, c = (np.array(out[k]) for k in ("Open", "High", "Low", "Close"))
    assert (h >= np.maximum(o, c) - 1e-9).all() and (lo <= np.minimum(o, c) + 1e-9).all()
    spread = np.median(np.log(made[:, 1] / made[:, 2]), axis=0)
    np.testing.assert_allclose(np.log(h / lo), np.maximum(spread, np.abs(np.log(c / o))))
    np.testing.assert_allclose(c, made[out["picked"], 3])
    made[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        decode.choose(made)


def test_score_perfect_and_flat(market):
    view = view_of("2023-07-28")
    d = int(np.flatnonzero(view.date == net.day_number("2023-07-21"))[0])
    ref = score.references(view, d, 5)
    truth = view.raw["values"][0][:, score.target(view, d, 5)]
    perfect = dict(zip(data.FIELDS, truth, strict=True))
    m = score.measure(perfect, truth, np.ones(130, bool), ref)
    assert m["color"] == 1 and m["close"] == m["range"] == m["volume"] == pytest.approx(0)
    flat = {k: np.full(130, ref["spot"]) for k in ("Open", "High", "Low", "Close")} | dict(Volume=truth[4])
    assert score.measure(flat, truth, np.ones(130, bool), ref)["close"] == pytest.approx(m["close_flat"])
    assert score.measure(flat, truth, np.zeros(130, bool), ref) is None
    # 复制上周：K 线形状与上一周逐根相同，只是起点不同
    before = view.raw["values"][0][:, score.target(view, d - 5, 5)]
    np.testing.assert_allclose(ref["copy"]["Close"] / ref["copy"]["Open"], before[3] / before[0])
    rows = [m | dict(color=m["color_up"]) for _ in range(12)]
    s = score.summarize(rows, 4)
    assert s["checks"]["振幅"]["passed"] and not s["checks"]["涨跌颜色"]["passed"]


def test_anchors_and_holdout():
    weeks = job.anchors("2023-06-01", "2023-07-10")
    assert dict(cutoff="2023-06-16", target_end="2023-06-23", days=4) in weeks
    jobs = job.tasks(data.settings())
    assert [t["name"] for t in jobs] == ["2019", "2020", "2021", "2022", "2023", "production"]
    assert max(a["target_end"] for t in jobs for a in t["anchors"]) < "2024-01-01"
    assert all(t["train_end"] <= a["cutoff"] for t in jobs for a in t["anchors"])
    cfg = data.settings()
    cfg["development"]["last_test_year"] = 2024
    with pytest.raises(PermissionError):
        job.tasks(cfg)


def test_archive_is_single_write_and_labels_late(market):
    w = service.week("2023-06-16")
    view = view_of("2023-06-16")
    copy = score.references(view, service.at(view, w["cutoff"]), w["days"])["copy"]
    record = service.base_record(view, w, "copy", {k: v.tolist() for k, v in copy.items()})
    assert record["times"][0] == "2023-06-20 09:30:00"
    path = service.archive(record, pd.Timestamp("2023-06-17"))
    assert path.parts[-3] == "live"
    with pytest.raises(FileExistsError):
        service.archive(record, pd.Timestamp("2023-06-17"))
    with pytest.raises(FileExistsError):  # 已有实盘存档时也不能再补算
        service.archive(record, pd.Timestamp("2023-06-21"))
    late = service.archive(record | dict(model="kronos"), pd.Timestamp("2023-06-20 09:30"))
    assert service.read(late)["kind"] == "backfill"
    broken = json.loads(json.dumps(record))
    broken["candles"]["High"][3] = 1.0
    with pytest.raises(ValueError):
        service.archive(broken | dict(model="candlenet"))
    partial = service.compare(service.read(path), pd.Timestamp("2023-06-20 10:07"))
    assert partial["metrics"]["bars"] == 2 and not partial["done"]
    assert service.review() == ["2023-06-16 copy"]  # 只复盘实盘
    assert service.review() == []


def test_kaggle_round_trip(market, monkeypatch, tmp_path):
    cfg = data.settings()
    weeks = job.anchors("2023-07-17", "2023-07-28")
    todo = [
        dict(name="2023", train_end=weeks[0]["cutoff"], anchors=weeks),
        dict(name="production", train_end="2023-07-28", anchors=[]),
    ]
    monkeypatch.setattr(job, "tasks", lambda cfg: todo)
    root = job.prepare("2023-08-04")
    assert root == job.prepare("2023-08-04")
    book = service.read(root / "candlenet.ipynb")
    sources = ["".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"]
    assert sources[0] == "APPROVE_TRAINING = False"
    detail = service.read(root / "job.json")
    assert detail["data_sha256"] == hashlib.sha256((root / "qqq-candles.npz").read_bytes()).hexdigest()

    # 在本机按 Notebook 的步骤走一遍，代替 Kaggle。
    raw = dict(np.load(root / "qqq-candles.npz", allow_pickle=False))
    view = net.Panel(raw, cfg)
    output = tmp_path / "out.zip"
    with zipfile.ZipFile(output, "w") as z:
        for task in todo:
            pairs = view.windows(net.day_number(task["train_end"]))
            fitted, _ = net.train(view, pairs[:8], cfg, 1, pairs[-4:], lambda row: None)
            buffer = io.BytesIO()
            np.savez(buffer, **net.weights(fitted))
            made = []
            for a in task["anchors"]:
                d = service.at(view, a["cutoff"])
                parts = net.rollout(fitted, view, 0, d, a["days"], 6, 1)
                part = score.target(view, d, a["days"])
                candles = decode.rebuild(parts, view.close[0, view.end[d] - 1], view.sigma[0, d], view.volume_base[0, d][view.slot[part]], 0.02)
                made.append(a | dict(candles=decode.choose(candles)))
            result = dict(
                task=task["name"], train_end=task["train_end"], job_sha256=detail["job_sha256"], weeks=made,
                info=dict(epochs=1, windows=8), seconds=1.0, weights_sha256=hashlib.sha256(buffer.getvalue()).hexdigest(),
            )
            z.writestr(f"candlenet-{task['name']}.json", json.dumps(result))
            z.writestr(f"candlenet-{task['name']}.npz", buffer.getvalue())
    assert job.restore(output) == ["2023", "production"]
    with pytest.raises(FileExistsError):
        job.restore(output)
    report = service.development(detail["job_sha256"])
    assert report["candlenet"]["weeks"] == 2 and report["candlenet"]["bars"] == 260
    path = service.predict("2023-07-28")
    record = service.read(path)
    assert record["kind"] == "backfill" and len(record["times"]) == 130
    with pytest.raises(ValueError, match="没有训练截止日"):
        service.predict("2023-07-21")

    with pytest.raises(ValueError, match="任务清单"):
        job.find_job("0" * 64)
    tampered = tmp_path / "bad.zip"
    with zipfile.ZipFile(output) as a, zipfile.ZipFile(tampered, "w") as b:
        for n in a.namelist():
            b.writestr(n, a.read(n)[:-1] + b"x" if n.endswith(".npz") else a.read(n))
    with pytest.raises(ValueError, match="权重校验码"):
        job.restore(tampered)


def test_chart_aligns_every_bar_and_keeps_gaps():
    from qqqnn.viz import candles as viz

    times = [str(t) for d in calendar.rule_trading_days("2023-07-03", "2023-07-05") for t in calendar.session_slots(d)[::3]]
    n = len(times)
    candles = dict(Open=[100.0] * n, High=[102.0] * n, Low=[99.0] * n, Close=[101.0] * n, Volume=[1e6] * n)
    actual = pd.DataFrame(np.nan, index=pd.DatetimeIndex(times), columns=list(data.FIELDS))
    actual.iloc[0] = [100, 101, 98, 99, 2e6]
    frame = viz.table(dict(candles=candles, times=times), actual, 15)
    assert len(frame) == 40 and frame["实际收"].notna().sum() == 1
    for split in (False, True):
        fig = viz.chart(frame, dict(candles=candles, times=times, spot=100.0), split=split)
        drawn = {t.name: len(t.x) for t in fig.data if t.type == "bar" and t.name}
        assert drawn == {"预测 · 涨": 40, "预测 · 跌": 0, "实际 · 涨": 0, "实际 · 跌": 1}
    one = viz.chart(frame, dict(candles=candles, times=times, spot=100.0), day="2023-07-05")
    assert max(len(t.x) for t in one.data if t.type == "bar") == 26


def test_neutral_gap_removes_only_the_artificial_jump(market):
    cfg = data.settings()
    plain = data.panel("2023-07-28", cfg)["values"]
    cfg["neutral_gaps"] = dict(XLF=["2023-05-01"])
    raw = data.panel("2023-07-28", cfg)
    a = list(raw["symbols"]).index("XLF")
    at = int(np.searchsorted(raw["date"][raw["day"]], net.day_number("2023-05-01")))
    assert raw["values"][a, 0, at] == pytest.approx(raw["values"][a, 3, at - 1])
    np.testing.assert_array_equal(raw["values"][a, :, at:], plain[a, :, at:])
    np.testing.assert_array_equal(np.delete(raw["values"], a, 0), np.delete(plain, a, 0))
    np.testing.assert_allclose(np.diff(np.log(raw["values"][a, 3, :at])), np.diff(np.log(plain[a, 3, :at])), atol=1e-12)


def test_pack_is_lossless_and_repeatable():
    raw = dict(values=np.array([[1.5, np.nan], [2.25, -3.0]]), symbols=np.array(["A", "BC"]))
    data = job.pack(raw)
    assert data == job.pack(raw)
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        np.testing.assert_array_equal(z["values"], raw["values"])
        assert list(z["symbols"]) == ["A", "BC"]
