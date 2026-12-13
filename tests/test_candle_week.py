"""每周更新：选对周、不重复、缺行情不动手、一步失败不拖累其他步骤。只用临时目录，不联网。"""

import pandas as pd
import pytest
from test_candles import market  # noqa: F401

from qqqnn.candles import service, weekly
from qqqnn.data import calendar, sources

SATURDAY = pd.Timestamp("2023-06-17 10:00")  # 下周一 6/19 休市，首根在周二


def copier(name):
    def predict(cutoff):
        w = service.week(cutoff)
        view = service.net.Panel(service.panel(cutoff, service.settings(), assets=False), service.settings())
        copy = service.references(view, service.at(view, cutoff), w["days"])["copy"]
        record = service.base_record(view, w, name, {k: v.tolist() for k, v in copy.items()})
        return service.archive(record, SATURDAY)

    return predict


@pytest.fixture
def week(market, monkeypatch):  # noqa: F811
    bars = service.panel  # 触发合成行情
    bars("2023-06-16", service.settings(), assets=False)
    full = next(iter(market.values()))
    seen = dict(bars=full[full.index < "2023-06-17"], fetched=0)
    monkeypatch.setattr(sources, "load_intraday", lambda cfg: seen["bars"])
    monkeypatch.setattr(weekly, "RUN", {k: copier(k) for k in ("candlenet", "kronos_tuned")})

    def fetch(cfg, log):
        seen["fetched"] += 1

    monkeypatch.setattr(weekly, "fetch", fetch)
    return seen


def test_picks_the_week_after_the_last_finished_one():
    for now, cutoff, first in (
        ("2023-06-16 16:00", "2023-06-09", "2023-06-12 09:30"),  # 刚收盘，数据还没落地
        ("2023-06-16 16:20", "2023-06-16", "2023-06-20 09:30"),  # 周一休市
        ("2023-06-21 12:00", "2023-06-16", "2023-06-20 09:30"),
        ("2023-04-08 12:00", "2023-04-06", "2023-04-10 09:30"),  # 耶稣受难日，周四是最后一天
    ):
        w = weekly.due(pd.Timestamp(now))
        assert (w["cutoff"], w["first"]) == (cutoff, pd.Timestamp(first)), now


def test_runs_once_then_skips(week):
    lines = []
    assert weekly.run(lines.append, SATURDAY) == []
    assert sum("盘前存档" in x for x in lines) == 2
    before = {p: p.read_bytes() for p in service.job.folder().rglob("*.json")}
    assert len(before) == 2
    lines.clear()
    assert weekly.run(lines.append, SATURDAY) == []
    assert sum("跳过" in x for x in lines) == 2 and week["fetched"] == 2
    assert {p: p.read_bytes() for p in service.job.folder().rglob("*.json")} == before


def test_reviews_a_finished_week(week, market):  # noqa: F811
    weekly.run(lambda _: None, SATURDAY)
    full = next(iter(market.values()))
    week["bars"] = full[full.index < "2023-06-24"]
    lines = []
    assert weekly.run(lines.append, pd.Timestamp("2023-06-23 16:20")) == []
    assert any("2023-06-16 candlenet" in x for x in lines)
    assert weekly.state(pd.Timestamp("2023-06-23 16:20"))["waiting"] == []


def test_state_before_and_after(week):
    s = weekly.state(SATURDAY)
    assert not s["stale"] and not s["opened"] and set(s["forecasts"].values()) == {None}
    assert s["data_to"] == pd.Timestamp("2023-06-16 16:00")
    weekly.run(lambda _: None, SATURDAY)
    assert set(weekly.state(SATURDAY)["forecasts"].values()) == {"live"}
    later = weekly.state(pd.Timestamp("2023-06-24 10:00"))
    assert later["stale"] and later["waiting"] == ["2023-06-16"] and later["cutoff"] == "2023-06-23"


def test_waits_for_the_last_bar(week):
    """缺周五最后一根时，不复盘也不预测，什么都不写。"""
    week["bars"] = week["bars"].iloc[:-1]
    lines = []
    assert len(weekly.run(lines.append, SATURDAY)) == 3
    assert not list(service.job.folder().rglob("*.json"))
    assert weekly.state(SATURDAY)["stale"]


def test_one_failure_does_not_stop_the_rest(week, monkeypatch):
    def broken(*_):
        raise ValueError("断网")

    monkeypatch.setattr(weekly, "fetch", broken)
    monkeypatch.setitem(weekly.RUN, "candlenet", broken)
    assert weekly.run(lambda _: None, SATURDAY) == ["更新行情", "CandleNet 预测"]
    assert list(service.forecasts("2023-06-16")) == ["kronos_tuned"]


def test_every_active_model_can_be_updated():
    from qqqnn import catalog

    assert set(catalog.load()["active"]) == set(weekly.RUN) == set(weekly.WEIGHTS)


def test_unfinished_bar_is_not_stored(monkeypatch):
    """盘中下载时，正在形成的最后一根不能存，否则以后不会再被更正。"""
    times = pd.DatetimeIndex(["2023-06-20 10:00", "2023-06-20 10:05", "2023-06-20 10:10"])
    frame = pd.DataFrame({k: [1.0, 2, 3] for k in ("Open", "High", "Low", "Close", "Volume")}, index=times.tz_localize("America/New_York"))
    kept = {}

    def keep(cfg, source, name, df):
        kept["times"] = list(df.index)
        return df

    monkeypatch.setattr(sources.yf, "download", lambda *a, **k: frame)
    monkeypatch.setattr(sources.store, "load", lambda *a: None)
    monkeypatch.setattr(sources.store, "merge_save", keep)
    monkeypatch.setattr(calendar, "now_ny", lambda: pd.Timestamp("2023-06-20 10:12").to_pydatetime())
    sources.fetch_intraday(dict(target=dict(symbol="X"), data=dict(intraday=dict(period="1d", interval="5m"))), lambda _: None)
    assert kept["times"] == list(times[:2])
