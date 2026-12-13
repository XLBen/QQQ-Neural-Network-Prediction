"""每周更新：选对周、不重复、缺行情不动手、一步失败不拖累其他步骤。只用临时目录，不联网。"""

import pandas as pd
import pytest
from test_candles import market  # noqa: F401

from qqqnn.candles import service, upload, weekly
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


def sh(root, *args):
    return upload.git(root, *args).strip()


@pytest.fixture
def repo(tmp_path):
    """本机仓库加一个假的 GitHub（本地裸仓库）。"""
    far, here = tmp_path / "far.git", tmp_path / "here"
    sh(tmp_path, "init", "--quiet", "--bare", "-b", "main", str(far))
    sh(tmp_path, "clone", "--quiet", str(far), str(here))
    for k, v in (("user.name", "t"), ("user.email", "t@example.com"), ("commit.gpgsign", "false"), ("core.hooksPath", str(tmp_path / "none"))):
        sh(here, "config", k, v)
    (here / "code.py").write_text("1")
    sh(here, "add", "code.py")
    sh(here, "commit", "-m", "起点")
    sh(here, "push", "--quiet", "-u", "origin", "HEAD:main")
    return far, here


def add(here, name, text="{}"):
    p = here / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def test_upload_takes_only_new_archives(repo):
    far, here = repo
    made = "results/candles/live/2026-12-18/candlenet.json"
    add(here, made)
    add(here, "reports/私人调研.md")
    add(here, "results/candles/live/2026-12-18/note.txt")
    add(here, "staged.py")
    sh(here, "add", "staged.py")  # 用户自己暂存的内容不能被带走
    (here / "code.py").write_text("2")
    upload.upload(lambda _: None, here)
    assert sh(far, "show", "--format=", "--name-only", "main") == made
    assert sh(here, "diff", "--cached", "--name-only") == "staged.py" and sh(here, "diff", "--name-only") == "code.py"
    lines = []
    upload.upload(lines.append, here)
    assert "没有新存档" in lines[0] and sh(far, "rev-list", "--count", "main") == "2"


def test_upload_ignores_edited_archives(repo):
    far, here = repo
    made = "results/candles/live/2026-12-18/candlenet.json"
    add(here, made)
    upload.upload(lambda _: None, here)
    add(here, made, "{1}")
    upload.upload(lambda _: None, here)
    assert sh(far, "show", f"main:{made}") == "{}"


def test_upload_refuses_other_commits(repo):
    far, here = repo
    (here / "code.py").write_text("2")
    sh(here, "commit", "-am", "没推送的代码")
    add(here, "results/candles/live/2026-12-18/candlenet.json")
    with pytest.raises(RuntimeError, match="未推送的其他提交"):
        upload.upload(lambda _: None, here)
    assert sh(far, "rev-list", "--count", "main") == "1" and sh(here, "rev-list", "--count", "HEAD") == "2"


def test_upload_refuses_when_behind_and_retries_later(repo, tmp_path):
    far, here = repo
    add(here, "results/candles/reviews/2026-12-11/candlenet.json")
    sh(here, "add", "results")
    sh(here, "commit", "-m", "上次提交了但没传成")
    lines = []
    upload.upload(lines.append, here)
    assert "补传" in lines[0] and sh(far, "rev-list", "--count", "main") == "2"
    sh(here, "reset", "--quiet", "--hard", "HEAD~1")
    with pytest.raises(RuntimeError, match="先合并"):
        upload.upload(lambda _: None, here)


def test_failed_upload_is_reported(week, monkeypatch):
    def offline(log):
        raise RuntimeError("连不上")

    monkeypatch.setattr(upload, "upload", offline)
    assert weekly.run(lambda _: None, SATURDAY, publish=True) == ["上传到 GitHub"]
    assert set(service.forecasts("2023-06-16")) == {"candlenet", "kronos_tuned"}
    assert weekly.run(lambda _: None, SATURDAY) == []  # 命令行默认不上传


def test_button_never_starts_twice(monkeypatch, tmp_path):
    class Child:
        code = None

        def poll(self):
            return self.code

    made = []
    monkeypatch.setattr(weekly, "_child", None)
    monkeypatch.setattr(weekly, "path", lambda cfg, key: tmp_path)
    monkeypatch.setattr(weekly.subprocess, "Popen", lambda cmd, **k: made.append(cmd) or Child())
    assert weekly.last() is None
    assert weekly.start() and not weekly.start() and len(made) == 1
    assert made[0][-2:] == ["candle-week", "--publish"]
    weekly._child.code = 2
    assert weekly.last() == dict(running=False, ok=False, text="")
    assert weekly.start()
