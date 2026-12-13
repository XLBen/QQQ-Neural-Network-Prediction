"""页面能打开、归档目录完整、读页面不写任何文件。"""

import pytest
from streamlit.testing.v1 import AppTest

from qqqnn import catalog
from qqqnn.candles import service as candles
from qqqnn.config import ROOT
from qqqnn.v2 import service
from qqqnn.viz import weekly


def view(name: str, monkeypatch) -> AppTest:
    """AppTest 不支持 st.navigation 切页，所以逐页直接打开。"""
    monkeypatch.syspath_prepend(str(ROOT / "app"))
    return AppTest.from_string(f"from views import {name}\n{name}.page()", default_timeout=60).run()


def files() -> set:
    root = ROOT / "results"
    return {(p, p.stat().st_mtime_ns) for k in ("live", "backfill", "candles/live", "candles/backfill") for p in (root / k).rglob("*") if p.is_file()}


def test_catalog_covers_every_model():
    groups = catalog.load()
    assert not set(groups["active"]) & set(groups["archived"])
    shown = {k: v["name"] for g in groups.values() for k, v in g.items() if v["view"] == "candles"}
    assert shown == candles.NAMES
    for item in groups["archived"].values():
        assert item["why"] and item["what"] and item["archived"] >= item["since"]


def test_verdict_needs_the_whole_interval():
    assert [catalog.verdict(dict(ci95=c)) for c in ([0.1, 0.2], [-0.2, -0.1], [-0.1, 0.1], [0.0, 0.1])] == ["更准", "更差", "分不出", "分不出"]


def test_home_opens():
    page = AppTest.from_file(str(ROOT / "app" / "Home.py"), default_timeout=60).run()
    assert not page.exception and page.title[0].value == "本周走势"


@pytest.mark.parametrize("name", ["week", "scores", "guide"])
def test_active_pages(name, monkeypatch):
    before = files()
    assert not view(name, monkeypatch).exception
    assert files() == before


def test_every_archived_model_opens(monkeypatch):
    before = files()
    page = view("archive", monkeypatch)
    picker = next(s for s in page.selectbox if s.key == "archive_model")
    for name in catalog.load()["archived"]:
        picker.set_value(name)
        page.run()
        assert not page.exception, name
        picker = next(s for s in page.selectbox if s.key == "archive_model")
    assert files() == before


def test_archive_sections(monkeypatch):
    """归档页里每个分页都要能打开，包括以前会报错的训练任务。"""
    page = view("archive", monkeypatch)
    for name, parts in dict(v1=["历次回测"], v2=["验证成绩", "训练任务", "方法论文"]).items():
        next(s for s in page.selectbox if s.key == "archive_model").set_value(name)
        page.run()
        for part in parts:
            next(b for b in page.get("button_group") if b.key == f"archive_{name}").set_value(part)
            page.run()
            assert not page.exception, part


def test_archive_without_old_results(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "results", lambda: tmp_path)
    page = view("archive", monkeypatch)
    for name in ("v1", "v2"):
        next(s for s in page.selectbox if s.key == "archive_model").set_value(name)
        page.run()
        assert not page.exception
    assert not list(tmp_path.iterdir())


def test_every_v1_record_still_loads():
    for item in weekly.archives(ROOT / "results"):
        p, q, source = weekly.load(item["folder"])
        assert len(q) and source == ("盘前存档" if item["kind"] == "live" else "事后补算") and p["cutoff"] == item["cutoff"]


@pytest.mark.parametrize(
    ("change", "words"),
    [
        ({}, None),
        (dict(stale=True), "行情还没更新到 12/11 周五 收盘"),
        (dict(forecasts=dict(candlenet="live", kronos_tuned=None)), "缺 Kronos 微调 的预测（要在 12/14 周一 美东 09:30 前做）"),
        (dict(forecasts=dict(candlenet=None, kronos_tuned=None), opened=True), "只能算补算"),
        (dict(waiting=["2026-12-11"]), "1 个走完的实盘周还没复盘"),
    ],
)
def test_status_line(change, words, monkeypatch):
    """该动手时给出醒目提示和命令，不需要时只留一行小字。"""
    import pandas as pd

    from qqqnn.candles import weekly as update

    good = dict(
        first=pd.Timestamp("2026-12-14 09:30"), target_end="2026-12-18", data_to=pd.Timestamp("2026-12-11 16:00"), closed=pd.Timestamp("2026-12-11"),
        stale=False, opened=False, forecasts=dict(candlenet="live", kronos_tuned="live"), waiting=[],
        trained=dict(candlenet="2026-12-04", kronos_tuned="2026-12-04"), age=1, retrain=False,
    )
    monkeypatch.setattr(update, "state", lambda: good | change)
    monkeypatch.syspath_prepend(str(ROOT / "app"))
    page = AppTest.from_string("from views import common\ncommon.progress.clear()\ncommon.status_line()").run()
    assert not page.exception
    if words is None:
        assert not page.warning and "预测已做好，盘前存档" in page.caption[0].value
    else:
        assert words in page.warning[0].value and "点「更新」" in page.warning[0].value


def test_update_button(monkeypatch):
    """点一下只启动一次后台更新；运行中按钮不可点，结束后显示结果。"""
    from qqqnn.candles import weekly as update

    seen = dict(started=0, job=None)

    def start():
        seen.update(started=seen["started"] + 1, job=dict(running=True, ok=False, text="1/3 更新行情"))

    monkeypatch.setattr(update, "start", start)
    monkeypatch.setattr(update, "running", lambda: bool(seen["job"] and seen["job"]["running"]))
    monkeypatch.setattr(update, "last", lambda: seen["job"])
    monkeypatch.syspath_prepend(str(ROOT / "app"))
    page = AppTest.from_string("from views import common\ncommon.update_bar()").run()
    assert page.button(key="update").disabled  # 测试环境不是本机浏览器，等同于局域网里的其他设备
    import views.common

    monkeypatch.setattr(views.common, "same_computer", lambda: True)
    page.run()
    assert not page.exception and seen["started"] == 0
    page.button(key="update").click().run()
    assert not page.exception and seen["started"] == 1
    assert page.button(key="update").disabled and "1/3" in page.code[0].value
    seen["job"] = dict(running=False, ok=False, text="没做成：上传到 GitHub")
    page.run()
    assert not page.button(key="update").disabled and seen["started"] == 1
    assert "没做成" in page.code[0].value
