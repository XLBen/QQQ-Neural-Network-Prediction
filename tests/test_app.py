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
