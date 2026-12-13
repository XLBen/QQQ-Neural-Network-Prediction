"""模型成绩：在用模型与最简单方法的长期比较，以及实盘累计。"""

import numpy as np
import pandas as pd
import streamlit as st

from qqqnn import catalog
from qqqnn.candles import service

from . import common

MARK = {"更准": "✓ 更准", "更差": "✗ 更差", "分不出": "— 分不出"}


def number(name: str, value: float) -> str:
    if catalog.MEASURES[name][1]:
        return f"{np.expm1(value):.0%}"
    return f"{value:.2%}" if name == "收盘路径" else f"{value:.1%}"


def table(models: dict[str, dict], label: dict[str, str]) -> pd.DataFrame:
    rows = []
    for name, (base, _) in catalog.MEASURES.items():
        one = next(iter(models.values()))["checks"][name]
        row = {"看什么": name, "最简单的方法": f"{base}　{number(name, one['base'])}"}
        for k, m in models.items():
            check = m["checks"][name]
            row[label[k]] = f"{number(name, check['model'])}　{MARK[catalog.verdict(check)]}"
        rows.append(row)
    return pd.DataFrame(rows)


def page() -> None:
    common.heading("模型成绩", "和最简单的方法比，模型到底有没有用。2024 年以后的数据封存，没有拿来打分。")
    active = catalog.load()["active"]
    label = {k: v["name"] for k, v in active.items()}
    tests = common.test_results()
    shown = {k: tests[k] for k in active if k in tests}
    if not shown:
        st.info("还没有检验成绩。")
        return
    weeks = next(iter(shown.values()))["weeks"]
    st.info("**每根 K 线的波动大小比简单方法准一点，涨跌方向预测不了。**　成交量只有 CandleNet 更准。" if good_story(shown) else "结论见下表。")
    st.subheader(f"历史检验 · 2019–2023，共 {weeks} 周")
    st.dataframe(table(shown, label), hide_index=True, width="stretch")
    st.caption(
        "振幅、成交量、收盘路径是误差，越小越好；涨跌颜色是命中率，越大越好。"
        "只有把握足够（95% 区间整段偏向一边）才标更准或更差。"
    )
    if "kronos_tuned" in shown:
        st.caption("Kronos 的公开权重训练时见过 2024 年 6 月以前的行情，所以它这段成绩可能偏高，真正的检验是下面的实盘。")
    years = shown.get("candlenet", {}).get("years")
    if years:
        with st.expander("CandleNet 逐年成绩"):
            year = st.selectbox("哪一年", sorted(years, reverse=True))
            st.dataframe(table({"candlenet": years[year]}, label), hide_index=True, width="stretch")
            st.caption("单看一年只有约 52 周，结果波动大，多数年份分不出好坏。")

    st.subheader("实盘累计")
    live = catalog.live_scores({k: v["name"] for group in catalog.load().values() for k, v in group.items()})
    if live.empty:
        waiting = [r for c in service.weeks() for r in list(service.forecasts(c).values())[:1] if r["kind"] == "live"]
        first = f"第一份实盘是 {common.span(waiting[-1])}，走完后" if waiting else "有实盘周走完后，"
        st.info(f"还没有走完的实盘周。{first}运行 `uv run qqq candle-week` 就会出现在这里。")
        return
    view = pd.DataFrame({
        "截止日": live["截止日"], "模型": live["模型"],
        "振幅偏差 / 均值": [f"{np.expm1(a):.0%} / {np.expm1(b):.0%}" for a, b in zip(live["range"], live["range_base"], strict=True)],
        "成交量偏差 / 均值": [f"{np.expm1(a):.0%} / {np.expm1(b):.0%}" for a, b in zip(live["volume"], live["volume_base"], strict=True)],
        "收盘误差 / 平线": [f"{a:.2%} / {b:.2%}" for a, b in zip(live["close"], live["close_flat"], strict=True)],
        "颜色命中 / 猜涨": [f"{common.percent(a)} / {common.percent(b)}" for a, b in zip(live["color"], live["color_up"], strict=True)],
    })
    st.dataframe(view, hide_index=True, width="stretch")


def good_story(shown: dict[str, dict]) -> bool:
    """上面那句结论只在成绩确实如此时显示，成绩变了就不再写死。"""
    v = {k: {n: catalog.verdict(c) for n, c in m["checks"].items()} for k, m in shown.items()}
    return (
        all(m["振幅"] == "更准" and m["涨跌颜色"] != "更准" and m["收盘路径"] != "更准" for m in v.values())
        and [k for k, m in v.items() if m["成交量"] == "更准"] == ["candlenet"]
    )
