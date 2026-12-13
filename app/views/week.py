"""本周走势：在用模型的逐根 K 线与实际叠加。"""

import numpy as np
import pandas as pd
import streamlit as st

from qqqnn import catalog
from qqqnn.candles import service

from . import common


def short_note(name: str) -> None:
    """一句话说清能看什么、不能看什么，依据是 2019–2023 的检验。"""
    checks = common.test_results().get(name, {}).get("checks")
    if not checks:
        st.warning("这个模型还没有检验成绩，图中的 K 线只供研究，不是交易建议。")
        return
    good = [k for k, v in checks.items() if catalog.verdict(v) == "更准"]
    rest = [k for k in checks if k not in good]
    st.info(
        f"**可以参考：{'、'.join(good) or '无'}。不要当信号：{'、'.join(rest)}。**　"
        "依据是 2019–2023 年的检验，详见左侧「模型成绩」。研究用途，不是交易建议。"
    )


def versus(cutoff: str) -> None:
    """同一周所有模型与最简单的对照并排。"""
    try:
        metrics = {k: m for k, m in common.outcome(cutoff)["metrics"].items() if m}
    except (ValueError, OSError, KeyError):
        return
    if not metrics:
        return
    st.subheader("这一周谁画得更准")
    first = next(iter(metrics.values()))
    groups = catalog.load()
    label = {k: v["name"] for group in groups.values() for k, v in group.items()}
    rows = [
        {
            "模型": label[k] + ("" if k in groups["active"] else "　已归档"),
            "振幅偏差": np.expm1(m["range"]), "成交量偏差": np.expm1(m["volume"]), "收盘误差": m["close"], "颜色命中": m["color"],
        }
        for k, m in metrics.items()
    ]
    rows.append({
        "模型": "最简单的对照", "振幅偏差": np.expm1(first["range_base"]), "成交量偏差": np.expm1(first["volume_base"]),
        "收盘误差": first["close_flat"], "颜色命中": first["color_up"],
    })
    frame = pd.DataFrame(rows).set_index("模型")
    styled = (
        frame.style.format({"振幅偏差": "{:.0%}", "成交量偏差": "{:.0%}", "收盘误差": "{:.2%}", "颜色命中": "{:.1%}"})
        .highlight_min(subset=["振幅偏差", "成交量偏差", "收盘误差"], props="font-weight:700;background-color:rgba(37,125,224,.28)")
        .highlight_max(subset=["颜色命中"], props="font-weight:700;background-color:rgba(37,125,224,.28)")
    )
    st.dataframe(styled, width="stretch")
    st.caption("每列最好的一格标蓝。前三列越小越好，颜色命中越大越好。对照分别是：近 20 日均值、近 20 日均值、画平线、永远猜涨。一周的输赢偶然性很大。")


def page() -> None:
    common.heading("本周走势", "每周五收盘后，一次画出下周每一根 15 分钟 K 线，再与实际走势逐根叠加。")
    weeks = service.weeks()
    if not weeks:
        st.info("还没有逐根 K 线预测。先运行 qqq candle-predict，再回到此页。")
        return
    active = catalog.load()["active"]
    cutoff, day, rest = common.date_picker(weeks, "now")
    records = service.forecasts(cutoff)
    names = [k for k in active if k in records]
    if not names:
        rest.empty()
        st.info("这一周只有已归档模型的预测，请到左侧「模型归档」查看。")
        return
    a, b = rest.columns([2.1, 1.3], vertical_alignment="bottom")
    name = a.segmented_control("模型", names, default=names[0], format_func=lambda k: active[k]["name"], key="now_model") or names[0]
    with b.popover("显示设置", width="stretch"):
        split = st.radio("排列", ["叠加", "上下对照"], key="now_layout") == "上下对照"
        band = st.checkbox("显示 80% 走势范围", key="now_band")
    short_note(name)
    common.candles(cutoff, name, day, split=split, band=band)
    versus(cutoff)
