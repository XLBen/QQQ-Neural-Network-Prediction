"""模型归档：停用的模型集中放这里，只读。先看总表，再选一个看细节。"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from qqqnn import catalog
from qqqnn.candles import service as candles
from qqqnn.config import ROOT, load_config
from qqqnn.data import calendar
from qqqnn.data.sources import load_intraday
from qqqnn.v2 import service
from qqqnn.viz import weekly
from qqqnn.viz.candles import DARK, LIGHT

from . import common


def page() -> None:
    common.heading("模型归档", "停用的模型都在这里，只供回看。预测存档和成绩原样保留，没有改动。")
    models = catalog.load()["archived"]
    table = pd.DataFrame([{"模型": m["name"], "归档": f"{pd.Timestamp(m['archived']):%m/%d}", "做什么": m["what"], "为什么停用": m["why"]} for m in models.values()])
    st.table(table.set_index("模型"))
    name = st.selectbox("打开哪个模型", list(models), format_func=lambda k: models[k]["name"], key="archive_model")
    item = models[name]
    st.subheader(item["name"])
    st.warning(f"已于 {item['archived']} 归档。{item['why']}")
    dict(candles=old_candles, audit23=audit23, v2=v2, v1=v1)[item["view"]](name)


def section(key: str, names: list[str]) -> str:
    """分页：只运行选中的那一页，避免后台白算。"""
    return st.segmented_control("看什么", names, default=names[0], key=f"archive_{key}", label_visibility="collapsed") or names[0]


def old_candles(name: str) -> None:
    weeks = [c for c in candles.weeks() if name in candles.forecasts(c)]
    if not weeks:
        st.info("没有存档。")
        return
    cutoff, day, rest = common.date_picker(weeks, "old")
    split = rest.segmented_control("排列", ["叠加", "上下对照"], default="叠加", key="old_layout") == "上下对照"
    common.candles(cutoff, name, day, split=split, band=False)


# ---------- v1 ----------

def v1(_: str) -> None:
    if section("v1", ["预测与实际", "历次回测"]) == "预测与实际":
        v1_ranges()
    else:
        rows = catalog.backtests()
        st.caption(f"共 {len(rows)} 条，最新在前。方向命中要高于「永远猜涨」才算有用；波动率误差越小越好。")
        st.dataframe(
            rows, hide_index=True, width="stretch",
            column_config={k: st.column_config.NumberColumn(format="percent") for k in ("方向命中", "永远猜涨")}
            | {k: st.column_config.NumberColumn(format="%.3f") for k in ("波动率误差", "大跌 AUC")},
        )


def v1_ranges() -> None:
    found = weekly.archives(service.results())
    if not found:
        st.info("没有 v1 预测存档。")
        return
    a, b, _ = st.columns([2.6, 2, 2], vertical_alignment="bottom")
    pick = a.selectbox(
        "哪一天的预测", found,
        format_func=lambda r: f"{r['cutoff'].replace('-', '/')} 收盘后　{'盘前存档' if r['kind'] == 'live' else '事后补算'}",
    )
    percent = b.segmented_control("纵轴", ["价格", "涨跌幅"], default="价格") == "涨跌幅"
    try:
        p, q, source = weekly.load(pick["folder"])
    except (ValueError, KeyError, IndexError, TypeError, OSError):
        st.warning("这份存档与交易时段或价格对不上，已停止显示。")
        return
    now = pd.Timestamp(calendar.now_ny())
    try:
        bars = load_intraday(load_config())
        closes = pd.Series(dtype=float) if bars is None else bars["Close"]
    except (OSError, ValueError, KeyError, TypeError):
        closes = pd.Series(dtype=float)
    frame = weekly.align(q, closes, now)
    boxes = st.columns(4)
    boxes[0].metric("上涨概率", f"{p['p_up']:.0%}", "未证明有用", delta_color="off", delta_arrow="off", border=True)
    boxes[1].metric("大跌（超 3%）概率", f"{p['p_crash']:.0%}", f"到 {common.day_text(p['target'])}", delta_color="off", delta_arrow="off", border=True)
    boxes[2].metric("预测时收盘价", f"${p['S0']:.2f}", common.day_text(p["cutoff"]), delta_color="off", delta_arrow="off", border=True)
    seen = frame["actual"].dropna()
    boxes[3].metric("实际最后价格", f"${seen.iloc[-1]:.2f}" if len(seen) else "—", common.percent(seen.iloc[-1] / p["S0"] - 1, True) if len(seen) else None,
                    delta_color="off", delta_arrow="off", border=True)
    st.plotly_chart(weekly.chart(frame, p["S0"], percent, common.dark()), width="stretch", theme=None, config=dict(displaylogo=False))
    st.caption(f"预测到 {p['target']} 收盘。橙线是实际走势，蓝色虚线是预测中位数，阴影是 80% 与 50% 区间。{source}，生成于 {p['created_at'].replace('T', ' ')[:16]}。")


# ---------- v2 ----------

def v2(_: str) -> None:
    parts = {"预测回放": v2_replay, "验证成绩": v2_report, "训练任务": v2_jobs, "方法论文": v2_paper}
    parts[section("v2", list(parts))]()


def v2_replay() -> None:
    lock = service.config()["holdout"]
    root = service.results() / "v2" / "shadow"
    dates = sorted({p.parent.name for p in root.glob("*/*.json") if p.parent.name < lock}, reverse=True)
    if not dates:
        st.info("没有 v2 预测存档。")
        return
    a, b, _ = st.columns([2.6, 2, 2], vertical_alignment="bottom")
    cutoff = a.selectbox("哪一天的预测", dates, format_func=lambda d: d.replace("-", "/") + " 收盘后", help="可以直接输入日期搜索")
    names = sorted(p.stem for p in (root / cutoff).glob("*.json"))
    model = b.segmented_control("模型", names, default=names[-1], key="v2_model") or names[-1]
    try:
        record = service.read(root / cutoff / f"{model}.json")
        service.guard(record["target_end"], service.config())
        times, prices = record["times"], record["spot"] * np.exp(np.array(record["log_quantiles"]))
        actual = v2_actual(record)
    except (ValueError, TypeError, OSError, KeyError, PermissionError):
        st.warning("这份预测不可读或已锁定。")
        return
    boxes = st.columns(4)
    quiet = dict(delta_color="off", delta_arrow="off", border=True)
    boxes[0].metric("预测时收盘价", f"${record['spot']:.2f}", common.day_text(cutoff), **quiet)
    boxes[1].metric("期末上涨占比", f"{record['p_up']:.1%}", "不能当作涨跌判断", **quiet)
    boxes[2].metric("期末跌超 3%", f"{record['p_crash']:.1%}", f"到 {common.day_text(record['target_end'])}", **quiet)
    last = next((x for x in reversed(actual or []) if x is not None), None)
    boxes[3].metric("实际期末价格", f"${last:.2f}" if last else "—", common.percent(last / record["spot"] - 1, True) if last else None,
                    delta_color="off", delta_arrow="off", border=True)
    tone = DARK if common.dark() else LIGHT
    fig = go.Figure()
    for label, low, high, alpha in (("80% 区间", 2, -3, 0.16), ("50% 区间", 5, -6, 0.30)):
        for j in (low, high):
            fig.add_scatter(x=times, y=prices[j], mode="lines", line_width=0, fill="tonexty" if j == high else None,
                            fillcolor=f"rgba({tone['tint']},{alpha})", name=label, showlegend=j == high)
    fig.add_scatter(x=times, y=prices[10], mode="lines", name="预测中位数", line=dict(color=tone["blue"], width=2, dash="dash"))
    if actual:
        fig.add_scatter(x=times, y=actual, mode="lines", name="实际收盘", line=dict(color=weekly.ACTUAL, width=2.4), connectgaps=False)
    starts = [i for i, t in enumerate(times) if i == 0 or t[:10] != times[i - 1][:10]]
    fig.update_xaxes(type="category", tickvals=[times[i] for i in starts], ticktext=[common.day_text(times[i][:10]) for i in starts], showgrid=False)
    fig.update_yaxes(tickprefix="$", gridcolor=tone["grid"], zeroline=False)
    fig.update_layout(height=430, hovermode="x unified", plot_bgcolor=tone["surface"], paper_bgcolor=tone["surface"], font_color=tone["ink"],
                      hoverlabel=dict(bgcolor=tone["surface"], font_color=tone["ink"]), legend=dict(orientation="h", y=1.12), margin=dict(t=50, b=36, l=66, r=18))
    st.plotly_chart(fig, width="stretch", theme=None, config=dict(displaylogo=False))
    st.caption(f"{cutoff} 收盘 → {record['target_end']}。上涨占比只描述历史模拟路径。")


def v2_actual(record: dict) -> list | None:
    path = service.results() / "v2" / "truth" / record["cutoff"] / f"{record['model_id']}.json"
    if not path.is_file():
        return None
    t = service.read(path)
    if t["forecast_id"] != record["forecast_id"] or t["times"] != record["times"] or t["target_end"] != record["target_end"]:
        raise ValueError("实际行情与预测不匹配")
    return [record["spot"] * np.exp(r) if ok else None for r, ok in zip(t["log_returns"], t["observed"], strict=True)]


@st.cache_data(show_spinner="正在读取成绩…")
def v2_rows(root: str) -> tuple[list[dict], int]:
    return catalog.v2_scores(Path(root))


@st.cache_data(show_spinner="正在计算比较结果…")
def v2_summary(root: str, year: str, whole: bool) -> dict:
    rows = [r for r in v2_rows(root)[0] if year == "全部年份" or r["target_end"].startswith(year)]
    return service.report(rows, whole)


def v2_report() -> None:
    rows, broken = v2_rows(str(service.results()))
    if broken:
        st.warning(f"有 {broken} 份成绩不可读，已跳过。")
    if not rows:
        st.info("没有 v2 成绩。")
        return
    a, b, _ = st.columns([2, 2, 3], vertical_alignment="bottom")
    years = sorted({r["target_end"][:4] for r in rows if r["week_end"]}, reverse=True)
    year = a.selectbox("哪一年", [*years, "全部年份"])
    whole = b.segmented_control("口径", ["整周", "周中"], default="整周") != "周中"
    view = v2_summary(str(service.results()), year, whole)
    if not view["rows"]:
        st.info("这个口径没有成绩。")
        return
    pair = view["comparisons"].get("M1", {})
    if pair.get("weeks"):
        gain, skill = pair.get("har_gain"), pair.get("skill")
        boxes = st.columns(3)
        boxes[0].metric("比较了多少周", pair["weeks"], border=True)
        boxes[1].metric("M1 比 B1 的误差改善", f"{gain:+.7f}" if gain is not None else "—", border=True)
        boxes[2].metric("M1 路径分", f"{skill:.1f}" if skill is not None else "—", border=True)
        st.caption("改善为正代表神经网络 M1 比纯波动率模型 B1 好。路径分衡量区间质量，不是方向准确率。正式评估年份是 2023，之前的用于预热。")
    with st.expander("逐周明细"):
        st.dataframe(view["rows"], hide_index=True, width="stretch")
    for name, comparison in view["comparisons"].items():
        with st.expander(f"{name} · 统计检验明细"):
            if comparison.get("warning"):
                st.warning(comparison["warning"])
            st.json(comparison, expanded=False)
    path = ROOT / "reports" / "v22-metrics.json"
    if path.is_file():
        record = service.read(path)
        with st.expander("v2.2 · 2023 年探索实验"):
            st.metric("候选路径分", f"{record['path_comparison']['skill']:.2f}")
            st.caption("固定的历史报告。和未校准的 B1 相比，差异区间跨零，所以没有采用。")
            st.json(record, expanded=False)


def v2_jobs() -> None:
    st.caption("当时在 Kaggle 上跑的任务包。已停用，不会再提交。")
    jobs = service.notebooks()
    if not jobs:
        st.info("没有与当前 v2 代码匹配的任务包。")
        return
    for item in jobs:
        with st.expander(f"{item['name']} · {item['count']} 个预测日"):
            st.download_button("下载 Notebook", item["path"].read_bytes(), item["name"], "application/x-ipynb+json", key=str(item["path"]))
            st.json(item["audit"], expanded=False)


def v2_paper() -> None:
    doc = (ROOT / "docs" / "QQQ-v2.html").read_text(encoding="utf8")
    body = doc.split('<article id="intro">', 1)[1].split("</article>", 1)[0]
    blocks = body.split("<h2 id=")
    sections = ["全文", "数据与标签", "方差训练", "路径与校准", "评价与检验", "限制与复现", "参考文献"]
    a, b = st.columns([3, 1], vertical_alignment="bottom")
    topic = a.selectbox("看哪一节", sections)
    b.download_button("下载论文", doc, "QQQ-v2.html", "text/html", width="stretch")
    if topic != "全文":
        body = "<h2 id=" + blocks[sections.index(topic)]
        if topic != "参考文献":
            body += "<h2 id=" + blocks[-1]
    st.html("<article>" + body + "</article>")


# ---------- v2.3 ----------

def audit23(_: str) -> None:
    path = ROOT / "reports" / "v23-metrics.json"
    if not path.is_file():
        st.info("没有修复对照报告。")
        return
    data = service.read(path)
    a, _ = st.columns([2, 5])
    period = a.selectbox("哪一年", ["三年合计", *data["years"]])
    result = data["combined"] if period == "三年合计" else data["years"][period]
    d, means = result["direction"], result["means"]
    boxes = st.columns(4)
    boxes[0].metric("检验了多少周", result["weeks"], border=True)
    boxes[1].metric("其中判涨", f"{d['up_weeks']} / {result['direction_weeks']}", border=True)
    boxes[2].metric("下跌周抓到的比例", f"{d['down_recall']:.0%}", border=True)
    boxes[3].metric("平衡准确率（50% 为瞎猜）", f"{d['balanced_accuracy']:.1%}", border=True)
    st.dataframe(
        [
            {"模型": label, "区间误差 CRPS（千分之一）": round(means[k] * 1000, 3), "波动误差 QLIKE": round(means[k + "_qlike"], 4),
             "80% 区间实际覆盖": f"{means[k + '_cover']:.1%}", "期末覆盖": f"{means[k + '_end']:.1%}"}
            for k, label in (("raw", "原始 HAR"), ("har", "校正 HAR"), ("mix", "校正 HAR + 神经网络"))
        ],
        hide_index=True, width="stretch",
    )
    low, high = result["network_gain"]["ci95"]
    st.caption(
        f"两种误差都是越小越好。加入神经网络后误差改善的 95% 区间是 [{low * 1000:+.3f}, {high * 1000:+.3f}]（千分之一），"
        + ("跨过 0，说明看不出它有帮助。" if low <= 0 <= high else "没有跨过 0。")
    )
    with st.expander("统计明细"):
        st.json(result, expanded=False)
