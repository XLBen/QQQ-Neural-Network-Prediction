"""各页面共用的标题、配色、缓存读取和 K 线视图。只负责展示。"""

import numpy as np
import pandas as pd
import streamlit as st

from qqqnn import catalog
from qqqnn.candles import service, weekly
from qqqnn.viz import candles as chart

WEEKDAY = "一二三四五六日"
FIELDS = ["Open", "High", "Low", "Close", "Volume"]
PRICE = {f"{side}{k}": st.column_config.NumberColumn(format="%.2f") for side in ("预测", "实际") for k in "开高低收"}

STYLE = """<style>
.block-container{max-width:1240px;padding-top:2.6rem}
h1{font-size:2rem!important;padding-bottom:.2rem!important}
[data-testid="stMetricValue"]{font-size:1.55rem}
[data-testid="stMetricLabel"] p{opacity:.75}
@media(max-width:640px){[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"])>[data-testid="stColumn"]{min-width:calc(50% - 1rem)!important;flex:1 1 calc(50% - 1rem)!important}}
article{max-width:820px;margin:auto;line-height:1.95}
article .eq{background:rgba(127,140,155,.14);padding:16px;text-align:center;font:italic 19px Georgia;border-radius:10px}
article h2{border-top:1px solid rgba(127,140,155,.35);padding-top:24px;margin-top:26px}
article .eyebrow{opacity:.7;letter-spacing:2px}
</style>"""


def dark() -> bool:
    return st.get_option("theme.base") == "dark"


def heading(text: str, note: str) -> None:
    st.markdown(STYLE, unsafe_allow_html=True)
    st.title(text)
    st.caption(note)


def day_text(day: str) -> str:
    t = pd.Timestamp(day)
    return f"{t:%m/%d} 周{WEEKDAY[t.day_of_week]}"


@st.cache_data(ttl=60, show_spinner="正在读取行情…")
def outcome(cutoff: str) -> dict:
    """该周全部模型共用的实际行情，以及每个模型的对照指标。一分钟内不重复计算。"""
    records = service.forecasts(cutoff)
    real = service.truth(next(iter(records.values())))
    return dict(actual=real["actual"], metrics={k: service.against(r, real) for k, r in records.items()})


@st.cache_data(ttl=30, show_spinner=False)
def progress() -> dict:
    return weekly.state()


def same_computer() -> bool:
    """前端默认对局域网开放。更新会推送到 GitHub，所以只允许本机点。"""
    return st.context.ip_address in (None, "127.0.0.1", "::1")


def update_bar() -> None:
    """状态和「更新」按钮。按钮只调用固定的每周流程，在后台运行，离开页面也不会中断。"""
    left, right = st.columns([6, 1], vertical_alignment="center")
    with left:
        status_line()
    local = same_computer()
    busy = weekly.running()
    tip = "补最新行情、复盘、预测下周，做过的会跳过；新存档会提交并推送到 GitHub。" if local else "只能在运行前端的这台电脑上更新。"
    if right.button("更新中…" if busy else "更新", icon=":material/sync:", help=tip, disabled=busy or not local, width="stretch", key="update"):
        weekly.start()
        st.rerun()
    if weekly.running():
        watch()
    elif job := weekly.last():
        report(job)


@st.fragment(run_every=1.5)
def watch() -> None:
    """更新时每隔一会儿刷新进度，跑完后整页重画。"""
    job = weekly.last()
    if not job["running"]:
        st.cache_data.clear()
        st.rerun(scope="app")
    box = st.status("正在更新，通常不到一分钟…", expanded=True)  # 不用 with：退出时会自动变成「已完成」
    box.code(job["text"] or "正在启动…", language=None)


def report(job: dict) -> None:
    with st.status("更新完成" if job["ok"] else "更新没有全部做成，详情如下", state="complete" if job["ok"] else "error", expanded=not job["ok"]):
        st.code(job["text"], language=None)


def status_line() -> None:
    """行情更新到哪、下周预测做了没有。要动手时才用醒目的提示。"""
    s = progress()
    names = {k: v["name"] for k, v in catalog.load()["active"].items()}
    target = f"{s['first']:%m/%d} – {pd.Timestamp(s['target_end']):%m/%d}"
    missing = [names[k] for k, kind in s["forecasts"].items() if kind is None]
    todo = []
    if s["stale"]:
        todo.append(f"行情还没更新到 {day_text(s['closed'])} 收盘")
    if missing:
        late = "已经开盘，现在做只能算补算" if s["opened"] else f"要在 {day_text(s['first'])} 美东 {s['first']:%H:%M} 前做"
        todo.append(f"{target} 缺 {'、'.join(missing)} 的预测（{late}）")
    if s["waiting"]:
        todo.append(f"有 {len(s['waiting'])} 个走完的实盘周还没复盘")
    if todo:
        st.warning(f"**需要更新：**{'；'.join(todo)}。点「更新」即可。")
    else:
        kinds = set(s["forecasts"].values())
        kind = "盘前存档" if kinds == {"live"} else "含事后补算"
        st.caption(
            f":green[✓] 行情到 {day_text(s['data_to'])} {s['data_to']:%H:%M}（美东）　·　{target} 预测已做好，{kind}　·　"
            f"模型训练到 {day_text(min(t for t in s['trained'].values() if t)) if s['age'] is not None else '未知'}"
        )
    if s["retrain"]:
        st.caption(f"模型已经 {s['age']} 周没有重训，可以安排一次 Kaggle 训练。")


@st.cache_data(show_spinner=False)
def test_results() -> dict:
    return catalog.tests()


def span(record: dict) -> str:
    return f"{pd.Timestamp(record['times'][0]):%Y/%m/%d} – {pd.Timestamp(record['target_end']):%m/%d}"


def week_text(cutoff: str) -> str:
    """下拉里的一行：日期、所处阶段、是否补算。"""
    record = next(iter(service.forecasts(cutoff).values()))
    return f"{span(record)}　{service.stage(record)}{' · 补算' if record['kind'] != 'live' else ''}"


def date_picker(weeks: list[str], key: str) -> tuple[str, str | None, st.delta_generator.DeltaGenerator]:
    """日期都在这里选：先选哪一周，再选整周或某一天。返回截止日、单日（整周为 None）和右侧空位。"""
    left, middle, right = st.columns([2.3, 1.3, 3.4], vertical_alignment="bottom")
    cutoff = left.selectbox("哪一周", weeks, format_func=week_text, key=key + "week")
    times = next(iter(service.forecasts(cutoff).values()))["times"]
    days = list(dict.fromkeys(t[:10] for t in times))
    day = middle.selectbox("哪一天", ["整周", *days], format_func=lambda d: d if d == "整周" else day_text(d), key=f"{key}day{cutoff}")
    return cutoff, None if day == "整周" else day, right


def percent(value: float | None, signed: bool = False) -> str:
    return "—" if value is None or pd.isna(value) else f"{value:+.1%}" if signed else f"{value:.1%}"


def forecast_cards(record: dict) -> None:
    """还没有实际行情时，先给出这份预测画了什么。"""
    o = service.outline(record)
    boxes = st.columns(4)
    boxes[0].metric("上周收盘", f"${record['spot']:.2f}", day_text(record["cutoff"]), delta_color="off", delta_arrow="off", border=True)
    boxes[1].metric("画到周末收盘", f"${o['end']:.2f}", percent(o["end_move"], True), delta_color="off", delta_arrow="off", border=True)
    boxes[2].metric(f"画的最高点 · {day_text(o['high_at'])}", f"${o['high']:.2f}", percent(o["high_move"], True), delta_color="off", delta_arrow="off", border=True)
    boxes[3].metric(f"画的最低点 · {day_text(o['low_at'])}", f"${o['low']:.2f}", percent(o["low_move"], True), delta_color="off", delta_arrow="off", border=True)


def score_cards(m: dict) -> None:
    boxes = st.columns(4)
    for box, label, value, base in (
        (boxes[0], "振幅平均偏差", f"{np.expm1(m['range']):.0%}", f"近 20 日均值 {np.expm1(m['range_base']):.0%}"),
        (boxes[1], "成交量平均偏差", f"{np.expm1(m['volume']):.0%}", f"近 20 日均值 {np.expm1(m['volume_base']):.0%}"),
        (boxes[2], "收盘平均误差", f"{m['close']:.2%}", f"画平线 {m['close_flat']:.2%}"),
        (boxes[3], "涨跌颜色命中", percent(m["color"]), f"永远猜涨 {percent(m['color_up'])}"),
    ):
        box.metric(label, value, base, delta_color="off", delta_arrow="off", border=True)


def candles(cutoff: str, name: str, day: str | None, *, split: bool, band: bool) -> None:
    """一个模型、一周的图、关键数与逐根表。"""
    record = service.forecasts(cutoff)[name]
    try:
        result = outcome(cutoff)
        actual, metrics = result["actual"], result["metrics"][name]
    except (ValueError, OSError, KeyError) as exc:
        st.warning(f"实际行情暂时无法对齐：{exc}")
        actual, metrics = pd.DataFrame(np.nan, index=pd.DatetimeIndex(record["times"]), columns=FIELDS), None
    frame = chart.table(record, actual, 15)
    if metrics is None:
        forecast_cards(record)
    else:
        score_cards(metrics)
    fig = chart.chart(frame, record, split=split, band=band, day=day, dark=dark())
    st.plotly_chart(fig, width="stretch", theme=None, config=dict(displaylogo=False), key=f"chart{name}{cutoff}")
    kind = "盘前存档" if record["kind"] == "live" else "事后补算，不计成绩"
    done = f"已对照 {metrics['bars']} / {len(frame)} 根。" if metrics else "开盘后刷新页面，就能看到实际 K 线。"
    st.caption(
        f"蓝色是预测（空心涨、实心跌），绿涨红跌是实际，虚线是上周收盘价。{done}　"
        f"{kind} · 生成于美东 {record['created_at'].replace('T', ' ')[:16]}"
    )
    with st.expander("逐根数据"):
        rows = frame if day is None else frame[frame.index.strftime("%Y-%m-%d") == day]
        st.dataframe(rows, width="stretch", column_config=PRICE)
