"""前端公共部分：配置、后台任务、图表。

规则：这里只做「展示」和「触发」。计算逻辑都在 src/qqqnn/ 里。
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from qqqnn import pipeline
from qqqnn.config import ROOT, load_config
from qqqnn.data import calendar
from qqqnn.tracking import list_runs, read_status

WEEKDAY = ["周一", "周二", "周三", "周四", "周五"]
BAND = "76, 120, 168"     # 扇面主色（蓝）
ACTUAL = "#E4572E"        # 实际走势（橙红）


pio.templates["qqq"] = go.layout.Template(layout=dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#E6E6E6"),
    xaxis=dict(gridcolor="#262B36", zerolinecolor="#262B36"), yaxis=dict(gridcolor="#262B36", zerolinecolor="#262B36"),
    colorway=["#4C9BE8", "#F0A202", "#2CA02C", "#E8574C", "#B279A2", "#72B7B2"]))
pio.templates.default = "plotly_dark+qqq"

CSS = """
<style>
div[data-testid="stMetric"] {background: #1A1F2B; border: 1px solid #262B36; border-radius: 10px; padding: 12px 16px;}
div[data-testid="stMetricLabel"] p {color: #8A8F98;}
div[data-testid="stMetricValue"] > div {font-size: clamp(1.2rem, 2.2vw, 2rem); white-space: normal; overflow: visible;}
div[data-testid="stMetricDelta"] > div {white-space: normal;}
.card {background: #1A1F2B; border: 1px solid #262B36; border-radius: 12px; padding: 14px 18px; height: 100%;}
.card .k {color: #8A8F98; font-size: 0.9rem;}
.card .v {font-size: 2rem; font-weight: 700; line-height: 1.3; margin: 2px 0;}
.card .s {color: #B8BCC4; font-size: 0.85rem;}
.tag {display: inline-block; padding: 1px 8px; border-radius: 10px; font-size: 0.8rem; margin-left: 6px;
      vertical-align: middle; background: #262B36; color: #E6E6E6;}
</style>
"""

GREEN, RED, AMBER, GREY = "#2CA02C", "#E8574C", "#F0A202", "#8A8F98"


def init() -> None:
    """入口（Home.py）调用一次：页面设置、样式、侧边栏的后台任务进度。"""
    st.set_page_config(page_title="QQQ 神经网络预测", page_icon="📈", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    with st.sidebar:
        job_progress(load_config())
        st.caption("研究和学习用途，不构成投资建议。")


def symbol() -> str:
    """目标资产代码（configs/base.yaml 的 target.symbol）。"""
    return load_config()["target"]["symbol"]


def setup(title: str, subtitle: str | None = None) -> dict:
    st.title(title)
    if subtitle:
        st.caption(subtitle)
    return load_config()


def card(col, title: str, value: str, sub: str = "", color: str | None = None, tag: str | None = None) -> None:
    """一张大字卡片：标题 / 主值 / 一行说明。"""
    style = f' style="color:{color}"' if color else ""
    t = f'<span class="tag">{tag}</span>' if tag else ""
    col.markdown(f'<div class="card"><div class="k">{title}{t}</div><div class="v"{style}>{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def level(q: float | None) -> tuple[str, str]:
    """历史分位 → （程度词, 颜色）。q = 高于多少比例的历史周。"""
    if q is None:
        return "—", GREY
    if q >= 0.9:
        return "很高", RED
    if q >= 0.7:
        return "偏高", AMBER
    if q >= 0.3:
        return "正常", GREY
    if q >= 0.1:
        return "偏低", GREEN
    return "很低", GREEN


def lean(prob: float) -> str:
    """主情景概率 → 方向倾向的强弱。"""
    d = abs(prob - 0.5)
    return "几乎五五开" if d < 0.03 else ("略有倾向" if d < 0.08 else "倾向明显")


JOB_KIND = {"daily": "生成预测", "weekly": "每周训练", "backtest": "回测", "weeklyexp": "逐周训练实验", "render": "渲染视频",
            "ablation": "对照实验"}


def _fmt_secs(s: float) -> str:
    s = int(max(s, 0))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


@st.fragment(run_every=2)
def job_progress(cfg: dict) -> None:
    """侧边栏：后台任务的实时进度条（阶段、百分比、已用时间、预计剩余）。每 2 秒刷新。"""
    jobs = running_jobs(cfg)
    if not jobs:
        if st.session_state.pop("_job_was_running", False):
            st.success("✅ 后台任务已完成")
        return
    st.session_state["_job_was_running"] = True
    for job in jobs:
        _job_bar(job)


def _job_bar(job: dict) -> None:
    p = float(job.get("progress") or 0.0)
    kind = JOB_KIND.get(job["run"].split("-", 2)[-1], "后台任务")
    try:
        started = datetime.strptime(job["run"][:15], "%Y%m%d-%H%M%S")
        elapsed = (datetime.now() - started).total_seconds()
    except ValueError:
        elapsed = 0.0
    eta = elapsed * (1 - p) / p if p > 0.02 else None
    st.markdown(f"**⏳ {kind}进行中**")
    st.progress(min(max(p, 0.0), 1.0), text=f"{p:.0%}")
    st.caption(job.get("stage", ""))
    st.caption(f"已用 {_fmt_secs(elapsed)}" + (f" · 预计剩余 {_fmt_secs(eta)}" if eta is not None else " · 估算中…"))
    if job.get("data_cursor") and job.get("data_start") and job.get("data_end"):
        a, b, c = (pd.Timestamp(job[k]) for k in ("data_start", "data_end", "data_cursor"))
        q = min(max((c - a) / (b - a), 0.0), 1.0) if b > a else 1.0
        st.markdown("**📚 全部数据进度**")
        st.progress(q, text=f"已学到 {c.date()}（{q:.0%}）")
        st.caption(f"全部数据：{a.date()} → {b.date()}")


def rank_text(q: float | None) -> str | None:
    """历史分位 → 「高于 93% 的历史周」，给 st.metric 的 delta 用。"""
    if q is None:
        return None
    return f"高于 {q:.0%} 的历史周" if q >= 0.5 else f"低于 {1 - q:.0%} 的历史周"


# —— 后台任务（每周流程）——

def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def running_jobs(cfg: dict) -> list[dict]:
    out = []
    for run in list_runs(cfg)[:8]:
        s = read_status(run)
        if s and not s.get("done") and _alive(s.get("pid")):
            out.append({"run": run.name, **s})
    return out


def running_job(cfg: dict) -> dict | None:
    jobs = running_jobs(cfg)
    return jobs[0] if jobs else None


def start_daily(cfg: dict) -> None:
    log = open(ROOT / "results" / "daily_last.log", "w")  # noqa: SIM115  子进程持有
    subprocess.Popen([sys.executable, "-m", "qqqnn.cli", "daily"], cwd=ROOT,
                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def start_render(cfg: dict, run: str, fmt: str, frames_per_week: int) -> None:
    log = open(ROOT / "results" / "render_last.log", "w")  # noqa: SIM115  子进程持有
    subprocess.Popen([sys.executable, "-m", "qqqnn.cli", "render", "--run", run, "--format", fmt,
                      "--frames-per-week", str(frames_per_week)], cwd=ROOT,
                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def daily_panel(cfg: dict) -> None:
    """「生成预测」按钮：最近一个已收盘的交易日还没有预测时才出现。"""
    st_ = pipeline.forecast_status(cfg)
    if running_job(cfg) or st_["exists"]:
        return  # 正在运行的任务显示在侧边栏；已生成则不打扰
    c1, c2 = st.columns([4, 1])
    how = ("这周的模型已经训练好，大约 1 分钟。" if st_["model_ready"]
           else "这是本周第一次预测，要先用最新数据重训模型（每周一次），大约需要 15–25 分钟，进度显示在左侧。")
    c1.warning(f"{st_['day']:%m-%d}（{WEEKDAY[st_['day'].weekday()]}）已收盘，还没有这一天的预测"
               f"（目标：{st_['target']:%m-%d} {WEEKDAY[st_['target'].weekday()]}收盘）。{how}")
    if c2.button(f"🚀 生成 {st_['day']:%m-%d} 的预测", type="primary", use_container_width=True):
        start_daily(cfg)
        st.toast("已在后台启动，进度见左侧")
        st.rerun()


# —— 图表 ——

SCENARIO = {"up": ("44,160,44", "偏涨"), "down": ("214,39,40", "偏跌")}


EARLIER_RGB = "255,190,60"
BACKFILL_RGB = "170,150,255"  # 事后补算的预测：淡紫虚线，和当时做的预测（黄线）区分


def fan_figure(fan: dict, bars: pd.DataFrame | None, title: str = "", scenario: dict | None = None,
               detail: bool = False, earlier: list[tuple[str, dict]] | None = None,
               typical: list[float] | None = None, start_label: str = "预测起点",
               week_times: list[str] | None = None,
               backfill: list[tuple[str, dict]] | None = None) -> go.Figure:
    """虚化扇面 + 情景收束主线 + 实际 5 分钟走势。横轴压缩掉夜间，按 K 线序号排列。

    detail=False 只画最重要的：80% 区间、预测走向、实际走势；detail=True 再加 50% 区间、模拟路径、另一种可能等。
    earlier：同一目标日更早的预测（标签, fan），画成淡线；横轴从最早的那份预测开始，能看到整周。
    typical：一条典型走法（示意）。
    week_times：整周的 K 线时间（live.week_view）；给了就从周一画起，已过去的日子显示实际走势。
    backfill：事后补算的预测（不是当时做的），画成虚线并在图例里标明。
    """
    backfill = [(k, f) for k, f in (backfill or []) if f.get("times")]
    earlier = [(k, f) for k, f in (earlier or []) if f.get("times")]
    all_times = pd.to_datetime(earlier[0][1]["times"]) if earlier else pd.to_datetime(fan["times"])
    all_times = all_times.union(pd.to_datetime(fan["times"]))
    for _, f in backfill:
        all_times = all_times.union(pd.to_datetime(f["times"]))
    if week_times:
        all_times = all_times.union(pd.to_datetime(week_times))
    pos = {t: i for i, t in enumerate(all_times)}
    all_hover = [t.strftime("%m-%d %H:%M") for t in all_times]
    times = pd.to_datetime(fan["times"])
    x = [pos[t] for t in times]
    hover = [all_hover[i] for i in x]
    q = fan["quantiles"]
    fig = go.Figure()
    for path in fan["samples"] if detail else []:
        fig.add_trace(go.Scatter(x=x, y=path, mode="lines", line=dict(width=0.6, color=f"rgba({BAND},0.12)"),
                                 hoverinfo="skip", showlegend=False))
    bands = [("0.10", "0.90", 0.22, "80% 可能区间"), ("0.25", "0.75", 0.30, "50% 可能区间")]
    for lo, hi, a, name in bands if detail else bands[:1]:
        fig.add_trace(go.Scatter(x=x, y=q[hi], mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=q[lo], mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=f"rgba({BAND},{a})", name=name, hoverinfo="skip"))
    if detail:
        fig.add_trace(go.Scatter(x=x, y=q["0.50"], mode="lines", name="全部路径中位数",
                                 line=dict(color=f"rgba({BAND},0.6)", width=1, dash="dash"),
                                 text=hover, hovertemplate="%{text}<br>中位数 %{y:.2f}<extra></extra>"))
    if scenario:
        main = scenario["main"]
        alt = "down" if main == "up" else "up"
        rgb, label = SCENARIO[main]
        s = scenario[main]
        if detail:
            fig.add_trace(go.Scatter(x=x, y=s["q75"], mode="lines", line=dict(width=0), hoverinfo="skip",
                                     showlegend=False))
            fig.add_trace(go.Scatter(x=x, y=s["q25"], mode="lines", line=dict(width=0), fill="tonexty",
                                     fillcolor=f"rgba({rgb},0.15)", name=f"{label}情景的区间", hoverinfo="skip"))
            a_rgb, a_label = SCENARIO[alt]
            fig.add_trace(go.Scatter(x=x, y=scenario[alt]["median"], mode="lines",
                                     name=f"另一种可能：{a_label}（{scenario[alt]['prob']:.0%}）",
                                     line=dict(color=f"rgba({a_rgb},0.6)", width=1, dash="dot"),
                                     text=hover, hovertemplate="%{text}<br>另一种可能 %{y:.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=x, y=s["median"], mode="lines", name=f"预测走向：{label}（{s['prob']:.0%}）",
                                 line=dict(color=f"rgb({rgb})", width=3),
                                 text=hover, hovertemplate="%{text}<br>预测走向 %{y:.2f}<extra></extra>"))
    for k, (label, f) in enumerate(earlier):
        sc = f.get("scenarios")
        if not sc:
            continue
        ex = [pos[t] for t in pd.to_datetime(f["times"])]
        fig.add_trace(go.Scatter(x=ex, y=sc[sc["main"]]["median"], mode="lines", name=f"{label}的预测",
                                 line=dict(color=f"rgba({EARLIER_RGB},{0.25 + 0.5 * (k + 1) / len(earlier):.2f})",
                                           width=1.5),
                                 text=[all_hover[i] for i in ex],
                                 hovertemplate="%{text}<br>" + label + " %{y:.2f}<extra></extra>"))
    for k, (label, f) in enumerate(backfill):
        sc = f.get("scenarios")
        if not sc:
            continue
        ex = [pos[t] for t in pd.to_datetime(f["times"])]
        fig.add_trace(go.Scatter(x=ex, y=sc[sc["main"]]["median"], mode="lines", name=f"{label}（事后补算）",
                                 line=dict(color=f"rgba({BACKFILL_RGB},{0.35 + 0.5 * (k + 1) / len(backfill):.2f})",
                                           width=1.5, dash="dash"),
                                 text=[all_hover[i] for i in ex],
                                 hovertemplate="%{text}<br>" + label + "（补算） %{y:.2f}<extra></extra>"))
    if typical is not None:
        tx = x[len(x) - len(typical):]
        fig.add_trace(go.Scatter(x=tx, y=typical, mode="lines", name="一种可能的走法（示意，不是预测）",
                                 line=dict(color="rgba(230,230,230,0.8)", width=1.5, dash="dot"),
                                 text=[hover[i] for i in tx], hovertemplate="%{text}<br>示意 %{y:.2f}<extra></extra>"))
    fig.add_hline(y=fan["S0"], line=dict(color="gray", width=1, dash="dot"),
                  annotation_text=f"{start_label} {fan['S0']:.2f}", annotation_position="top left")
    if bars is not None:
        actual = bars["Close"].reindex(all_times)
        if actual.notna().any():
            fig.add_trace(go.Scatter(x=list(range(len(all_times))), y=actual.to_numpy(), mode="lines",
                                     name="实际走势（5 分钟）", line=dict(color=ACTUAL, width=2), text=all_hover,
                                     hovertemplate="%{text}<br>实际 %{y:.2f}<extra></extra>"))
    if x[0] > 0:
        fig.add_vrect(x0=-0.5, x1=x[0] - 0.5, fillcolor="rgba(128,128,128,0.08)", line_width=0,
                      annotation_text="已经过去", annotation_position="top left")
    times = all_times
    day_starts = [i for i in range(len(times)) if i == 0 or times[i].normalize() != times[i - 1].normalize()]
    for i in day_starts[1:]:
        fig.add_vline(x=i - 0.5, line=dict(color="rgba(128,128,128,0.35)", width=1))
    fomc, cpi = calendar.fomc_days(), calendar.cpi_days()
    for i, t in enumerate(times):
        if t.normalize() in fomc and t.hour == 14 and t.minute == 0:
            fig.add_vline(x=i, line=dict(color="#B279A2", width=1, dash="dot"),
                          annotation_text="FOMC 决议", annotation_position="top left")
        if t.normalize() in cpi and t.hour == 9 and t.minute == 30:
            fig.add_vline(x=i, line=dict(color="#F58518", width=1, dash="dot"),
                          annotation_text="CPI 08:30", annotation_position="top right")
    # 纵轴聚焦在 80% 区间（和实际走势）附近，个别极端样本路径允许出界
    lows, highs = [min(q["0.10"]), fan["S0"]], [max(q["0.90"]), fan["S0"]]
    for _, f in earlier + backfill:
        lows.append(min(f["quantiles"]["0.10"]))
        highs.append(max(f["quantiles"]["0.90"]))
    if bars is not None:
        a = bars["Close"].reindex(times).dropna()
        if len(a):
            lows.append(a.min())
            highs.append(a.max())
    lo, hi = min(lows), max(highs)
    pad = 0.15 * (hi - lo)
    fig.update_yaxes(range=[lo - pad, hi + pad])
    fig.update_xaxes(tickvals=day_starts,
                     ticktext=[f"{WEEKDAY[times[i].weekday()]} {times[i]:%m/%d}" for i in day_starts])
    fig.update_layout(title=title, height=520, hovermode="x unified", yaxis_title=f"{symbol()} 价格",
                      margin=dict(l=10, r=10, t=60, b=60), legend=dict(orientation="h", y=-0.1, x=0.5, xanchor="center"))
    return fig


def pct(v: float | None, digits: int = 1) -> str:
    return "—" if v is None or pd.isna(v) else f"{v:.{digits}%}"
