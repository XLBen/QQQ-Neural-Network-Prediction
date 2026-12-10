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

from qqqnn import live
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
</style>
"""


def setup(title: str) -> dict:
    st.set_page_config(page_title=f"QQQ 预测 · {title}", page_icon="📈", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title(title)
    cfg = load_config()
    with st.sidebar:
        job_progress(cfg)
    return cfg


JOB_KIND = {"weekly": "每周训练", "backtest": "回测", "weeklyexp": "逐周训练实验", "render": "渲染视频",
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


def start_weekly(cfg: dict) -> None:
    log = open(ROOT / "results" / "weekly_last.log", "w")  # noqa: SIM115  子进程持有
    subprocess.Popen([sys.executable, "-m", "qqqnn.cli", "weekly"], cwd=ROOT,
                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def start_render(cfg: dict, run: str, fmt: str, frames_per_week: int) -> None:
    log = open(ROOT / "results" / "render_last.log", "w")  # noqa: SIM115  子进程持有
    subprocess.Popen([sys.executable, "-m", "qqqnn.cli", "render", "--run", run, "--format", fmt,
                      "--frames-per-week", str(frames_per_week)], cwd=ROOT,
                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def weekly_panel(cfg: dict) -> None:
    """「训练下一周」按钮及其状态说明。"""
    anchor, monday = calendar.target_week(calendar.now_ny())
    job = running_job(cfg)
    if job:
        st.info(f"⏳ 正在运行：{job.get('stage', '')}（{job.get('progress', 0):.0%}）。可在「训练过程」页实时查看。")
        return
    if live.exists(cfg, monday):
        st.success(f"✅ {monday.date()} 这一周的预测已生成。本周五收盘（美东 16:15）后可以训练下一周。")
        return
    st.warning(f"{anchor.date()} 那一周已收盘，还没有 {monday.date()} 这一周的预测。")
    if st.button(f"🚀 加入新数据并训练 {monday.date()} 这一周", type="primary"):
        start_weekly(cfg)
        st.toast("已在后台启动，请到「训练过程」页查看")
        st.rerun()


# —— 图表 ——

SCENARIO = {"up": ("44,160,44", "偏涨"), "down": ("214,39,40", "偏跌")}


def fan_figure(fan: dict, bars: pd.DataFrame | None, title: str = "", scenario: dict | None = None) -> go.Figure:
    """虚化扇面 + 情景收束主线 + 实际 5 分钟走势。横轴压缩掉夜间，按 K 线序号排列。"""
    times = pd.to_datetime(fan["times"])
    x = list(range(len(times)))
    hover = [t.strftime("%m-%d %H:%M") for t in times]
    q = fan["quantiles"]
    fig = go.Figure()
    for path in fan["samples"]:
        fig.add_trace(go.Scatter(x=x, y=path, mode="lines", line=dict(width=0.6, color=f"rgba({BAND},0.12)"),
                                 hoverinfo="skip", showlegend=False))
    for lo, hi, a, name in [("0.10", "0.90", 0.18, "80% 区间"), ("0.25", "0.75", 0.30, "50% 区间")]:
        fig.add_trace(go.Scatter(x=x, y=q[hi], mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=q[lo], mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=f"rgba({BAND},{a})", name=name, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=q["0.50"], mode="lines", name="全部路径中位数",
                             line=dict(color=f"rgba({BAND},0.6)", width=1, dash="dash"),
                             text=hover, hovertemplate="%{text}<br>中位数 %{y:.2f}<extra></extra>"))
    if scenario:
        main = scenario["main"]
        alt = "down" if main == "up" else "up"
        rgb, label = SCENARIO[main]
        s = scenario[main]
        fig.add_trace(go.Scatter(x=x, y=s["q75"], mode="lines", line=dict(width=0), hoverinfo="skip",
                                 showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=s["q25"], mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=f"rgba({rgb},0.15)", name=f"主情景区间（{label}）", hoverinfo="skip"))
        a_rgb, a_label = SCENARIO[alt]
        fig.add_trace(go.Scatter(x=x, y=scenario[alt]["median"], mode="lines",
                                 name=f"备选：{a_label} {scenario[alt]['prob']:.0%}",
                                 line=dict(color=f"rgba({a_rgb},0.6)", width=1, dash="dot"),
                                 text=hover, hovertemplate="%{text}<br>备选 %{y:.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=x, y=s["median"], mode="lines", name=f"主情景：{label} {s['prob']:.0%}",
                                 line=dict(color=f"rgb({rgb})", width=3),
                                 text=hover, hovertemplate="%{text}<br>主情景 %{y:.2f}<extra></extra>"))
    fig.add_hline(y=fan["S0"], line=dict(color="gray", width=1, dash="dot"),
                  annotation_text=f"上周收盘 {fan['S0']:.2f}", annotation_position="top left")
    if bars is not None:
        actual = bars["Close"].reindex(times)
        if actual.notna().any():
            fig.add_trace(go.Scatter(x=x, y=actual.to_numpy(), mode="lines", name="实际走势",
                                     line=dict(color=ACTUAL, width=2), text=hover,
                                     hovertemplate="%{text}<br>实际 %{y:.2f}<extra></extra>"))
    day_starts = [i for i in x if i == 0 or times[i].normalize() != times[i - 1].normalize()]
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
    fig.update_layout(title=title, height=560, hovermode="x unified", yaxis_title="QQQ 价格",
                      margin=dict(l=10, r=10, t=60, b=60), legend=dict(orientation="h", y=-0.1, x=0.5, xanchor="center"))
    return fig


def pct(v: float | None, digits: int = 1) -> str:
    return "—" if v is None or pd.isna(v) else f"{v:.{digits}%}"
