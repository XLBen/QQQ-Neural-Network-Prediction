"""训练过程：实时损失曲线、进度、每折评分。训练进行中每 2 秒自动刷新。"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import ui

from qqqnn.tracking import list_runs, read_progress, read_status

cfg = ui.setup("训练过程")
ui.weekly_panel(cfg)

runs = list_runs(cfg)
if not runs:
    st.info("还没有训练记录。")
    st.stop()
run = runs[[r.name for r in runs].index(st.selectbox("选择一次运行", [r.name for r in runs]))]


@st.fragment(run_every=2)
def live_view():
    status = read_status(run)
    events = read_progress(run)
    running = not status.get("done")
    st.progress(min(float(status.get("progress", 1.0 if not running else 0)), 1.0),
                text=f"{'⏳ ' if running else ''}{status.get('stage', '')}"
                     + (f"　|　训练截止 {status['cutoff']} → 预测 {status['target_week']}" if "cutoff" in status else ""))
    if status.get("error"):
        st.error(status["error"])
    if not events:
        return
    ev = pd.DataFrame(events)

    epochs = ev[ev["kind"] == "epoch"] if "kind" in ev else pd.DataFrame()
    if not epochs.empty:
        folds = list(dict.fromkeys(epochs["fold"]))
        default = folds[-1]
        fold = st.radio("神经网络 · 查看哪一折（测试年份）", folds, index=folds.index(default), horizontal=True,
                        key=f"fold_{run.name}") if not running else default
        e = epochs[epochs["fold"] == fold]
        fig = go.Figure()
        palette = px.colors.qualitative.Set2
        for i, (seed, g) in enumerate(e.groupby("seed")):
            col = palette[i % len(palette)]
            fig.add_trace(go.Scatter(x=g["epoch"], y=g["train_loss"], mode="lines", name=f"种子{int(seed)} 训练",
                                     line=dict(color=col, dash="dot", width=1)))
            fig.add_trace(go.Scatter(x=g["epoch"], y=g["val_loss"], mode="lines", name=f"种子{int(seed)} 验证",
                                     line=dict(color=col, width=2)))
        done = ev[(ev["kind"] == "seed_done") & (ev["fold"] == fold)] if "kind" in ev else pd.DataFrame()
        if not done.empty:
            fig.add_trace(go.Scatter(x=done["best_epoch"], y=done["best_val_loss"], mode="markers",
                                     name="早停点（最佳验证损失）", marker=dict(symbol="star", size=12, color="black")))
        fig.update_layout(title=f"多任务神经网络损失曲线 · {fold}", xaxis_title="epoch", yaxis_title="损失",
                          height=430, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("虚线是训练损失，实线是验证损失。训练损失一直下降、验证损失开始回升的地方就是过拟合的起点，"
                   "星号是早停保留下来的模型。")

    fd = ev[ev["kind"] == "fold_done"] if "kind" in ev else pd.DataFrame()
    if not fd.empty:
        st.subheader("每一折的样本外表现")
        c1, c2 = st.columns(2)
        f1 = px.bar(fd, x="fold", y="auc_up", color="model", barmode="group", title="上涨方向 AUC（0.5 = 随机）")
        f1.add_hline(y=0.5, line_dash="dot")
        c1.plotly_chart(f1, use_container_width=True)
        fd = fd.assign(vol_gain=fd["vol_mae_naive"] - fd["vol_mae_log"])
        f2 = px.bar(fd, x="fold", y="vol_gain", color="model", barmode="group",
                    title="波动率预测相对朴素基准的改进（>0 更好）")
        c2.plotly_chart(f2, use_container_width=True)

    md = ev[ev["kind"] == "model_done"] if "kind" in ev else pd.DataFrame()
    if not md.empty:
        st.subheader("本次运行的评分卡（样本外汇总）")
        cols = ["model", "period", "n_weeks", "auc_up", "brier_skill", "vol_mae_log", "vol_mae_naive",
                "auc_crash", "strat_sharpe", "bh_sharpe", "strat_maxdd", "bh_maxdd"]
        st.dataframe(md[cols].set_index("model").style.format(precision=3), use_container_width=True)

    msgs = ev[ev["kind"] == "message"] if "kind" in ev else pd.DataFrame()
    if not msgs.empty:
        with st.expander("运行日志", expanded=running):
            st.code("\n".join(msgs["text"].tolist()[-30:]), language=None)


live_view()
