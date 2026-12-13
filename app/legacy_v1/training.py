"""训练进度：实时损失曲线、进度、每一年的样本外表现。训练进行中每 2 秒自动刷新。"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import ui

from qqqnn.tracking import list_runs, read_progress, read_status

cfg = ui.setup("训练进度", "每次训练、回测、实验都会留下一条运行记录。正在运行的任务在最上面，进度也会显示在左侧。")

runs = list_runs(cfg)
if not runs:
    st.info("还没有训练记录。")
    st.stop()


running = {j["run"] for j in ui.running_jobs(cfg)}


def run_label(r) -> str:
    kind = ui.JOB_KIND.get(r.name.split("-", 2)[-1], r.name.split("-", 2)[-1])
    s = read_status(r)
    state = "⏳ 运行中" if r.name in running else ("✅" if s.get("ok", True) and s.get("done") else "⚠️ 未完成")
    return f"{state} {r.name[4:6]}-{r.name[6:8]} {r.name[9:11]}:{r.name[11:13]} · {kind}"


ordered = [r for r in runs if r.name in running] + [r for r in runs if r.name not in running]
run = st.selectbox("选择一次运行", ordered, format_func=run_label)


@st.fragment(run_every=2)
def live_view():
    status = read_status(run)
    events = read_progress(run)
    running = not status.get("done")
    st.progress(min(float(status.get("progress", 1.0 if not running else 0)), 1.0),
                text=f"{'⏳ ' if running else ''}{status.get('stage', '')}"
                     + (f"　|　数据截止 {status['cutoff']} → 预测到 {status.get('target', status.get('target_week', '—'))}" if "cutoff" in status else ""))
    if status.get("error"):
        st.error(status["error"])
    if not events:
        return
    ev = pd.DataFrame(events)

    epochs = ev[ev["kind"] == "epoch"] if "kind" in ev else pd.DataFrame()
    if not epochs.empty:
        folds = list(dict.fromkeys(epochs["fold"]))
        default = folds[-1]
        fold = st.radio("查看哪一年（用之前的数据训练、预测这一年）", folds, index=folds.index(default), horizontal=True,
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
        fig.update_layout(title=f"神经网络的训练曲线 · {fold}", xaxis_title="训练轮数", yaxis_title="损失（越低越好）",
                          height=430, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("虚线 = 在训练数据上的损失，实线 = 在留出的验证数据上的损失。训练损失一直降、验证损失开始回升，"
                   "就是开始「死记硬背」（过拟合）了；星号是自动停下并保留的那一刻。每种颜色是一个独立训练的网络。")

    fd = ev[ev["kind"] == "fold_done"] if "kind" in ev else pd.DataFrame()
    if not fd.empty:
        fd = fd.sort_values("fold")  # 并行训练时各年完成的先后不定
    if not fd.empty:
        st.subheader("每一年的样本外表现")
        c1, c2 = st.columns(2)
        f1 = px.bar(fd, x="fold", y="auc_up", color="model", barmode="group", title="方向区分能力（0.5 = 瞎猜）")
        f1.add_hline(y=0.5, line_dash="dot")
        c1.plotly_chart(f1, use_container_width=True)
        fd = fd.assign(vol_gain=fd["vol_mae_naive"] - fd["vol_mae_log"])
        f2 = px.bar(fd, x="fold", y="vol_gain", color="model", barmode="group",
                    title="波动预测比简单外推好多少（> 0 更好）")
        c2.plotly_chart(f2, use_container_width=True)

    md = ev[ev["kind"] == "model_done"] if "kind" in ev else pd.DataFrame()
    if not md.empty:
        st.subheader("这次运行的成绩（样本外汇总）")
        cols = {"model": "模型", "period": "检验期", "n_weeks": "周数", "auc_up": "方向区分能力",
                "brier_skill": "概率比基准好多少", "vol_mae_log": "波动误差", "vol_mae_naive": "简单外推波动误差",
                "auc_crash": "大跌区分能力"}
        st.dataframe(md[[c for c in cols if c in md]].rename(columns=cols).set_index("模型").style.format(precision=3),
                     use_container_width=True)
        st.caption("各项含义见「模型成绩单 → 名词解释」。")

    msgs = ev[ev["kind"] == "message"] if "kind" in ev else pd.DataFrame()
    if not msgs.empty:
        with st.expander("运行日志", expanded=running):
            st.code("\n".join(msgs["text"].tolist()[-30:]), language=None)


live_view()
