"""回测评分：评分卡、概率校准、ACI 扇面覆盖率、策略净值。"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import ui

from qqqnn.config import path
from qqqnn.tracking import list_runs
from qqqnn.validation.scorecard import calibration_table, strategy_returns

cfg = ui.setup("回测评分")

st.markdown("所有模型都用**同一套**滚动前推验证（2013–2023 年逐年测试，2024 年以后为锁定的保留集）。"
            "神经网络必须打赢下面这些基准，才算真的学到了东西。")

exp_file = path(cfg, "results") / "experiments.csv"
if exp_file.exists():
    exp = pd.read_csv(exp_file)
    st.subheader("实验记录（results/experiments.csv）")
    st.caption("auc_up：方向区分能力（0.5=随机）｜brier_skill：概率比「历史上涨频率」好多少（>0 更好）｜"
               "vol_mae_log：波动率预测误差（越小越好，对比 vol_mae_naive）｜sharpe/maxdd：简单择时策略 vs 一直持有")
    st.dataframe(exp.iloc[::-1], use_container_width=True, height=300)

runs = [r for r in list_runs(cfg) if list(r.glob("oof_*.parquet"))]
if not runs:
    st.stop()
run = runs[0]
st.subheader(f"最近一次回测的细节（{run.name}）")
oofs = {f.stem.removeprefix("oof_"): pd.read_parquet(f) for f in sorted(run.glob("oof_*.parquet"))}

c1, c2 = st.columns(2)
fig = go.Figure()
fig.add_trace(go.Scatter(x=[0.3, 0.8], y=[0.3, 0.8], mode="lines", name="完美校准", line=dict(dash="dot", color="gray")))
for name, o in oofs.items():
    if name == "always_up":
        continue
    t = calibration_table(o["p_up"], o["y_up"], bins=8)
    fig.add_trace(go.Scatter(x=t["pred"], y=t["actual"], mode="lines+markers", name=name))
fig.update_layout(title="上涨概率校准：预测概率 vs 实际上涨频率", xaxis_title="预测概率", yaxis_title="实际频率", height=420)
c1.plotly_chart(fig, use_container_width=True)

eq = []
for name, o in oofs.items():
    r = strategy_returns(o["p_up"], o["y_ret"], cfg["strategy"]["cost_bps"])
    eq.append(pd.DataFrame({"date": o.index, "净值": (1 + r).cumprod().to_numpy(), "模型": name}))
any_o = next(iter(oofs.values()))
eq.append(pd.DataFrame({"date": any_o.index, "净值": (1 + any_o["y_ret"]).cumprod().to_numpy(), "模型": "一直持有"}))
f2 = px.line(pd.concat(eq), x="date", y="净值", color="模型", title="简单择时策略净值（p_up>0.5 持有，否则空仓）")
f2.update_layout(height=420)
c2.plotly_chart(f2, use_container_width=True)

aci_file = run / "aci_history.parquet"
if aci_file.exists():
    h = pd.read_parquet(aci_file)
    st.subheader("扇面宽度的自我校正（ACI）")
    k1, k2 = st.columns(2)
    k1.metric("原始 80% 区间的实际覆盖率", f"{1 - h['raw_miss'].mean():.1%}")
    k2.metric("ACI 校正后的实际覆盖率", f"{1 - h['miss'].mean():.1%}")
    f3 = go.Figure()
    f3.add_trace(go.Scatter(x=h.index, y=np.exp(h["hi"]) - 1, line=dict(width=0), showlegend=False))
    f3.add_trace(go.Scatter(x=h.index, y=np.exp(h["lo"]) - 1, fill="tonexty", line=dict(width=0),
                            fillcolor="rgba(76,120,168,0.25)", name="ACI 区间"))
    f3.add_trace(go.Scatter(x=h.index, y=np.exp(h["actual"]) - 1, mode="markers", name="实际周收益",
                            marker=dict(size=4, color=np.where(h["miss"] > 0, "#E4572E", "#4C78A8"))))
    f3.update_layout(title="每周的预测区间与实际收益（橙红点 = 跑出区间）", yaxis_tickformat=".0%", height=420)
    st.plotly_chart(f3, use_container_width=True)
