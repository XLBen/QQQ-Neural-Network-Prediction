"""逐周回放：2013–2023 一周一周回放（逐周训练实验的结果）。"""

import plotly.graph_objects as go
import streamlit as st
import ui

from qqqnn import pipeline
from qqqnn.features.labels import label

cfg = ui.setup("逐周回放 2013–2023", "假装回到 2013 年，每周五只用当时已知的数据更新网络、预测下一周，下周五揭晓结果，"
               "一直走到 2023 年底。拖动滑块可以看任意一周。")

runs = pipeline.list_experiment_runs(cfg)
if not runs:
    st.info("还没有逐周训练实验。先运行：`uv run qqq weekly-exp --arm W1G`")
    st.stop()

labels = {f"{r['arm']} · {r['desc']}（{r['run_id'][4:6]}-{r['run_id'][6:8]} 运行）": r for r in runs}
keys = list(labels)
default = next((i for i, k in enumerate(keys) if labels[k]["arm"] == "W1G"), 0)
run = labels[st.selectbox("选择实验", keys, index=default,
                          help="W1G 是推荐看的一组；W2/W3 是检验「过拟合 + 加污染」训练法的对照实验")]
S = pipeline.experiment_summary(run["dir"])
t, meta = S["track"], S["meta"]


c = st.columns(5)
c[0].metric("回放周数", len(t))
c[1].metric("方向判断命中", ui.pct(t["hit"].mean()), f"永远猜涨 {(t['actual_ret'] > 0).mean():.1%}",
            delta_color="off", delta_arrow="off")
c[2].metric("80% 区间覆盖率", ui.pct(t["in_band"].mean()), "目标 80%", delta_color="off", delta_arrow="off")
c[3].metric("训练数据上的方向区分能力", f"{meta['train_auc_up']:.2f}", "0.5 = 瞎猜", delta_color="off",
            delta_arrow="off",
            help="网络在自己见过的数据上的表现。远高于没见过的数据（约 0.5）说明它在死记硬背，而不是学到规律")
if meta.get("noise_x") or meta.get("flip_p"):
    c[4].metric("污染强度", f"σ={meta['noise_x']}", f"标签翻转 {meta['flip_p']:.0%}", delta_color="off", delta_arrow="off")

# —— 选中某一周 ——
weeks = [str(d.date()) for d in t.index]
pick = st.select_slider("拖动选择一周（这一周周五收盘后做预测）", options=weeks, value=weeks[-1])
i = weeks.index(pick)
r = t.iloc[i]
win = t.iloc[max(0, i - 51):i + 1]

fig = go.Figure()
x_next = win["next_anchor"]
fig.add_trace(go.Scatter(x=x_next, y=win["hi_price"], mode="lines", line=dict(width=0), showlegend=False,
                         hoverinfo="skip"))
fig.add_trace(go.Scatter(x=x_next, y=win["lo_price"], mode="lines", line=dict(width=0), fill="tonexty",
                         fillcolor="rgba(76,155,232,0.22)", name="80% 预测区间"))
fig.add_trace(go.Scatter(x=list(win.index) + [win["next_anchor"].iloc[-1]],
                         y=list(win["S0"]) + [win["actual_close"].iloc[-1]], mode="lines+markers",
                         name="实际周收盘", line=dict(color="#F0A202", width=2), marker=dict(size=4)))
fig.add_trace(go.Scatter(x=x_next, y=win["target_price"], mode="markers", name="预测目标价（绿涨红跌）",
                         marker=dict(symbol="line-ew-open", size=12, line=dict(width=2),
                                     color=["#2CA02C" if m == "up" else "#E8574C" for m in win["main"]])))
fig.add_trace(go.Scatter(x=x_next, y=win["actual_close"], mode="markers", name="实际收盘（绿 = 方向对，红 = 错）",
                         marker=dict(size=8, color=["#2CA02C" if h else "#E8574C" for h in win["hit"]])))
fig.update_layout(title=f"截至 {pick} 的最近 52 周", height=460, hovermode="x unified",
                  legend=dict(orientation="h", y=-0.15), yaxis_title=f"{cfg['target']['symbol']} 价格")
st.plotly_chart(fig, use_container_width=True)

k = st.columns(4)
k[0].metric("这一周的预测方向", ("偏涨" if r["main"] == "up" else "偏跌") + f" {r['main_prob']:.0%}")
k[1].metric("目标价 / 实际收盘", f"{r['target_price']:.2f} / {r['actual_close']:.2f}",
            f"实际 {r['actual_ret']:+.2%}", delta_color="normal")
k[2].metric("80% 区间", f"{r['lo_price']:.2f} – {r['hi_price']:.2f}", "✅ 落在区间内" if r["in_band"] else "❌ 跑出区间",
            delta_color="off", delta_arrow="off")
k[3].metric("方向", "✅ 命中" if r["hit"] else "❌ 未命中", f"累计 {r['cum_hit']:.1%}", delta_color="off", delta_arrow="off")

left, right = st.columns(2)
with left:
    f2 = go.Figure()
    f2.add_trace(go.Scatter(x=t.index, y=t["cum_hit"], name="方向判断累计命中率"))
    f2.add_trace(go.Scatter(x=t.index, y=t["cum_hit_base"], name="永远猜涨", line=dict(dash="dot")))
    f2.add_trace(go.Scatter(x=t.index, y=t["cum_in_band"], name="80% 区间累计覆盖率"))
    f2.add_hline(y=0.8, line=dict(color="gray", dash="dot"))
    f2.add_vline(x=t.index[i], line=dict(color="#F0A202", width=1))
    f2.update_layout(title="累计命中率与覆盖率", height=380, yaxis_tickformat=".0%", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(f2, use_container_width=True)
with right:
    a = S["active"]
    f3 = go.Figure([go.Scatter(x=a.index, y=a[col], name=col) for col in a.columns])
    f3.update_layout(title="活跃神经元数（训练自动剪枝）", height=380, legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(f3, use_container_width=True)

imp = S["importance"].rename(columns=label)
monthly = imp.resample("QE").mean()
f4 = go.Figure(go.Heatmap(z=monthly.T.to_numpy(), x=monthly.index, y=list(monthly.columns),
                          colorscale="Viridis", colorbar=dict(title="")))
f4.update_layout(title=f"{S['importance_kind']}随时间的变化（按季度平均）", height=max(420, 18 * imp.shape[1]))
st.plotly_chart(f4, use_container_width=True)
st.caption("热力图越亮，表示网络在那段时间越依赖这个特征。闸门是训练自动调节的：没用的特征会被压向 0。")

with st.expander("逐周明细表"):
    show = t[["S0", "main", "main_prob", "target_price", "lo_price", "hi_price", "actual_close", "actual_ret",
              "hit", "in_band", "vol", "p_crash"]].copy()
    show["main"] = show["main"].map({"up": "偏涨", "down": "偏跌"})
    show.index = show.index.date
    show = show.rename(columns={"S0": "上周收盘", "main": "预测方向", "main_prob": "方向概率", "target_price": "目标价",
                                "lo_price": "区间下沿", "hi_price": "区间上沿", "actual_close": "实际收盘",
                                "actual_ret": "实际涨跌", "hit": "方向对", "in_band": "在区间内",
                                "vol": "预测波动", "p_crash": "大跌概率"})
    st.dataframe(show.iloc[::-1].style.format({c: "{:.2f}" for c in ["上周收盘", "目标价", "区间下沿", "区间上沿", "实际收盘"]}
                                               | {c: "{:.1%}" for c in ["方向概率", "实际涨跌", "大跌概率"]}
                                               | {"预测波动": "{:.2%}"}),
                 use_container_width=True, height=360)
