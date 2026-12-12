"""模型里有什么：每一层有哪些神经元、各自在看什么、各占多少。数据来自最近一次训练写出的结构卡片。"""

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import ui

from qqqnn import pipeline

cfg = ui.setup("模型里有什么", "主模型每一层有哪些神经元、各自在看什么、对三个预测各占多少。"
               "数字来自最近一次正式训练（用全部历史、固定超参数）。")
card = pipeline.latest_model_card(cfg)
if not card:
    st.info("还没有结构记录。点「每周训练」，或运行 `uv run qqq model-card`（约 1 分钟）后再来看。")
    st.stop()
T = pipeline.model_card_tables(cfg, card)
inp, groups, neurons = T["inputs"], T["groups"], T["neurons"]
heads = card["heads"]
sizes, active = card["hidden_sizes"], card["active"]
CLOSED = cfg["ui"]["gate_closed"]  # 闸门低于这个值，视为「基本关掉」
n_closed = int((inp["闸门"] < CLOSED).sum()) if inp["闸门"].notna().all() else 0
har = card.get("har")

# —— 结论卡片 ——
c = st.columns(4)
ui.card(c[0], "输入层：特征", f"{len(inp)} 个", f"{len(inp) - n_closed} 个在用，{n_closed} 个闸门基本关掉")
for i, (s, a) in enumerate(zip(sizes, active, strict=True)):
    ui.card(c[1 + i], f"第 {i + 1} 隐藏层", f"{a:.0f} / {s}",
            f"训练后保留 {a / s:.0%}，其余被自动剪掉")
ui.card(c[3], "输出层", "3 个头", "上涨概率、大跌概率、波动"
        + (f"；最终波动 {har['blend_nn']:.0%} 来自网络、{1 - har['blend_nn']:.0%} 来自 HAR" if har else ""))
top = groups.index[0]
st.info(f"模型最依赖「{top}」类特征（占 {groups.loc[top, '综合']:.0%}）。单个特征里影响最大的是"
        f"「{inp.loc[0, '特征']}」（{inp.loc[0, '综合']:.0%}），其次是「{inp.loc[1, '特征']}」"
        f"和「{inp.loc[2, '特征']}」。")
st.caption(f"结构卡片来自 {card['run_id']}，训练数据 {card['train_start']} 至 {card['train_end']}，"
           f"{card['n_seeds']} 个随机种子的平均。")

tabs = st.tabs(["🧭 整体结构", "🔢 输入特征占比", "🧠 隐藏神经元", "📈 波动怎么合成", "📖 这些数怎么算的"])

# —— 整体结构：特征组 → 三个输出的桑基图 ——
with tabs[0]:
    gnames = list(groups.index)
    labels = [f"{g}（{groups.loc[g, '特征数']} 个特征）" for g in gnames] + [f"{h}" for h in heads]
    src, tgt, val = [], [], []
    for gi, g in enumerate(gnames):
        for hi, h in enumerate(heads):
            src.append(gi)
            tgt.append(len(gnames) + hi)
            val.append(float(groups.loc[g, h]))
    hidden_txt = " → ".join(f"{a:.0f}/{s}" for s, a in zip(sizes, active, strict=True))
    fig = go.Figure(go.Sankey(
        node=dict(label=labels, pad=18, thickness=16),
        link=dict(source=src, target=tgt, value=val,
                  hovertemplate="%{source.label} → %{target.label}：%{value:.0%}<extra></extra>")))
    fig.update_layout(title=f"每类特征对三个预测各贡献多少（中间经过隐藏层 {hidden_txt} 个神经元）", height=460)
    st.plotly_chart(fig, use_container_width=True)
    g = groups[[*heads, "综合", "特征数"]].copy()
    st.dataframe(g.style.format({**{h: "{:.0%}" for h in [*heads, "综合"]}}), use_container_width=True)
    st.caption("每一列加起来是 100%：比如「波动」一列说明，预测波动时各类特征各出了多少力。")

# —— 输入特征 ——
with tabs[1]:
    n = st.slider("显示前几个特征", 10, len(inp), 20)
    d = inp.head(n).iloc[::-1]
    fig = px.bar(d, x="综合", y="特征", color="组", orientation="h", hover_data={h: ":.1%" for h in heads},
                 labels={"综合": "平均影响占比"})
    fig.update_layout(height=max(380, 24 * n), xaxis_tickformat=".0%", legend=dict(orientation="h", y=-0.1),
                      yaxis={"categoryorder": "array", "categoryarray": list(d["特征"])})
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"「闸门」是网络自己学出的开关（0 = 关，1 = 全开）；低于 {CLOSED} 的特征基本被关掉了。"
               "「影响占比」是特征变动时，三个输出各跟着变多少。")
    show = inp[["特征", "组", "闸门", *heads, "综合", "说明"]]
    st.dataframe(show.style.format({"闸门": "{:.2f}", **{h: "{:.1%}" for h in [*heads, "综合"]}})
                 .bar(subset=["综合"], color="#3B6FD8", vmin=0), use_container_width=True, height=520)

# —— 隐藏神经元 ——
with tabs[2]:
    st.markdown("隐藏神经元没有现成的名字，它们是网络自己学出来的「组合指标」。下面列出每个神经元**主要看哪几个特征**，"
                "以及它多大比例的时间处于激活状态。")
    by_seed = card["active_by_seed"]
    st.caption("各随机种子剪枝后剩下的神经元数：" + "；".join(
        f"种子 {k + 1}：" + " → ".join(map(str, v)) for k, v in enumerate(by_seed)) + "。下表只展示第 1 个种子。")
    for li, layer in enumerate(neurons["层"].unique()):
        sub = neurons[neurons["层"] == layer].drop(columns="层").reset_index(drop=True)
        st.markdown(f"**{layer}**：{len(sub)} 个在用（共 {sizes[li]} 个）")
        fmt = {"激活率": "{:.0%}", **{c: "{:.0%}" for c in sub.columns if c.startswith("给")}}
        st.dataframe(sub.dropna(axis=1, how="all").style.format(fmt), use_container_width=True, hide_index=True)
    if "主要服务" in neurons:
        last = neurons.dropna(subset=["主要服务"])
        cnt = last["主要服务"].value_counts().reindex(heads, fill_value=0)
        st.caption("最后一层神经元的分工：" + "，".join(f"主要服务「{h}」的 {v} 个" for h, v in cnt.items())
                   + "。三个任务共用这些神经元，这就是「多任务」的意思。")

# —— 波动合成 ——
with tabs[3]:
    if not har:
        st.info("当前主模型的波动全部来自神经网络。")
    else:
        w = har["blend_nn"]
        st.markdown(f"最终的波动预测 = **{w:.0%} 神经网络** + **{1 - w:.0%} HAR 模型**（按对数取平均）。"
                    "HAR 是业内预测波动的标准方法：用最近 1 天、1 周、1 个月的实际波动加权，再加上 VIX。")
        h = T["har"]
        fig = px.pie(h, names="分量", values="占比", hole=0.5)
        fig.update_layout(height=340, title="HAR 部分：各分量占比")
        c1, c2 = st.columns([1, 1])
        c1.plotly_chart(fig, use_container_width=True)
        c2.dataframe(h.style.format({"系数": "{:.3f}", "占比": "{:.0%}"}), use_container_width=True, hide_index=True)
        c2.caption("系数是对标准化后的特征而言，可以直接比大小。周分量最大，和学术文献里的典型结果一致。")

with tabs[4]:
    st.markdown(f"""
- **输入层**：每个特征就是一个输入神经元（共 {len(inp)} 个）。每个特征先乘一个可学习的**闸门**（0–1），
  训练时对闸门加惩罚，没用的特征会被自动压到接近 0。
- **隐藏层**：{" → ".join(map(str, sizes))} 个神经元（ReLU 激活）。每个神经元乘一个可学习的缩放系数，训练后系数小于
  本层最大值 {card.get("prune_threshold") or 0:.0%} 的神经元被剪掉，所以实际在用的比设计的少。
- **输出层**：3 个头，分别输出上涨概率、大跌概率、对数波动。三个任务共用隐藏层。
- **影响占比**：把训练数据逐条喂给网络，计算「某个特征变动一点，输出跟着变多少」（梯度的绝对值），
  对所有样本取平均，再在每个输出内部归一化成 100%。特征都已标准化，所以可以直接比较。
- **主要看**：同样的方法，只是把「输出」换成某个隐藏神经元。
- **激活率**：这个神经元在多少比例的周里输出大于 0（ReLU 激活）。
- **集成**：正式模型同时训练 {card["n_seeds"]} 个随机种子再取平均；占比是 {card["n_seeds"]} 个的平均，
  但隐藏神经元的编号在不同种子间不对应，所以只展示第 1 个种子。
- 影响占比说明的是「模型怎么用这些特征」，不等于「这些特征真的有预测力」：方向的预测力几乎为零，
  方向那一列只是模型在噪声里的取舍。
""")
