"""模型成绩单：模型到底好不好。先给结论，图表与原始记录按主题分页。"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import ui

from qqqnn import pipeline
from qqqnn.validation.scorecard import calibration_table, strategy_returns

cfg = ui.setup("模型成绩单", "所有成绩都是「样本外」的：每一年都只用之前的数据训练，再去预测这一年，"
               "模型从没见过被评分的那些周。2024 年以后的数据锁起来留作最终检验。")
R = pipeline.report_data(cfg)
S = R["summary"]
if not S:
    st.info("还没有回测记录。运行 `uv run qqq backtest` 后再来看。")
    st.stop()
m = S["main"]

# —— 结论卡片 ——
c = st.columns(4)
gap = m["dir_hit"] - m["dir_hit_base"]
ui.card(c[0], "判断涨跌", "没有预测力" if abs(gap) <= 0.02 else ("比猜涨好" if gap > 0 else "不如猜涨"),
        f"命中 {m['dir_hit']:.1%}，「永远猜涨」{m['dir_hit_base']:.1%}", ui.GREY if abs(gap) <= 0.02 else
        (ui.GREEN if gap > 0 else ui.RED))
gain = 1 - m["vol_mae_log"] / m["vol_mae_naive"]
ui.card(c[1], "预测波动大小", "有用" if gain > 0.1 else ("略有用" if gain > 0 else "没用"),
        f"误差比简单外推小 {gain:.0%}", ui.GREEN if gain > 0.1 else ui.AMBER)
auc = m["auc_crash"]
ui.card(c[2], "预警大跌", "有一定作用" if auc >= 0.7 else ("较弱" if auc >= 0.6 else "没用"),
        f"区分能力 {auc:.2f}（0.5 = 瞎猜，1 = 完美）", ui.GREEN if auc >= 0.7 else ui.AMBER)
if R["aci"]:
    h = R["aci"][1]
    cov = 1 - h["miss"].mean()
    ui.card(c[3], "80% 区间可靠吗", "可靠" if abs(cov - 0.8) < 0.03 else "有偏差",
            f"实际覆盖 {cov:.1%}（理想 80%）", ui.GREEN if abs(cov - 0.8) < 0.03 else ui.AMBER)
st.caption(f"正式配置 = {m['model']}，检验期 {m['period']}。"
           + (f"每天一份预测，共 {int(m['n_days'])} 天参与评分；方向命中率只看其中 {int(m['n_weeks'])} 个"
              "「周五 → 下周五」（互不重叠，才能和「永远猜涨」公平比较）。" if "n_days" in m
              else f"共 {int(m['n_weeks'])} 周。"))

tabs = st.tabs(["📊 方向与概率", "📏 区间与波动", "🎯 方向攻关实验", "🧪 对照实验", "📋 全部实验记录", "📖 名词解释"])

# —— 方向与概率 ——
with tabs[0]:
    oofs = R["oofs"]
    c1, c2 = st.columns(2)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0.3, 0.8], y=[0.3, 0.8], mode="lines", name="理想（说多少就是多少）",
                             line=dict(dash="dot", color="gray")))
    for name, o in oofs.items():
        if name == "永远猜涨":
            continue
        t = calibration_table(o["p_up"], o["y_up"], bins=8)
        fig.add_trace(go.Scatter(x=t["pred"], y=t["actual"], mode="lines+markers", name=name))
    fig.update_layout(title="说「60% 会涨」的那些周，实际涨了多少？", xaxis_title="预测的上涨概率",
                      yaxis_title="实际上涨的比例", height=420, legend=dict(orientation="h", y=-0.2))
    c1.plotly_chart(fig, use_container_width=True)
    c1.caption("越贴近虚线越好。一条几乎水平的线说明：不管模型说多少，实际上涨比例都差不多——也就是方向没有预测力。")

    eq = []
    for name, o in oofs.items():
        if name == "永远猜涨":
            continue
        r = strategy_returns(o["p_up"], o["y_ret"], cfg["strategy"]["cost_bps"])
        eq.append(pd.DataFrame({"date": o.index, "净值": (1 + r).cumprod().to_numpy(), "方法": name}))
    any_o = next(iter(oofs.values()))
    eq.append(pd.DataFrame({"date": any_o.index, "净值": (1 + any_o["y_ret"]).cumprod().to_numpy(),
                            "方法": "一直持有"}))
    f2 = px.line(pd.concat(eq), x="date", y="净值", color="方法", title="如果按模型择时（看涨才持有，否则空仓）")
    f2.update_layout(height=420, legend=dict(orientation="h", y=-0.2), xaxis_title="")
    c2.plotly_chart(f2, use_container_width=True)
    c2.caption(f"只是检验用的简单策略，含交易成本。正式配置的夏普比率 {m['strat_sharpe']:.2f}，一直持有 {m['bh_sharpe']:.2f}；"
               f"最大回撤 {m['strat_maxdd']:.0%} 对 {m['bh_maxdd']:.0%}。差距不大，单凭这一点不能说明方向可预测。")

# —— 区间与波动 ——
with tabs[1]:
    if R["aci"]:
        run_name, h = R["aci"]
        k1, k2 = st.columns(2)
        k1.metric("不校正时 80% 区间的实际覆盖率", f"{1 - h['raw_miss'].mean():.1%}")
        k2.metric("自动校正后的实际覆盖率", f"{1 - h['miss'].mean():.1%}", "理想 80%", delta_color="off",
                  delta_arrow="off")
        f3 = go.Figure()
        f3.add_trace(go.Scatter(x=h.index, y=np.exp(h["hi"]) - 1, line=dict(width=0), showlegend=False))
        f3.add_trace(go.Scatter(x=h.index, y=np.exp(h["lo"]) - 1, fill="tonexty", line=dict(width=0),
                                fillcolor="rgba(76,120,168,0.3)", name="预测的 80% 区间"))
        f3.add_trace(go.Scatter(x=h.index, y=np.exp(h["actual"]) - 1, mode="markers", name="实际周涨跌",
                                marker=dict(size=4, color=np.where(h["miss"] > 0, "#E8574C", "#4C9BE8"))))
        f3.update_layout(title="每周的预测区间与实际涨跌（红点 = 跑出区间）", yaxis_tickformat=".0%", height=440)
        st.plotly_chart(f3, use_container_width=True)
        st.caption("区间宽窄每周根据之前跑出区间的频率自动调整（自适应校正，只用已经揭晓的结果）。"
                   f"数据来自最近一次每周训练（{run_name}）。")
    else:
        st.info("还没有区间校正的记录（每周训练后生成）。")

# —— 对照实验 ——
# —— 方向攻关实验 ——
with tabs[2]:
    study = pipeline.direction_study(cfg)
    if not study:
        st.info("还没有跑方向攻关实验（`uv run qqq direction --stage select`）。")
    else:
        champ = study["champion"]
        st.markdown(
            "目标：每周都判断涨跌，并且**打败「永远猜涨」**。为了不靠「试得多总有一个碰巧好看」，"
            "实验在开跑前就登记了 7 个候选和判定规则（见 DECISIONS.md），分三段检验：\n"
            "1. **挑选期 2013–2018**：选出命中率最高的一个（冠军）\n"
            "2. **确认期 2019–2023**：冠军要高于永远猜涨，且统计上显著（p < 0.05）\n"
            "3. **保留集 2024 起**：确认期通过才打开，只能打开一次")
        stages = [("select", "挑选期 2013–2018"), ("confirm", "确认期 2019–2023"), ("holdout", "保留集 2024 起")]
        c = st.columns(3)
        for col, (key, label) in zip(c, stages, strict=True):
            r = (study.get(key) or {}).get(champ)
            if key == "select":
                ui.card(col, label, f"{r['命中率']:.1%}", f"冠军 {champ}（{pipeline.DIR_NAMES[champ]}）；"
                        f"永远猜涨 {r['永远猜涨']:.1%}", ui.GREY)
            elif r is None:
                why = "确认期未通过，保留集不打开" if key == "holdout" and study.get("confirm_passed") is False \
                    else "还没跑"
                ui.card(col, label, "—", why, ui.GREY)
            else:
                ok = study.get(f"{key}_passed")
                ui.card(col, label, f"{r['命中率']:.1%}", f"永远猜涨 {r['永远猜涨']:.1%}，p = {r['p值']:.3f}",
                        ui.GREEN if ok else ui.RED, "通过" if ok else "未通过")
        for key, label in stages:
            if study.get(key):
                t = pd.DataFrame(study[key]).T
                t["比永远猜涨"] = t["命中率"].astype(float) - t["永远猜涨"].astype(float)
                st.markdown(f"**{label}：全部候选**" + ("（冠军在挑选期就已确定，这里只是公开其余候选的成绩）"
                                                    if key == "confirm" else ""))
                st.dataframe(t[["名称", "命中率", "永远猜涨", "比永远猜涨", "p值", "AUC", "判跌比例", "周数"]]
                             .style.format({"命中率": "{:.1%}", "永远猜涨": "{:.1%}", "比永远猜涨": "{:+.1%}",
                                            "p值": "{:.3f}", "AUC": "{:.3f}", "判跌比例": "{:.0%}", "周数": "{:.0f}"}),
                             use_container_width=True)
        st.caption("p 值：模型和永远猜涨只在「模型判跌」的那些周有区别；p 是「模型其实没本事，纯靠运气在这些周里猜对这么多」"
                   "的概率，越小越说明不是运气。判跌比例：模型有多少周判了跌。")

with tabs[3]:
    ab = R["ablation"]
    exp = R["experiments"]
    if ab and exp is not None:
        st.markdown("同一时间段上比较三种配置，看每加一样东西有没有帮助：\n"
                    "- **A**：市场、宏观、量价特征\n- **B**：A + 政策与日程（FOMC 周、CPI 周、政策不确定性）\n"
                    "- **C**：B + 隐变量 z（用最近几周的预测偏差修正波动和大跌预测）")
        t = exp[exp["run_id"] == ab["run"]].set_index("model")
        show = pd.DataFrame({"方向区分能力": t["auc_up"], "概率比基准好多少": t["brier_skill"],
                             "波动误差": t["vol_mae_log"], "简单外推的波动误差": t["vol_mae_naive"],
                             "大跌区分能力": t["auc_crash"]})
        st.dataframe(show.style.format("{:.3f}"), use_container_width=True)
        z = ab["z"]
        fz = go.Figure()
        for col, label in {"vol": "波动偏差记忆", "crash": "大跌偏差记忆", "up": "方向偏差记忆"}.items():
            if col in z:
                fz.add_trace(go.Scatter(x=z.index, y=z[col], mode="lines", name=label))
        fz.add_hline(y=0, line_dash="dot", line_color="gray")
        fz.update_layout(title="隐变量 z：> 0 表示模型最近低估了实际值，下周预测会往上修", height=400)
        st.plotly_chart(fz, use_container_width=True)
        if ab["params"] is not None:
            with st.expander("每年重新拟合的记忆长度 λ 与修正力度 β"):
                st.dataframe(ab["params"].style.format(precision=3), use_container_width=True)
    else:
        st.info("还没有对照实验。运行 `uv run qqq ablation`。")

# —— 全部实验记录 ——
with tabs[4]:
    exp = R["experiments"]
    if exp is not None:
        cols = {"time": "时间", "model": "模型", "period": "检验期", "n_weeks": "周数", "auc_up": "方向区分能力",
                "brier_skill": "概率比基准好多少", "vol_mae_log": "波动误差", "vol_mae_naive": "简单外推波动误差",
                "auc_crash": "大跌区分能力", "dir_hit": "方向命中率", "dir_hit_base": "永远猜涨命中率",
                "train_auc_up": "训练集方向区分能力", "notes": "说明"}
        e = exp[[c for c in cols if c in exp]].rename(columns=cols).iloc[::-1]
        e["时间"] = e["时间"].str[:16].str.replace("T", " ")
        st.dataframe(e, use_container_width=True, hide_index=True, height=520,
                     column_config={k: st.column_config.NumberColumn(format="%.3f") for k in
                                    ["方向区分能力", "概率比基准好多少", "波动误差", "简单外推波动误差", "大跌区分能力",
                                     "训练集方向区分能力"]}
                     | {k: st.column_config.NumberColumn(format="percent") for k in ["方向命中率", "永远猜涨命中率"]})
        st.caption("每一次改特征、改模型都会在这里留一条记录，失败的实验也保留（results/experiments.csv）。")

# —— 名词解释 ——
with tabs[5]:
    st.markdown(
        "- **样本外**：评分用的那些周，模型训练时完全没见过。只有样本外成绩才说明能不能预测未来。\n"
        "- **方向区分能力（AUC）**：随机挑一个上涨周和一个下跌周，模型给上涨周更高概率的比例。0.5 = 瞎猜，1 = 完美。\n"
        "- **方向命中率**：模型说偏涨/偏跌，实际对了的比例。要和「永远猜涨」比——QQQ 历史上约 59% 的周是涨的，"
        "所以命中 58% 并不说明有本事。\n"
        "- **概率比基准好多少（Brier 技能）**：上涨概率的准确度，和「永远报历史上涨频率」比。> 0 才算更好。\n"
        "- **波动误差**：预测波动和实际波动之比的对数误差，越小越好；对照的是「用最近 4 周的波动直接外推」。\n"
        "- **大跌区分能力**：同 AUC，只是判断「一周跌超 3%」。\n"
        "- **80% 区间覆盖率**：实际落在 80% 区间里的比例，理想是 80%；太高说明区间太宽，太低说明太窄。\n"
        "- **隐变量 z**：模型看不到的因素造成的系统性偏差，用最近几周的预测误差估计出来，再去修正下周的预测。")
