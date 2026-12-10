"""本周预测：扇面图 + 实际走势叠加。"""

import math

import pandas as pd
import streamlit as st
import ui

from qqqnn import live, pipeline
from qqqnn.data.sources import fetch_intraday, load_intraday

cfg = ui.setup("本周预测")
ui.weekly_panel(cfg)

weeks = live.list_weeks(cfg)
if not weeks:
    st.info("还没有预测存档。")
    st.stop()

labels = {str(m.date()): m for m in reversed(weeks)}
week = labels[st.selectbox("选择预测周", list(labels))]
w = live.load_week(cfg, week)
p, fan = w["prediction"], w["fan"]

ctx = pipeline.prediction_context(cfg, p)
c = st.columns(5)
c[0].metric("上涨概率", ui.pct(p["p_up"]), ui.rank_text(ctx.get("p_up")), delta_color="off", delta_arrow="off",
            help="多任务神经网络（5 个种子集成）的输出；下方是它在历史样本外预测中的位置")
c[1].metric("预测周波动率", ui.pct(p["vol"], 2), ui.rank_text(ctx.get("vol")), delta_color="off", delta_arrow="off",
            help="下一周日收益平方和的平方根")
c[2].metric("大跌（< -3%）概率", ui.pct(p["p_crash"]), ui.rank_text(ctx.get("p_crash")), delta_color="off", delta_arrow="off")
c[3].metric("模型分歧", f"±{p['p_up_std']:.1%}", help="5 个随机种子之间上涨概率的标准差，越大越不确定")
c[4].metric("扇面宽度系数 κ", f"{p['kappa']:.2f}", help="ACI 根据历史覆盖率自动校正，>1 表示放宽")

scenario = live.week_scenario(cfg, week, fan)
if scenario:
    s = scenario[scenario["main"]]
    label = "偏涨" if scenario["main"] == "up" else "偏跌"
    rec = pipeline.main_track_record(cfg)
    track = (f"历史上（{rec['period']}，{rec['n_weeks']} 周样本外）这样判断方向的命中率是 {rec['dir_hit']:.1%}，"
             f"而「永远猜涨」是 {rec['dir_hit_base']:.1%}。" if rec else "")
    st.success(f"**主情景：{label}（{s['prob']:.0%} 的模拟路径）**　周五收盘目标 **{s['final_median']:.2f}**"
               f"（{s['final_return']:+.2%}），大致区间 {s['final_q25']:.2f} – {s['final_q75']:.2f}")
    st.caption(("⚠️ 接近五五开，方向判断很弱。" if scenario["weak"] else "")
               + "主情景 = 把 2000 条模拟路径按周五收盘高于/低于上周收盘分成两组，取概率较高那组的中位走势；"
               "它让方向一目了然，但不增加准确率。" + track
               + ("（本周情景为补算：只用当时存档的预测参数重新模拟。）" if scenario.get("backfilled") else ""))

col_a, col_b = st.columns([1, 5])
if col_a.button("🔄 更新实际走势"):
    with st.spinner("下载最新 5 分钟数据…"):
        fetch_intraday(cfg, log=lambda s: None)
    st.rerun()
bars = load_intraday(cfg)
cov = live.intraday_coverage(fan, bars) if bars is not None else {"n": 0}
if cov["n"]:
    col_b.caption(
        f"已发生 {cov['n']} 根 5 分钟 K 线（截至 {cov['last_time']}）：落在 80% 带内 {cov['in80']:.0%}，"
        f"落在 50% 带内 {cov['in50']:.0%}；最新价 {cov['last_close']:.2f}，相对同时刻中位数 {cov['last_vs_median']:+.2%}"
    )
else:
    col_b.caption("这一周还没有实际 K 线。")

st.plotly_chart(ui.fan_figure(fan, bars, f"{p['week']} 这一周 · 5 分钟概率扇面（训练截止 {p['cutoff']} 收盘）",
                              scenario), use_container_width=True)

fomc_note = (f"FOMC 决议时刻（14:00–15:00）的波动按历史校准放大 {fan['fomc_multiplier']:.1f} 倍"
             f"（基于 {fan['fomc_events']} 次决议）。" if "fomc_multiplier" in fan else "")
if "cpi_multiplier" in fan:
    fomc_note += (f"CPI 发布日（美东 08:30，开盘前）的开盘跳空放大 {fan['cpi_multiplier']:.1f} 倍"
                  f"（近 5 年 {fan['cpi_events']} 次发布）。")
st.caption("粗线 = 主情景走势（绿涨红跌），同色浅带 = 主情景区间，点线 = 备选情景；"
           "浅蓝带 = 全部路径的 80% 区间，深蓝带 = 50% 区间，蓝虚线 = 全部路径中位数，细线 = 随机抽取的模拟路径，橙红线 = 实际走势。"
           "扇面越往后越宽，表示越远越不确定；每天开盘的台阶是隔夜跳空。" + fomc_note)
if p.get("latent"):
    lt = p["latent"]
    st.info(f"隐变量 z 修正：上涨概率 {p['raw']['p_up']:.1%} → {p['p_up']:.1%}，"
            f"波动率 {p['raw']['vol']:.2%} → {p['vol']:.2%}（z = {lt['z']}，基于 {lt['n_live_weeks']} 周实盘复盘）")

left, right = st.columns(2)
with left:
    st.subheader("与基准模型对比")
    df = pd.DataFrame(p["baselines"]).T
    df.columns = ["上涨概率", "大跌概率", "预测波动率"]
    st.dataframe(df.style.format("{:.2%}"), use_container_width=True)
    if w["review"]:
        r = w["review"]
        st.subheader("复盘")
        st.write(f"实际周收益 **{r['actual_return']:+.2%}**，实际波动 {r['actual_vol']:.2%}，"
                 f"{'✅ 落在' if r['in_weekly_80'] else '❌ 跑出'} 80% 区间；"
                 f"波动率对数误差 {r['log_vol_error']:+.2f}")
        if "scenario_hit" in r:
            st.write(f"主情景{'✅ 命中' if r['scenario_hit'] else '❌ 未命中'}方向，周五收盘"
                     f"{'落在' if r['in_scenario_band'] else '不在'}主情景区间内")
with right:
    st.subheader("预测时的特征快照")
    feats = pd.Series(p["features"], name="值").to_frame()
    st.dataframe(feats.style.format("{:.4f}"), use_container_width=True, height=380)

with st.expander("周收盘价分布"):
    fq = fan["final_close_quantiles"]
    st.write({f"{float(k):.0%} 分位": v for k, v in fq.items()})
    lo, hi = p["weekly_band80"]
    st.write(f"80% 区间（周收益）：{math.exp(lo) - 1:+.2%} ~ {math.exp(hi) - 1:+.2%}")
