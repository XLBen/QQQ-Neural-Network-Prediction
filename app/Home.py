"""前端首页：概览 + 每周按钮。启动：uv run qqq app"""

import math

import streamlit as st
import ui

from qqqnn import live, pipeline

cfg = ui.setup("QQQ 神经网络预测")

st.markdown(
    "每周五收盘后，用历史数据训练的神经网络预测 QQQ **下一周**的上涨概率、波动率和大跌概率，"
    "并生成一张 5 分钟级别的**概率扇面图**：越模糊的地方，代表模型越不确定。"
)

ui.weekly_panel(cfg)

weeks = live.list_weeks(cfg)
if weeks:
    w = live.load_week(cfg, weeks[-1])
    p = w["prediction"]
    st.subheader(f"最新预测：{p['week']} 这一周（训练截止 {p['cutoff']}）")
    ctx = pipeline.prediction_context(cfg, p)
    c = st.columns(4)
    c[0].metric("上涨概率", ui.pct(p["p_up"]), ui.rank_text(ctx.get("p_up")), delta_color="off", delta_arrow="off",
                help="历史上约 58% 的周是上涨的；下方是它在 2013–2023 历史样本外预测中的位置")
    c[1].metric("预测周波动率", ui.pct(p["vol"], 2), ui.rank_text(ctx.get("vol")), delta_color="off", delta_arrow="off")
    c[2].metric("大跌（< -3%）概率", ui.pct(p["p_crash"]), ui.rank_text(ctx.get("p_crash")), delta_color="off", delta_arrow="off")
    lo, hi = p["weekly_band80"]
    c[3].metric("80% 区间（周收益）", f"{math.exp(lo) - 1:+.1%} ~ {math.exp(hi) - 1:+.1%}")
    st.page_link("pages/1_本周预测.py", label="查看扇面图与实际走势 →", icon="📊")
else:
    st.info("还没有任何预测存档。点击上方按钮生成第一份预测。")

st.divider()
st.markdown(
    """
**页面导航**
- **本周预测**：虚化扇面图，叠加本周实际 5 分钟走势
- **训练过程**：实时损失曲线、滚动前推进度、每折评分
- **回测评分**：各模型与基准的对比、概率校准、扇面覆盖率
- **历史周记录**：每周预测与实际的对比
- **数据状态**：各数据序列的更新情况
- **逐周追踪**：2013–2023 一周一周回放：预测区间、目标价与实际收盘，命中率、特征闸门、活跃神经元
- **训练视频**：把逐周回放渲染成 MP4（横屏 16:9 / 竖屏 9:16），点按钮才渲染

> 研究和学习用途，不构成投资建议。
"""
)
