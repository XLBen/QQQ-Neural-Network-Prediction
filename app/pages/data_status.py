"""数据状态：本地缓存的各数据序列是否最新。"""

import streamlit as st
import ui

from qqqnn import pipeline
from qqqnn.data.sources import fetch_all

cfg = ui.setup("数据状态", "训练和预测用到的全部数据都缓存在本地 data/raw/。每周训练时会自动先更新一次。")

df = pipeline.data_status(cfg)
if df.empty:
    st.info("还没有数据。点击下面的按钮下载。")
stale = df[df["状态"] != "✅ 最新"] if not df.empty else df
c = st.columns([1, 1, 2])
ui.card(c[0], "数据序列", f"{len(df)} 个", "日线、宏观、5 分钟 K 线")
ui.card(c[1], "需要更新", f"{len(stale)} 个", "宏观数据按月/按周公布，落后一个多月也正常",
        ui.GREEN if stale.empty else ui.AMBER)
with c[2]:
    st.write("")
    if st.button("⬇️ 现在更新全部数据", disabled=ui.running_job(cfg) is not None,
                 help="大约 1–3 分钟。训练「下一周」时也会自动更新"):
        with st.spinner("正在下载…"):
            fetch_all(cfg)
        st.rerun()

if not df.empty:
    only = st.toggle("只看需要更新的", value=False)
    st.dataframe(stale if only else df, use_container_width=True, hide_index=True, height=560)
st.caption("来源：日线行情来自 Yahoo；宏观数据来自 FRED（美联储圣路易斯分行）；5 分钟 K 线以 Alpaca 为主（2016 年起），"
           "Yahoo 补最近一段。FOMC、CPI、休市日历在 configs/events/，每年年底补充下一年。")
