"""历史周记录：每周预测与实际的对比。"""

import pandas as pd
import streamlit as st
import ui

from qqqnn import live

cfg = ui.setup("历史周记录")

rows = []
for m in reversed(live.list_weeks(cfg)):
    w = live.load_week(cfg, m)
    p, r = w["prediction"], w["review"] or {}
    rows.append({
        "周": p["week"], "训练截止": p["cutoff"], "上涨概率": p["p_up"], "预测波动": p["vol"],
        "大跌概率": p["p_crash"], "实际收益": r.get("actual_return"), "实际波动": r.get("actual_vol"),
        "方向命中": None if not r else (p["p_up"] > 0.5) == r["actual_up"],
        "落在80%区间": r.get("in_weekly_80"), "状态": "已复盘" if r else "进行中",
    })
if not rows:
    st.info("还没有预测存档。")
    st.stop()
df = pd.DataFrame(rows)
done = df[df["状态"] == "已复盘"]
c = st.columns(3)
c[0].metric("已复盘周数", len(done))
c[1].metric("方向命中率", ui.pct(done["方向命中"].mean()) if len(done) else "—")
c[2].metric("80% 区间覆盖率", ui.pct(done["落在80%区间"].mean()) if len(done) else "—", help="目标 80%")
fmt = {k: "{:.1%}" for k in ["上涨概率", "大跌概率", "实际收益"]} | {k: "{:.2%}" for k in ["预测波动", "实际波动"]}
st.dataframe(df.style.format(fmt, na_rep="—"), use_container_width=True)
st.caption("每周的预测存档写入后不可修改（results/live/）。复盘在下一次按下「训练下一周」时自动完成。")
