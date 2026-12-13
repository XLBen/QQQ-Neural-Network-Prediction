"""往期记录：每天的预测和实际结果。"""

import pandas as pd
import streamlit as st
import ui

from qqqnn import live

cfg = ui.setup("往期记录", "每个交易日收盘后做的预测都存档在这里（写入后不可修改），目标日收盘后自动复盘。")

t = live.live_table(cfg)
if t.empty:
    st.info("还没有预测存档。")
    st.stop()

done = t[t["reviewed"]]
fri = done[done["h"] >= 5]  # 「周五 → 下周五」的完整自然周，互不重叠
c = st.columns(4)
ui.card(c[0], "已复盘", f"{len(done)} 份", f"另有 {len(t) - len(done)} 份还没到目标日")
ui.card(c[1], "方向判断对的比例（全部）", ui.pct(done["direction_hit"].mean()) if len(done) else "—",
        "同一周每天的预测高度相关，份数少时没有参考意义")
ui.card(c[2], "方向对的比例（只看整周）", ui.pct(fri["direction_hit"].mean()) if len(fri) else "—",
        f"周五 → 下周五，共 {len(fri)} 周" + ("；少于 20 周时没有参考意义" if len(fri) < 20 else ""))
ui.card(c[3], "落在 80% 区间的比例", ui.pct(done["in_band80"].mean()) if len(done) else "—", "理想值 80%")
st.write("")

df = pd.DataFrame({
    "预测日": [f"{d:%Y-%m-%d}（{ui.WEEKDAY[d.weekday()]}）" for d in t["day"]],
    "目标日": [f"{d:%m-%d}（{ui.WEEKDAY[d.weekday()]}）" for d in t["target"]],
    "天数": t["h"].astype(int),
    "上涨概率": t["p_up"],
    "目标日 80% 区间": [f"{a:.0f} – {b:.0f}" for a, b in zip(t["final_q10"], t["final_q90"], strict=True)],
    "预测波动": t["vol"],
    "大跌概率": t["p_crash"],
    "实际涨跌": pd.to_numeric(t["actual_return"]),
    "方向": ["—" if pd.isna(h) else ("✅ 对" if h else "❌ 错") for h in t["direction_hit"]],
    "区间": ["—" if pd.isna(h) else ("✅ 在内" if h else "❌ 跑出") for h in t["in_band80"]],
}).iloc[::-1]
st.dataframe(df, use_container_width=True, hide_index=True,
             column_config={"上涨概率": st.column_config.NumberColumn(format="percent"),
                            "预测波动": st.column_config.NumberColumn(format="percent"),
                            "大跌概率": st.column_config.NumberColumn(format="percent"),
                            "实际涨跌": st.column_config.NumberColumn(format="percent")})
st.caption("实盘记录才刚开始。想看模型在 2013–2023 年每一周会怎么表现，见「逐周回放」。")
st.page_link("pages/replay.py", label="逐周回放 2013–2023 →", icon="⏯️")
