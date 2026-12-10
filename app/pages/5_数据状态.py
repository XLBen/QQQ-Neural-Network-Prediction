"""数据状态：本地缓存的各序列情况。"""

import pandas as pd
import streamlit as st
import ui

from qqqnn.config import path

cfg = ui.setup("数据状态")

rows = []
for f in sorted(path(cfg, "data_raw").glob("*/*.parquet")):
    df = pd.read_parquet(f)
    rows.append({"来源": f.parent.name, "名称": f.stem, "行数": len(df),
                 "起始": str(df.index.min())[:16], "最新": str(df.index.max())[:16]})
if not rows:
    st.info("还没有数据，请运行 `uv run qqq fetch` 或点击首页按钮。")
else:
    st.dataframe(pd.DataFrame(rows), use_container_width=True, height=600)
st.caption("日线来自 Yahoo，宏观数据来自 FRED，5 分钟数据目前来自 Yahoo（最近约 60 天，每次拉取会在本地累积）。"
           "Alpaca 密钥配置后会换成 2016 年以来的完整 5 分钟历史。")
