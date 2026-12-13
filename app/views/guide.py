"""方法说明：当前逐根 K 线模型的做法与判定标准，直接显示 docs/CANDLES.md。"""

import streamlit as st

from qqqnn.config import ROOT

from . import common


def page() -> None:
    common.heading("方法说明", "在用模型怎么训练、怎么画线、怎么判定有没有用。v2 的方法论文已移到「模型归档」。")
    text = (ROOT / "docs" / "CANDLES.md").read_text(encoding="utf8")
    parts = text.split("\n## ")
    titles = {p.splitlines()[0].strip(): "\n".join(p.splitlines()[1:]) for p in parts[1:]}
    topic = st.selectbox("看哪一节", ["全文", *titles])
    st.markdown("\n## ".join(["", *parts[1:]]) if topic == "全文" else titles[topic])
