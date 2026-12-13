"""前端入口：只做导航。页面在 app/views/，在用与归档的模型由 configs/catalog.yaml 决定。"""

import streamlit as st
from views import archive, guide, scores, week

from qqqnn.config import load_config

symbol = load_config()["target"]["symbol"]
st.set_page_config(page_title=f"{symbol} 逐根 K 线预测", page_icon=":material/candlestick_chart:", layout="wide")
st.navigation(
    {
        f"{symbol} 预测": [
            st.Page(week.page, title="本周走势", icon=":material/candlestick_chart:", url_path="week", default=True),
            st.Page(scores.page, title="模型成绩", icon=":material/leaderboard:", url_path="scores"),
        ],
        "资料": [
            st.Page(guide.page, title="方法说明", icon=":material/menu_book:", url_path="guide"),
            st.Page(archive.page, title="模型归档", icon=":material/inventory_2:", url_path="archive"),
        ],
    }
).run()
