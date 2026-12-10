"""前端入口：分组导航。启动：uv run qqq app

「看预测」给每周使用的人；「研究」看模型到底好不好；「运行」是训练进度与数据维护。
"""

import streamlit as st
import ui

ui.init()

pg = st.navigation({
    "看预测": [
        st.Page("pages/forecast.py", title="预测", icon="📈", url_path="forecast", default=True),
        st.Page("pages/history.py", title="往期记录", icon="🗓️", url_path="history"),
    ],
    "研究": [
        st.Page("pages/report.py", title="模型成绩单", icon="🎯", url_path="report"),
        st.Page("pages/anatomy.py", title="模型里有什么", icon="🧠", url_path="anatomy"),
        st.Page("pages/replay.py", title="逐周回放", icon="⏯️", url_path="replay"),
        st.Page("pages/video_render.py", title="训练视频", icon="🎬", url_path="video"),
    ],
    "运行": [
        st.Page("pages/training.py", title="训练进度", icon="⚙️", url_path="training"),
        st.Page("pages/data_status.py", title="数据状态", icon="🗄️", url_path="data"),
    ],
})
pg.run()
