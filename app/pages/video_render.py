"""训练视频：把逐周训练回放渲染成 MP4（横屏 16:9 / 竖屏 9:16），按按钮才渲染。"""

import streamlit as st
import ui

from qqqnn import pipeline
from qqqnn.config import path
from qqqnn.viz import video

cfg = ui.setup("训练视频", "把「逐周回放」做成视频：横屏 16:9 适合 B 站/YouTube，竖屏 9:16 适合抖音/小红书。"
               "只有点「渲染视频」才会占用算力。")

st.markdown("视频内容：神经网络的**全部节点和连线**随每周新数据微调而变化（蓝正红负，越粗越重要；"
            "节点大小 = 训练自动调节的闸门；灰点 = 被剪掉的神经元），旁边同步显示这一周的预测区间、"
            "目标价和实际收盘，以及累计命中率。")

runs = pipeline.list_experiment_runs(cfg)
if not runs:
    st.info("还没有逐周训练实验。先运行：`uv run qqq weekly-exp --arm W1G`")
    st.stop()
labels = {f"{r['arm']} · {r['desc']}（{r['run_id'][4:6]}-{r['run_id'][6:8]} 运行）": r for r in runs}
keys = list(labels)
default = next((i for i, k in enumerate(keys) if labels[k]["arm"] == "W1G"), 0)  # 有闸门的组，节点大小会变化
run = labels[st.selectbox("选择实验", keys, index=default)]

c1, c2, c3 = st.columns([2, 2, 3])
fmt_label = c1.radio("画幅", ["两种都要", "横屏 16:9", "竖屏 9:16"], horizontal=False)
fmt = {"两种都要": "both", "横屏 16:9": "16x9", "竖屏 9:16": "9x16"}[fmt_label]
fpw = c2.slider("每周帧数", 1, 8, 3, help="越多越平滑、视频越长（30 帧/秒）")
weeks = run["weeks"]
c3.metric("预计时长", f"{(weeks * fpw + 120) / 30:.0f} 秒", f"{weeks} 周 × {fpw} 帧 + 片头片尾", delta_color="off", delta_arrow="off")

job = ui.running_job(cfg)
b1, b2 = st.columns([1, 1])
if b1.button("🖼 生成单帧预览", disabled=job is not None):
    lay = "9x16" if fmt == "9x16" else "16x9"
    with st.spinner("渲染预览帧…"):
        png = video.preview(run["dir"], path(cfg, "results") / "videos" / f"{run['run_id']}_preview_{lay}.png", lay)
    st.image(str(png), use_container_width=lay == "16x9", width=None if lay == "16x9" else 420)
if b2.button("🎬 渲染视频", type="primary", disabled=job is not None):
    ui.start_render(cfg, run["run_id"], fmt, fpw)
    st.toast("已在后台开始渲染")
    st.rerun()


@st.fragment(run_every=3)
def progress() -> None:
    j = ui.running_job(cfg)
    if j:
        st.session_state["render_running"] = True
        st.progress(float(j.get("progress", 0)), text=f"⏳ {j.get('stage', '')}：{j.get('progress', 0):.0%}")
    elif st.session_state.pop("render_running", False):
        st.rerun(scope="app")  # 渲染刚结束：刷新整页，显示新视频


progress()

vids = pipeline.list_videos(cfg, run["run_id"])
if vids:
    st.subheader("已渲染的视频")
    for v in vids:
        st.markdown(f"**{v.name}**　{v.stat().st_size / 1e6:.1f} MB")
        cols = st.columns([3, 1]) if "16x9" in v.name else st.columns([1, 2])
        cols[0].video(str(v))
        with open(v, "rb") as fh:
            cols[1].download_button("下载", fh, file_name=v.name, mime="video/mp4", key=v.name)
else:
    st.caption("这个实验还没有渲染过视频。")
