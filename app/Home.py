"""v2 只读工作台。通过 st.navigation 隔离旧 pages 下的启动入口。"""

import plotly.graph_objects as go
import streamlit as st

from qqqnn.config import ROOT
from qqqnn.v2 import service

st.set_page_config(page_title="价格路径研究 · v2", layout="wide")
state = service.status()
st.markdown(
    """<style>
.block-container{max-width:1180px;padding-top:3rem}
[data-testid="stMetric"]{background:#f1f7f5;border:1px solid #d5e5df;border-radius:14px;padding:16px;color:#123e3b}
[data-testid="stMetricValue"]{color:#10695b}
article{max-width:820px;margin:auto;line-height:1.95}
article .eq{background:#edf5f2;color:#153942;padding:16px;text-align:center;font:italic 19px Georgia;border-radius:10px}
article h2{border-top:1px solid #d4e0df;padding-top:24px;margin-top:26px}
article .eyebrow{color:#128476;letter-spacing:2px}
</style>""",
    unsafe_allow_html=True,
)


def title(label, headline):
    st.caption(f"{state['symbol']}　 /　 V2　 /　 {label}")
    st.title(headline)


def method(section):
    def jump():
        st.session_state["topic"] = section
        st.session_state["view"] = "方法论文"

    st.button("阅读方法论文 · " + section, on_click=jump)


def valid(category):
    rows = service.archive(category)
    for row in rows:
        if "error" in row:
            st.warning(row["error"])
    return [row for row in rows if "error" not in row]


def forecast():
    title("FORECAST", "价格路径工作台")
    st.caption("仅展示开发期影子预测。正式发布已锁定，历史实盘在预测存档中查看。")
    rows = valid("影子")
    pred = None
    if rows:
        pred = st.selectbox("选择预测", rows, format_func=lambda r: r["forecast_id"])
    c1, c2, c3 = st.columns(3)
    for col, key, label in [
        (c1, "p_up", "期末上涨"),
        (c2, "p_crash", "期末跌超 3%"),
        (c3, "grid_down", "网格触及 −3%"),
    ]:
        col.metric(label, f"{pred[key]:.1%}" if pred else "—")
    chart, side = st.columns([2.3, 1])
    with chart:
        with st.container(border=True):
            st.subheader("15 分钟价格扇面")
            if pred:
                st.caption(
                    f"{pred['cutoff']} → {pred['target_end']}　·　{pred['model_id']}　·　{pred['calibration']}"
                )
                bands = st.multiselect("逐点区间", ["80%", "50%"], default=["80%", "50%"])
                fig = go.Figure()
                for name, lo, hi, color in [("80%", 2, -3, "#d5e6f6"), ("50%", 5, -6, "#83c9b7")]:
                    if name in bands:
                        for j in [lo, hi]:
                            fig.add_scatter(
                                x=pred["times"],
                                y=pred["prices"][j],
                                mode="lines",
                                line_width=0,
                                fill="tonexty" if j == hi else None,
                                fillcolor=color,
                                name=name,
                                showlegend=j == hi,
                            )
                fig.add_scatter(
                    x=pred["times"], y=pred["prices"][10], name="中位数", line_color="#10675e"
                )
                fig.update_xaxes(type="category", nticks=6)
                st.plotly_chart(fig, width="stretch")
            else:
                st.info(
                    "尚无影子预测。"
                    + (
                        "模型尚未训练。"
                        if not state["bundles"]
                        else "已有模型包，等待独立预测任务。"
                    )
                )
            st.caption("逐点覆盖率与整条路径的覆盖率分开评价。")
            method("路径与校准")
    with side:
        with st.container(border=True):
            st.subheader("发布检查")
            st.write("模型包", state["bundles"])
            for key, exists in state["files"].items():
                st.caption(key + (" · 文件存在" if exists else " · 缺失"))
            st.caption("文件存在不代表数据完整。")
            st.write("保留集锁定于", state["holdout"])
            if pred:
                st.json(pred["meta"])


def report():
    title("VALIDATION", "验证报告")
    rows = valid("验证")
    scope = st.radio("口径", ["整周", "周中"], horizontal=True)
    view = service.report(rows, scope == "整周")
    if view["rows"]:
        st.dataframe(view["rows"], hide_index=True)
    else:
        st.info("当前口径暂无 v2 评分。未合并任何旧模型成绩。")
    for name, comparison in view["comparisons"].items():
        with st.expander(name + " · 同周配对"):
            st.json(comparison)
    st.caption("70 分是研究目标。样本不足或分母不稳定时不显示偏差分。")
    method("评价与检验")


def training():
    title("PIPELINE", "训练与数据")
    st.info(
        "训练锁已开启。此页面仅显示流程，不会提交任务。"
        if not state["training"]
        else "只读页面，训练须通过独立入口。"
    )
    for label, detail in [
        ("01　冻结快照", "逐日核对纽约交易网格、隔夜跳空及日线收盘。"),
        ("02　按目标周扩窗", "保留完整预热周，跨界标签在训练前排除。"),
        ("03　B1 → M1 / M2", "HAR 基准、样本外方差修正、可选曲线主成分。"),
        ("04　路径与校准", "历史连续块重采样，复盘完成后才更新尺度。"),
        ("05　独立审核", "仅输出开发影子记录，禁止自动切换和实盘发布。"),
    ]:
        with st.expander(label):
            st.write(detail)
    st.json(state)
    method("方差训练")


def archive():
    title("ARCHIVE", "预测存档")
    kind = st.radio("来源", ["实盘", "回填", "影子"], horizontal=True)
    rows = valid(kind)
    if not rows:
        st.info("该类别没有可展示记录。")
        return
    st.caption("旧版实盘与回填只读。回填不计入实盘表现。")
    choice = st.selectbox(
        "截止日",
        rows,
        format_func=lambda r: (
            str(r.get("cutoff", r.get("day", "—"))) + "　" + str(r.get("model_id", ""))
        ),
    )
    st.json(choice, expanded=False)
    method("限制与复现")


def paper():
    title("METHODS", "研究方法与参考文献")
    doc = (ROOT / "docs" / "QQQ-v2.html").read_text(encoding="utf8")
    body = doc.split('<article id="intro">', 1)[1].split("</article>", 1)[0]
    sections = [
        "全文",
        "数据与标签",
        "方差训练",
        "路径与校准",
        "评价与检验",
        "限制与复现",
        "参考文献",
    ]
    topic = st.session_state.get("topic", "全文")
    index = st.selectbox("阅读章节", sections, index=sections.index(topic))
    if index != "全文":
        blocks = body.split("<h2 id=")
        body = "<h2 id=" + blocks[sections.index(index)]
        if index != "参考文献":
            body += "<h2 id=" + blocks[-1]
    st.html("<article>" + body + "</article>")
    st.download_button("下载完整论文及离线原型", doc, "QQQ-v2.html", "text/html")


def workbench():
    pages = {
        "预测工作台": forecast,
        "验证报告": report,
        "训练流程": training,
        "预测存档": archive,
        "方法论文": paper,
    }
    with st.sidebar:
        st.header(state["symbol"] + "  /  V2")
        page = st.radio("研究工作台", list(pages), key="view")
        st.caption("只读模式 · 实盘发布锁定")
    pages[page]()


st.navigation([st.Page(workbench, title="价格路径研究", default=True)], position="hidden").run()
