"""v2 只读工作台。通过 st.navigation 隔离旧 pages 下的启动入口。"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from qqqnn.candles import service as candle_service
from qqqnn.config import ROOT, load_config
from qqqnn.data import calendar
from qqqnn.data.sources import load_intraday
from qqqnn.v2 import service
from qqqnn.viz import candles as candle_chart
from qqqnn.viz import weekly

st.set_page_config(page_title="价格路径研究 · v2", layout="wide")
state = service.status()
st.markdown(
    """<style>
.block-container{max-width:1180px;padding-top:3rem}
[data-testid="stMetric"]{background:#f1f7f5;border:1px solid #d5e5df;border-radius:14px;padding:16px;color:#123e3b}
[data-testid="stMetricLabel"] p{color:#34514e}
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


def choose_shadow():
    # Keep the selector lightweight: each forecast also contains 128 complete paths.
    cfg = service.config()
    paths = {
        f"{p.parent.name}-{p.stem}": p
        for p in sorted((service.results() / "v2/shadow").glob("*/*.json"), reverse=True)
        if p.parent.name < cfg["holdout"]
    }
    if not paths:
        return None
    key = st.selectbox("选择预测", list(paths))
    try:
        record = service.read(paths[key])
        service.guard(record["target_end"], cfg)
        if record["forecast_id"] != key:
            raise ValueError("预测标识与文件名不一致")
        if record.get("aci", {}).get("band") is not None:
            data = record["band_inputs"]
            radius = record["aci"]["band"] * np.array(data["width"])
            record["envelope"] = [
                (record["spot"] * np.exp(np.array(data["mid"]) + sign * radius)).tolist()
                for sign in (-1, 1)
            ]
        record["prices"] = (record["spot"] * np.exp(record["log_quantiles"])).tolist()
        return record
    except (ValueError, TypeError, OSError, KeyError, PermissionError, AttributeError):
        st.warning("此预测不可读或已锁定。")
        return None


def validation_rows():
    cfg = service.config()
    code, settings = service._version(), service.digest(cfg)
    rows = []
    for path in sorted((service.results() / "v2/scores").glob("*/*.json"), reverse=True):
        if path.parent.name >= cfg["holdout"]:
            continue
        try:
            record = service.read(path)
            service.guard(record["target_end"], cfg)
            if (
                record.get("scorer_version"),
                record.get("feature_hash"),
                record.get("config_hash"),
            ) != (4, code, settings):
                continue
            rows.append(record)
            rows.extend(record.get("references", []))
        except (ValueError, TypeError, OSError, KeyError, PermissionError, AttributeError):
            st.warning(f"{path.parent.name} {path.stem} 不可读或已锁定。")
    return rows


def week_label(cutoff: str) -> str:
    w = candle_service.week(cutoff)
    first = pd.Timestamp(cutoff) + pd.Timedelta(days=1)
    start = calendar.rule_trading_days()
    start = start[start >= first][0]
    return f"{start:%m/%d} – {pd.Timestamp(w['target_end']):%m/%d}"


def skill_note(name: str) -> None:
    """开发期成绩决定怎么提醒读者，没有成绩时一律按未验证处理。"""
    if name.startswith("kronos"):
        kronos_note(name)
        return
    path = ROOT / "reports" / "candles-metrics.json"
    if name != "candlenet" or not path.is_file():
        st.caption("这个模型没有开发期成绩。图中 K 线仅供研究，涨跌顺序不能当作信号。")
        return
    result = service.read(path)["candlenet"]
    good = [k for k, v in result["checks"].items() if v["passed"]]
    bad = [k for k, v in result["checks"].items() if not v["passed"]]
    st.info(
        f"2019–2023 共 {result['weeks']} 周检验：比对照更准的是 {'、'.join(good) or '无'}；"
        f"没有证据更准的是 {'、'.join(bad) or '无'}。"
        f"它在 {result['end_up']:.1%} 的周都画成周末收涨，实际收涨的周占 {result['end_up_real']:.1%}，所以涨跌方向不能当作信号。研究用途，不是交易建议。"
    )


def kronos_note(name: str) -> None:
    """Kronos 的公开权重见过 2019–2023，这段历史只能比较微调前后。"""
    path = ROOT / "reports" / "kronos-metrics.json"
    seen = "Kronos 的公开权重训练时用过 2024 年 6 月以前的行情，历史成绩不能证明它会预测，只看以后每周的实盘。"
    if not path.is_file():
        st.info(f"{seen}研究用途，不是交易建议。")
        return
    result = service.read(path)
    checks = result["tuned_vs_zero"]
    good = [k for k, v in checks.items() if v["passed"]]
    bad = [k for k, v in checks.items() if not v["passed"]]
    worse = [k for k, v in result["tuned" if name == "kronos_tuned" else "zero"]["checks"].items() if v["ci95"][1] < 0]
    simple = f"{'、'.join(worse)}明显不如最简单的对照（永远猜涨、画平线、20 日均值）。" if worse else ""
    side = "微调版" if name == "kronos_tuned" else "原版（未微调）"
    st.info(
        f"当前是{side}。2019–2023 共 {result['weeks']} 周，微调后比原版更准的是 {'、'.join(good) or '无'}；"
        f"没有证据更准的是 {'、'.join(bad) or '无'}。本版的{simple}{seen}研究用途，不是交易建议。"
    )


def candle_week() -> None:
    title("WEEKLY CANDLES", "本周走势 · 逐根预测与实际")
    available = candle_service.weeks()
    if not available:
        st.info("还没有逐根 K 线预测。先运行 qqq candle-predict，再回到此页。")
        legacy_range()
        return
    a, b, c = st.columns([2.2, 1.6, 1.4])
    cutoff = a.radio("目标周", available[:4], format_func=week_label, horizontal=True)
    records = candle_service.forecasts(cutoff)
    name = b.radio("模型", list(records), format_func=candle_service.NAMES.get, horizontal=True)
    layout = c.radio("排列", ["叠加", "上下对照"], horizontal=True)
    record = records[name]
    source = "盘前存档" if record["kind"] == "live" else "事后补算，只作展示，不计成绩"
    st.caption(
        f"{record['cutoff']} 收盘后预测 · {source} · 生成于美东 {record['created_at'].replace('T', ' ')} · "
        f"起点 ${record['spot']:.2f} · 共 {len(record['times'])} 根 15 分钟 K 线"
    )
    skill_note(name)
    try:
        result = candle_service.compare(record)
        actual, metrics = result["actual"], result["metrics"]
    except (ValueError, OSError, KeyError) as exc:
        st.warning(f"实际行情暂时无法对齐：{exc}")
        actual, metrics = pd.DataFrame(np.nan, index=pd.DatetimeIndex(record["times"]), columns=["Open", "High", "Low", "Close", "Volume"]), None
    frame = candle_chart.table(record, actual, 15)
    d, e = st.columns([3, 1])
    dates = list(dict.fromkeys(t[:10] for t in record["times"]))
    day = d.segmented_control("范围", ["五天", *dates], default="五天", format_func=lambda v: v if v == "五天" else v[5:])
    band = e.checkbox("显示走势范围", value=False, disabled="band80" not in record["candles"])
    fig = candle_chart.chart(frame, record, split=layout == "上下对照", band=band, day=None if day in (None, "五天") else day, dark=st.get_option("theme.base") == "dark")
    st.plotly_chart(fig, width="stretch", theme=None, config=dict(displaylogo=False))
    st.caption("蓝色为预测（空心涨、实心跌），绿涨红跌为实际。虚线是上周收盘价。鼠标停在 K 线上可看开高低收。")
    if metrics is None:
        st.info("这一周还没有已收盘的 K 线，开盘后刷新即可看到实际走势。")
    else:
        m = metrics
        boxes = st.columns(4)
        boxes[0].metric("涨跌颜色命中", f"{m['color']:.1%}", f"永远猜涨 {m['color_up']:.1%}", delta_color="off", delta_arrow="off")
        boxes[1].metric("收盘平均误差", f"{m['close']:.2%}", f"画平线 {m['close_flat']:.2%}", delta_color="off", delta_arrow="off")
        boxes[2].metric("振幅平均偏差", f"{np.expm1(m['range']):.0%}", f"近 20 日均值 {np.expm1(m['range_base']):.0%}", delta_color="off", delta_arrow="off")
        boxes[3].metric("成交量平均偏差", f"{np.expm1(m['volume']):.0%}", f"近 20 日均值 {np.expm1(m['volume_base']):.0%}", delta_color="off", delta_arrow="off")
        st.caption(f"已对照 {m['bars']} / {len(frame)} 根。每格下方是最简单的对照方法在同一批 K 线上的结果。")
    with st.expander("逐根数据"):
        st.dataframe(frame.round(2), width="stretch")
    with st.expander("旧版区间图"):
        legacy_range()


def legacy_range() -> None:
    now = pd.Timestamp.now(tz=calendar.NY).tz_localize(None)
    cutoff, grid = weekly.window(now)
    st.caption(f"{cutoff} 收盘 → {grid[0]:%Y-%m-%d} 至 {grid[-1]:%Y-%m-%d}　·　美东时间")
    try:
        p, q, source = weekly.weekly_archive(service.results(), now)
    except FileNotFoundError:
        st.info("缺少上周收盘时点的完整预测存档。可在左侧查看 v2 历史回放。")
        method("路径与校准")
        return
    except (ValueError, KeyError, IndexError, TypeError, OSError):
        st.warning("本周存档与交易时段或价格不匹配，已停止叠加。")
        return
    st.info(
        f"旧版 {p['model']} · {source} · 生成于 {p['created_at'].replace('T', ' ')}。"
        "仅供图形复盘，不计入 v2 成绩。"
    )
    try:
        bars = load_intraday(load_config())
        closes = pd.Series(dtype=float) if bars is None else bars["Close"]
        frame = weekly.align(q, closes, now)
    except (OSError, ValueError, KeyError, TypeError):
        st.warning("本地行情不可读，仅展示原始预测。")
        frame = weekly.align(q, pd.Series(dtype=float), now)
    unit, refresh = st.columns([4, 1])
    percent = (
        unit.radio(
            "纵轴",
            ["价格（美元）", "相对上周收盘涨跌幅"],
            horizontal=True,
            label_visibility="collapsed",
        )
        == "相对上周收盘涨跌幅"
    )
    refresh.button("刷新本地行情", help="重新读取已下载的 5 分钟行情")
    st.plotly_chart(weekly.chart(frame, p["S0"], percent), width="stretch", theme=None)
    st.caption(
        "橙线为实际走势，绿色虚线为预测中位数。阴影表示每个时点的预测区间。横轴仅含交易时段，每 5 分钟收盘取值。"
    )
    seen = frame.dropna(subset=["actual"])
    if seen.empty:
        st.info("本周暂无可对齐的已收盘行情。")
        return
    last = seen.iloc[-1]
    a, b, c, d = st.columns(4)
    a.metric("上周收盘", f"${p['S0']:.2f}")
    b.metric("同期预测中位数", f"${last['0.50']:.2f}")
    c.metric("实际价格", f"${last['actual']:.2f}")
    d.metric("实际 − 预测中位数", f"${last['actual'] - last['0.50']:+.2f}")
    st.caption(
        f"同一时点对照 · {seen.index[-1]:%m/%d %H:%M} 美东 · 已有 {len(seen)} / {len(frame)} 根。"
        "缺失或尚未收盘的行情留空，不外推。"
    )


def forecast():
    title("FORECAST", "价格路径工作台")
    st.caption("仅展示开发期影子预测。正式发布已锁定，历史实盘在预测存档中查看。")
    pred = choose_shadow()
    c1, c2, c3 = st.columns(3)
    for col, key, label in [
        (c1, "p_up", "期末上涨"),
        (c2, "p_crash", "期末跌超 3%"),
        (c3, "grid_down", "网格触及 −3%"),
    ]:
        col.metric(label, f"{pred[key]:.1%}" if pred else "—")
    if pred:
        st.warning(
            "方向信号停用。上涨占比仅描述历史模拟路径，不能作为涨跌判断。详情见「修复对照」。"
        )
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
                if "envelope" in pred and st.checkbox("显示同步包络", value=True):
                    for j, boundary in enumerate(pred["envelope"]):
                        fig.add_scatter(
                            x=pred["times"],
                            y=boundary,
                            line=dict(color="#ca8236", dash="dot"),
                            name="同步包络",
                            showlegend=j == 0,
                            mode="lines",
                        )
                path = (
                    service.results() / "v2/truth" / pred["cutoff"] / (pred["model_id"] + ".json")
                )
                if path.is_file():
                    try:
                        t = service.read(path)
                        if (
                            t["forecast_id"] != pred["forecast_id"]
                            or t["times"] != pred["times"]
                            or t["target_end"] != pred["target_end"]
                        ):
                            raise ValueError
                        actual = [
                            pred["spot"] * np.exp(r) if ok else None
                            for r, ok in zip(t["log_returns"], t["observed"], strict=True)
                        ]
                        if len(actual) != len(pred["times"]):
                            raise ValueError
                        fig.add_scatter(
                            x=pred["times"],
                            y=actual,
                            mode="lines",
                            name="实际收盘",
                            line_color="#ce431c",
                            connectgaps=False,
                        )
                    except (ValueError, KeyError, TypeError, OSError):
                        st.warning("实际行情不可读或与预测不匹配。")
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
                if pred.get("aci"):
                    st.caption("期末与同步包络分别反馈，样本不足时不显示包络。")
                    st.json(pred["aci"], expanded=False)
                if pred.get("evt"):
                    tail = pred["evt"]
                    st.markdown("**极端下跌 · 独立研究对照**")
                    st.write(tail["status"])
                    if tail["p_crash"] is not None:
                        st.metric("尾部跌超 3%", f"{tail['p_crash']:.2%}")
                    st.caption(f"已揭晓 {tail['n']} 周 · 超额 {tail['excess']} 周")
                    st.json(tail, expanded=False)
                st.json(pred["meta"], expanded=False)


def audit_view():
    title("MODEL AUDIT", "修复对照")
    st.caption("v2.3 固定开发期回放 · 2021–2023 · 2024 年起封存 · 非实时信号")
    path = ROOT / "reports" / "v23-metrics.json"
    if not path.exists():
        st.info("尚无修复对照报告。")
        return
    data = service.read(path)
    period = st.radio("目标年份", ["三年合计", *data["years"]], horizontal=True)
    result = data["combined"] if period == "三年合计" else data["years"][period]
    d = result["direction"]
    a, b, c = st.columns(3)
    a.metric("有效方向周", result["direction_weeks"])
    b.metric("下跌召回率", f"{d['down_recall']:.2%}")
    c.metric("平衡准确率", f"{d['balanced_accuracy']:.2%}")
    st.warning("方向与神经网络增益均未通过三年检验，保留研究用途。")
    st.write(
        f"未出方向的预热周数 {result['warmup_weeks']}。相对历史频率偏弱 {result['relative_weak_weeks']} 周。"
    )
    st.caption(
        f"方向 Brier 越低越好。候选 {d['brier']:.5f}，历史频率 {result['frequency_brier']:.5f}，原模型 {result['original']['brier']:.5f}。"
    )
    z = result["means"]
    st.subheader("同等校正下的路径对照")
    st.dataframe(
        [
            {
                "模型": label,
                "CRPS": z[k],
                "QLIKE": z[k + "_qlike"],
                "80% 逐点覆盖": f"{z[k + '_cover']:.2%}",
                "80% 期末覆盖": f"{z[k + '_end']:.2%}",
            }
            for k, label in [("raw", "原始 HAR"), ("har", "校正 HAR"), ("mix", "校正 HAR + M1")]
        ],
        hide_index=True,
    )
    lo, hi = result["network_gain"]["ci95"]
    st.caption(f"校正 HAR 减组合的 CRPS 差值，95% 区间 [{lo:.8f}, {hi:.8f}]。区间跨零时证据不足。")
    stats = result["tail"]
    st.write(
        f"共 {result['weeks']} 周，跌超 3% 有 {stats['crashes']} 周，极值估计可用 {stats['pot_weeks']} 周。"
    )
    st.caption("历史频率仅作对照，不替代缺失的极值估计。")
    with st.expander("查看统计明细"):
        st.json(result)


def report():
    title("VALIDATION", "验证报告")
    rows = validation_rows()
    scope = st.radio("口径", ["整周", "周中"], horizontal=True)
    years = sorted(
        {r["target_end"][:4] for r in rows if r["week_end"] == (scope == "整周")}, reverse=True
    )
    if years:
        year = st.selectbox("目标年份", [*years, "全部年份"])
        if year != "全部年份":
            rows = [r for r in rows if r["target_end"].startswith(year)]
        st.caption("按目标周结束日期筛选。本次实验以 2023 年为评估期，之前的记录用于预热。")
    view = service.report(rows, scope == "整周")
    if view["rows"]:
        pair = view["comparisons"].get("M1", {})
        if pair.get("weeks"):
            a, b, c = st.columns(3)
            a.metric("共同目标周", pair["weeks"])
            gain = pair.get("har_gain")
            b.metric("B1 − M1 · CRPS 差值", f"{gain:+.7f}" if gain is not None else "—")
            skill = pair.get("skill")
            c.metric("M1 路径分", f"{skill:.2f}" if skill is not None else "—")
            st.caption(
                "CRPS 越低越好，差值为正代表 M1 占优。路径分衡量相对基准的改善，不能解释为方向准确率。"
            )
        if scope == "整周" and year == "2023" and pair.get("weeks") == 52:
            st.warning("历史实验中 B1 和 M1 均有 52 周判涨，下跌召回率为零。方向功能未通过验收。")
            metrics = ROOT / "reports" / "v22-metrics.json"
            if metrics.is_file():
                with st.expander("v2.2 · 已归档的 2023 探索实验"):
                    record = service.read(metrics)
                    result = record["path_comparison"]
                    st.metric("候选路径分", f"{result['skill']:.2f}")
                    st.caption(
                        "固定历史报告，非本次实时重算。相对未校准 B1 的差异区间跨零。候选未发布。"
                    )
                    st.json(record, expanded=False)
        st.dataframe(view["rows"], hide_index=True)
    else:
        st.info("当前口径暂无 v2 评分。未合并任何旧模型成绩。")
    for name, comparison in view["comparisons"].items():
        with st.expander(name + " · 同周配对"):
            if comparison.get("warning"):
                st.warning(comparison["warning"])
            if "fieller" in comparison:
                st.write("Fieller 95% 集合", comparison["fieller"]["kind"])
                st.caption("区间端点 null 表示无穷。单侧 p 值为渐近估计，未用于自动发布。")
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
    st.subheader("Kaggle · 本地任务")
    jobs = service.notebooks()
    if not jobs:
        st.caption("尚无匹配当前代码与配置的 Notebook。")
    for item in jobs:
        with st.expander(f"{item['name']} · {item['count']} 个锚点"):
            st.caption("仅下载本地文件，请保持私有。恢复时需将上次保存的输出挂载到新会话。")
            st.download_button(
                "下载预检 Notebook",
                item["path"].read_bytes(),
                item["name"],
                "application/x-ipynb+json",
                key=item["path"].parent.name,
            )
            st.json(item["audit"], expanded=False)
    st.json(state)
    method("方差训练")


def archive():
    title("ARCHIVE", "预测存档")
    kind = st.radio("来源", ["实盘", "回填", "影子"], horizontal=True)
    if kind == "影子":
        record = choose_shadow()
        if record:
            st.json(record, expanded=False)
        return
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
        "本周走势": candle_week,
        "预测工作台": forecast,
        "验证报告": report,
        "修复对照": audit_view,
        "训练流程": training,
        "预测存档": archive,
        "方法论文": paper,
    }
    with st.sidebar:
        st.header(state["symbol"] + "  /  V2")
        if "weekly_landing" not in st.session_state:
            st.session_state["weekly_landing"] = True
            st.session_state["view"] = "本周走势"
        page = st.radio("研究工作台", list(pages), key="view")
        st.caption("只读模式 · 实盘发布锁定")
    pages[page]()


st.navigation([st.Page(workbench, title="价格路径研究", default=True)], position="hidden").run()
