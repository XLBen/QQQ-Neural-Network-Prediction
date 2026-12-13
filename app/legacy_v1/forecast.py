"""预测：每个交易日收盘后预测到本周最后一个交易日（周五收盘后预测下一整周）。先给结论，再看图，细节收在折叠栏里。"""

import pandas as pd
import streamlit as st
import ui

from qqqnn import live, pipeline
from qqqnn.data.sources import load_intraday

cfg = ui.setup(f"{ui.symbol()} 接下来怎么走")
ui.daily_panel(cfg)

days = live.list_days(cfg)
if not days:
    st.info("还没有任何预测。点击上方按钮生成第一份预测。")
    st.stop()


def _label(d: pd.Timestamp) -> str:
    t = pd.Timestamp(live.load_day(cfg, d)["prediction"]["target"])
    return f"{d:%m-%d}（{ui.WEEKDAY[d.weekday()]}）收盘后 → 预测到 {t:%m-%d}（{ui.WEEKDAY[t.weekday()]}）"


# —— 选择预测日（默认最新）——
labels = {_label(d): d for d in reversed(days)}
head_l, head_r = st.columns([3, 2])
day = labels[head_r.selectbox("查看", list(labels), label_visibility="collapsed")]
w = live.load_day(cfg, day)
p, fan, review = w["prediction"], w["fan"], w["review"]
scenario = fan.get("scenarios")
target = pd.Timestamp(p["target"])
ctx = pipeline.prediction_context(cfg, p)
summary = pipeline.scorecard_summary(cfg)
fq = fan["final_close_quantiles"]
S0 = fan["S0"]
tday = f"{ui.WEEKDAY[target.weekday()]}（{target:%m-%d}）"
span = "下一整周" if p["h"] >= 5 or target.to_period("W-FRI") != day.to_period("W-FRI") else f"本周剩下的 {p['h']} 个交易日"
head_l.caption(f"用 {p['cutoff']} 收盘前的数据，预测{span}，到{tday}收盘 · 起点收盘价 {S0:.2f}"
               f" · 模型每周重训一次（这次用的模型训练到 {p['model_cutoff']}）")

# —— 结论卡片 ——
c = st.columns(4)
if scenario:
    m = scenario["main"]
    prob = scenario[m]["prob"]
    ui.card(c[0], "方向", "偏涨" if m == "up" else "偏跌",
            f"{prob:.0%} 的模拟走势在{tday}收在起点之{'上' if m == 'up' else '下'}",
            ui.GREEN if m == "up" else ui.RED, tag=ui.lean(prob))
else:
    ui.card(c[0], "方向", f"上涨 {p['p_up']:.0%}", "上涨概率", tag=ui.lean(p["p_up"]))
same_h = "同样天数的历史预测"
vw, vc = ui.level(ctx.get("vol"))
ui.card(c[1], "波动", vw, f"预计到{tday}波动 {p['vol']:.2%}"
        + (f"，高于 {ctx['vol']:.0%} 的{same_h}" if "vol" in ctx else ""), vc)
cw, cc = ui.level(ctx.get("p_crash"))
ui.card(c[2], f"大跌风险（到{ui.WEEKDAY[target.weekday()]}跌超 3%）", cw, f"概率 {p['p_crash']:.0%}"
        + (f"，高于 {ctx['p_crash']:.0%} 的{same_h}" if "p_crash" in ctx else ""), cc)
lo, hi = fq["0.10"], fq["0.90"]
ui.card(c[3], f"{tday}收盘大概率在", f"{lo:.0f} – {hi:.0f}",
        f"80% 把握 · 相对起点 {lo / S0 - 1:+.1%} ~ {hi / S0 - 1:+.1%}")

# —— 一句话 ——
dir_note = ""
if summary and pd.notna(summary["main"].get("dir_hit")):
    mm = summary["main"]
    dir_note = (f"（过去 {int(mm['n_weeks'])} 个「周五 → 下周五」里模型判断方向的命中率 {mm['dir_hit']:.0%}，"
                f"「永远猜涨」是 {mm['dir_hit_base']:.0%}）")
lean = ui.lean(scenario[scenario["main"]]["prob"]) if scenario else ui.lean(p["p_up"])
risk = [x for x, q in (("波动", ctx.get("vol")), ("大跌风险", ctx.get("p_crash"))) if q is not None and q >= 0.7]
st.info(f"**一句话：** 方向上{lean}{dir_note}，不要靠它判断涨跌。"
        + (f"{'和'.join(risk)}明显高于平常，区间要看宽一些。" if risk else "波动和大跌风险都在正常范围。"))

# —— 有把握才出手 + 整周逐日（已过去的日子给实际涨跌，还没到的给预测）——
wk = live.week_view(cfg, day)
if p.get("call"):
    v = p["call"]["value"]
    cl, _ = st.columns([1, 2])
    ui.card(cl, "有把握吗", p["call"]["label"],
            f"上涨概率高于过去 75% 的周才算有把握看涨（阈值 {p['call']['hi']:.0%}）",
            ui.GREEN if v == 1 else (ui.RED if v == -1 else None))
hits = {x["day"]: x for x in (review or {}).get("path", [])}
cols = st.columns(len(wk["days"]))
for col, x in zip(cols, wk["days"], strict=True):
    d = pd.Timestamp(x["day"])
    name = f"{ui.WEEKDAY[d.weekday()]} {d:%m/%d}"
    if x["past"]:
        r = x["actual_return"]
        col.metric(name, "—" if r is None else f"{'↑' if r > 0 else '↓'}{abs(r):.1%}",
                   help="实际涨跌：这天收盘相对前一天收盘")
        col.caption("已过去 · 实际")
    elif x["p_up"] is None:
        col.metric(name, "—", help="这份存档没有逐日预测")
        col.caption("预测")
    else:
        res = hits.get(x["day"])
        mark = "" if res is None else (" ✅" if res["hit"] else " ❌")
        col.metric(name, f"{'↑' if x['p_up'] > 0.5 else '↓'}{x['p_up']:.0%}{mark}",
                   help="相对预测日收盘，这天收盘更高的概率")
        col.caption("预测 · 上涨概率")
st.caption("整周逐日：已过去的日子是实际涨跌，之后的日子是预测（相对预测日收盘更高的概率）。单日方向接近抛硬币，看个大概。")
pm = (review or {}).get("postmortem")
if pm:
    with st.expander("复盘：这次为什么出问题"):
        st.markdown(("方向判错。" if pm["direction_wrong"] else "") + ("收盘跑出了 80% 区间。" if pm["outside_band80"] else "")
                    + " 预测那天最反常的特征（相对训练数据的标准分）：")
        st.dataframe(pd.DataFrame(pm["unusual_features"]), hide_index=True)

# —— 已复盘 / 进行中 ——
bars = load_intraday(cfg)
if review:
    ok = review.get("direction_hit")
    msg = (f"**已复盘：** 到{tday}实际涨跌 {review['actual_return']:+.2%}，"
           + (f"方向判断{'✅ 对了' if ok else '❌ 错了'}，" if ok is not None else "")
           + f"收盘{'✅ 落在' if review['in_band80'] else '❌ 跑出了'} 80% 区间。")
    (st.success if review["in_band80"] else st.warning)(msg)
else:
    cov = live.intraday_coverage(fan, bars) if bars is not None else {"n": 0}
    if cov["n"]:
        lt = pd.Timestamp(cov["last_time"])
        st.markdown(f"**进行中：** 截至 {ui.WEEKDAY[lt.weekday()]} {lt:%H:%M}，最新价 **{cov['last_close']:.2f}**"
                    f"（相对起点 {cov['last_close'] / S0 - 1:+.2%}）；已走过的 {cov['n']} 根 5 分钟 K 线里"
                    f" {cov['in80']:.0%} 落在 80% 区间内。每天收盘后会出一份新预测，图上会多一条线。")
    else:
        st.markdown("**还没开盘。** 开盘后实际走势会叠加到图上；每天收盘后出一份新预测。")

# —— 图 ——
same = [d for d in live.same_target(cfg, day) if d < day]
earlier = [(f"{d:%m-%d}（{ui.WEEKDAY[d.weekday()]}）收盘后", live.load_day(cfg, d)["fan"]) for d in same]
bf = [(f"{d:%m-%d}（{ui.WEEKDAY[d.weekday()]}）收盘后", f) for d, f in live.backfill_same_target(cfg, p["target"])
      if d < day and not live.exists(cfg, d)]
c1, c2, c3 = st.columns(3)
detail = c1.toggle("显示更多细节（50% 区间、模拟路径、另一种可能）", value=False)
show_typ = c2.toggle("显示一条典型走法（示意，不是预测）", value=False)
n_old = len(earlier) + len(bf)
show_old = c3.toggle(f"显示这周之前的预测（{len(earlier)} 份当时做的" + (f" + {len(bf)} 份事后补算" if bf else "") + "）",
                     value=True, disabled=not n_old)
st.plotly_chart(ui.fan_figure(fan, bars, "", scenario, detail=detail, earlier=earlier if show_old else None,
                              typical=fan.get("typical") if show_typ else None,
                              start_label=f"{day:%m-%d} 收盘", week_times=wk["times"],
                              backfill=bf if show_old else None),
                use_container_width=True)

with st.expander("怎么读这张图"):
    st.markdown(
        "- **每天一份预测**：每个交易日收盘后，用当天为止的数据预测到本周最后一个交易日收盘；"
        "周五收盘后预测下一整周。模型本身每周重训一次（周五收盘后第一次预测时），一周内每天用同一个模型。\n"
        "- **粗线（绿涨红跌）= 预测走向**：把 2000 条模拟走势按终点收在起点之上/之下分成两组，取概率高的那一组的中间走势。\n"
        "- **蓝色带 = 80% 可能区间**：每个时刻价格有 80% 的可能落在带内。越往后越宽；每天开盘的台阶是隔夜跳空。\n"
        "- **黄线 = 这周之前几天的预测**：越早越淡。把每天的预测连起来，就能看到预测是怎么跟着市场一天天修正的。\n"
        "- **淡紫虚线 = 事后补算**：当时没跑流程的日子，事后按当时的规则补出来（模型只用上周五收盘前的数据训练，"
        "每天只用当天收盘前的数据）。不是当时真的做出的预测，不计入实盘成绩和复盘。\n"
        "- **橙红线 = 实际走势**：开盘后叠加上来，用来对照。图从本周一画起，灰色底是预测之前已经过去的日子（只有实际走势）。\n"
        "- **为什么预测线本身接近直线？** 它是很多条可能走势的平均。每天往哪边走数据里几乎预测不了（详见「方向攻关实验」），"
        "只有历史上验证过的规律会画进去：隔夜跳空平均略涨、周二周三略强等，幅度只有几个基点。\n"
        "- **典型走法（虚线，可选）**：从模拟路径里挑出终点和波动都最「居中」的一条，让你看到真实走势大概长什么样。"
        "它是随机的一条，**不是预测**。\n"
        "- 竖虚线标出 FOMC 决议（14:00）和 CPI 公布（08:30，开盘前），这些时刻的波动按历史放大。")

with st.expander("这份预测靠得住吗？"):
    if summary:
        mm = summary["main"]
        st.markdown(
            f"用 {mm['period']} 做样本外检验（模型训练时没见过这些日子；每天的预测都参与评分）：\n"
            f"- **方向**：只看 {int(mm['n_weeks'])} 个「周五 → 下周五」（互不重叠，才能和「永远猜涨」公平比较），"
            f"命中率 {mm['dir_hit']:.1%}，「永远猜涨」{mm['dir_hit_base']:.1%}。\n"
            f"- **波动**：误差比简单方法（用最近的波动直接外推）小 {1 - mm['vol_mae_log'] / mm['vol_mae_naive']:.0%} → 有用。\n"
            f"- **大跌预警**：区分能力 {mm['auc_crash']:.2f}（0.5 = 瞎猜，1 = 完美）→ 有一定作用。\n"
            "- **区间**：80% 区间根据之前的偏差自动校正宽窄，历史实际覆盖率接近 80%。")
    st.page_link("pages/report.py", label="看完整的模型成绩单 →", icon="🎯")

with st.expander("技术细节"):
    names = {"mlp": "神经网络（旧主模型）", "mlp_gated": "神经网络（带闸门）", "mlp_har": "神经网络 + HAR（主模型）", "always_up": "永远猜涨",
             "logistic": "逻辑回归", "gbm": "梯度提升树"}
    t1, t2, t3 = st.tabs(["模型输出", "和其他方法对比", "当时的特征"])
    with t1:
        k = st.columns(4)
        k[0].metric("上涨概率", ui.pct(p["p_up"]))
        k[1].metric("模型分歧", f"±{p['p_up_std']:.1%}", help="5 个独立训练的网络之间上涨概率的差异，越大越不确定")
        k[2].metric("区间放宽系数", f"{p['kappa']:.2f}", help="根据过去区间的实际覆盖率自动调整，>1 表示放宽")
        k[3].metric("模型", names.get(p.get("model"), p.get("model", "—")),
                    help=f"每周重训一次；这份预测用的模型训练截止 {p['model_cutoff']}")
        if p.get("latent"):
            lt = p["latent"]
            st.caption(f"隐变量 z 修正（用最近的预测偏差微调）：波动率 {p['raw']['vol']:.2%} → {p['vol']:.2%}，"
                       f"z = {lt['z']}")
        st.dataframe(pd.DataFrame({"目标日收盘价": fq.values(), "相对起点": [v / S0 - 1 for v in fq.values()]},
                                  index=[f"{float(q):.0%} 的可能低于" for q in fq]).style.format(
                                      {"目标日收盘价": "{:.2f}", "相对起点": "{:+.2%}"}), use_container_width=True)
    with t2:
        df = pd.DataFrame(p["baselines"]).T
        df.columns = ["上涨概率", "大跌概率", "预测波动率"]
        df.index = [names.get(i, i) for i in df.index]
        st.dataframe(df.style.format("{:.1%}"), use_container_width=True)
    with t3:
        ft = pipeline.feature_table(cfg, p["features"])
        st.dataframe(ft, use_container_width=True, height=420, hide_index=True,
                     column_config={"数值": st.column_config.NumberColumn(format="%.4f")})
        st.caption("预测时网络看到的输入（训练截止日收盘时已公开的数据）。")
