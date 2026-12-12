"""复盘分析：预测出了问题时，拆开看是在什么情况下错的、错的时候哪些特征最反常。

- backtest_postmortem：一次回测的样本外预测（互不重叠的整周）按年份、VIX 高/中/低、FOMC 周、
  是否出手拆开命中率，并比较「判错的周」与「判对的周」特征的标准化均值差。写成 Markdown。
- live_postmortem：一份实盘预测复盘时，方向错了或实际收盘落在扇面外，就记下当时的市场状态和
  预测日最反常的特征（相对正式模型训练集的 z 分数）。
- drift_alarm：最近 N 份已复盘的周五预测，方向命中率是否低于同期永远猜涨。

这里只做描述性统计，不训练、不调参；结论用来决定下一步试什么，不能直接改模型（铁律 5、6）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qqqnn.features.labels import label


def _weekly(oof: pd.DataFrame, Y: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = Y.loc[oof.index]
    wk = (y["week_end"] == 1).to_numpy() if "week_end" in y else np.ones(len(y), dtype=bool)
    return oof[wk], y[wk]


def _hit_table(o: pd.DataFrame, y: pd.DataFrame, key: pd.Series) -> pd.DataFrame:
    up = y["y_up"].astype(bool)
    call = o["call"] if "call" in o else pd.Series(0.0, index=o.index)
    df = pd.DataFrame({"key": key.to_numpy(), "hit": ((o["p_up"] > 0.5) == up).to_numpy(),
                       "base": up.to_numpy(), "made": (call != 0).to_numpy(),
                       "right": (((call == 1) & up) | ((call == -1) & ~up)).to_numpy()})
    g = df.groupby("key", observed=True)
    out = pd.DataFrame({"周数": g.size(), "模型命中": g["hit"].mean(), "永远猜涨": g["base"].mean(),
                        "出手比例": g["made"].mean(),
                        "出手命中": g.apply(lambda d: d.loc[d["made"], "right"].mean() if d["made"].any() else np.nan,
                                        include_groups=False)})
    return out


def _fmt(df: pd.DataFrame) -> str:
    d = df.copy()
    for c in d.columns:
        if c != "周数":
            d[c] = d[c].map(lambda v: "—" if pd.isna(v) else f"{v:.1%}")
    head = "| | " + " | ".join(d.columns) + " |"
    sep = "|---" * (len(d.columns) + 1) + "|"
    body = ["| " + str(i) + " | " + " | ".join(str(v) for v in r) + " |" for i, r in zip(d.index, d.to_numpy(), strict=True)]
    return "\n".join([head, sep, *body])


def backtest_postmortem(oof: pd.DataFrame, Y: pd.DataFrame, X: pd.DataFrame, title: str) -> str:
    o, y = _weekly(oof, Y)
    x = X.reindex(o.index)
    parts = [f"# 复盘：{title}", "",
             f"互不重叠的整周 {len(o)} 个（{o.index[0].date()} – {o.index[-1].date()}）。"
             "「模型命中」= p_up > 0.5 判涨；「出手命中」只算有把握的周。", ""]
    parts += ["## 按年份", _fmt(_hit_table(o, y, pd.Series(o.index.year, index=o.index))), ""]
    if "vix_log" in x:
        v = x["vix_log"]
        q = pd.qcut(v.rank(method="first"), 3, labels=["VIX 低", "VIX 中", "VIX 高"])
        parts += ["## 按市场恐慌程度（VIX 三等分）", _fmt(_hit_table(o, y, q)), ""]
    if "fomc_next_week" in x:
        k = x["fomc_next_week"].fillna(0).map({1.0: "下周有 FOMC", 0.0: "下周无 FOMC"}).fillna("下周无 FOMC")
        parts += ["## FOMC 周与普通周", _fmt(_hit_table(o, y, k)), ""]
    if "call" in o:
        k = o["call"].map({1.0: "有把握看涨", -1.0: "有把握看跌", 0.0: "不确定"})
        parts += ["## 出手与否", _fmt(_hit_table(o, y, k)), ""]
    # 判错的周里哪些特征最反常（标准化均值差，正 = 判错时更高）
    wrong = ((o["p_up"] > 0.5) != y["y_up"].astype(bool)).to_numpy()
    z = (x - x.mean()) / x.std().replace(0, np.nan)
    diff = (z[wrong].mean() - z[~wrong].mean()).dropna()
    top = diff.reindex(diff.abs().sort_values(ascending=False).index[:10])
    parts += ["## 判错的周与判对的周，差别最大的特征", "",
              "| 特征 | 标准化均值差（判错 − 判对） |", "|---|---|"]
    parts += [f"| {label(n)}（{n}） | {v:+.2f} |" for n, v in top.items()]
    parts += ["", "注：以上只是描述性统计，用来决定下一步试什么；改模型仍要走回测与登记流程。"]
    return "\n".join(parts) + "\n"


def live_postmortem(pred: dict, review: dict) -> dict | None:
    """实盘复盘：方向错了或收盘落在 80% 区间外时，记下预测日最反常的特征（相对正式模型训练集的 z 分数，
    预测时已存进 prediction.json 的 feature_z）。没出问题返回 None。"""
    wrong = not review["direction_hit"]
    outside = not review["in_band80"]
    if not (wrong or outside):
        return None
    z = pd.Series(pred.get("feature_z") or {}, dtype=float).dropna()
    top = z.reindex(z.abs().sort_values(ascending=False).index[:8])
    return {"direction_wrong": bool(wrong), "outside_band80": bool(outside), "p_up": pred["p_up"],
            "call": pred.get("call"), "actual_return": review["actual_return"],
            "unusual_features": [{"feature": n, "label": label(n), "z": round(float(v), 2)} for n, v in top.items()]}


def drift_alarm(rows: list[dict], window: int) -> dict:
    """rows：按时间排序的已复盘整周预测 [{p_up, actual_return}]。最近 window 份的命中率 < 同期上涨比例 → 报警。"""
    r = [x for x in rows if x.get("actual_return") is not None][-window:]
    if len(r) < window:
        return {"alarm": False, "n": len(r)}
    hit = float(np.mean([(x["p_up"] > 0.5) == (x["actual_return"] > 0) for x in r]))
    base = float(np.mean([x["actual_return"] > 0 for x in r]))
    return {"alarm": hit < base, "n": len(r), "hit": hit, "base": base}
