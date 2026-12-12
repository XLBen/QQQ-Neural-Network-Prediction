"""自动挖因子：用「只看过去」的算子把面板里的原始序列组合成候选因子，只在挖掘期里筛选。

流程（`uv run qqq mine`）：
1. 生成候选：每个序列 × 每个算子 × 每个窗口（见 OPS），以及各资产相对目标资产的强弱。
2. 计算候选在日度面板上的取值（全部是 rolling / shift(正数)，与手写特征同样受防泄漏测试约束）。
3. 只取挖掘期（标签在 configs/base.yaml 的 mining.end 之前结束）里互不重叠的「周五 → 下周五」样本，
   算每个候选与下周收益的秩相关（IC）、逐年同号比例、Benjamini–Hochberg 多重检验。
4. 逐年同号比例达标的候选按 |t| 排序，依次挑选与已启用特征、已选因子相关系数都低于阈值的，最多 top_k 个。
5. 入选因子的「定义」（算子、序列、窗口，不是拟合值）写入 configs/mined_features.yaml；
   导入本模块时把它们注册成普通特征（名称 mined_*），组名 mined，由网络的输入闸门决定开关。

挖掘期之后的数据（确认期、保留集）不参与任何筛选；确认期成绩因此是因子的样本外检验。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import yaml

from qqqnn.config import ROOT
from qqqnn.features.registry import FEATURES, Panel, feature, log_ret

MINED_FILE = ROOT / "configs" / "mined_features.yaml"


@dataclass(frozen=True)
class Spec:
    op: str
    a: str
    k: int
    b: str = ""

    @property
    def name(self) -> str:
        clean = lambda s: s.replace("^", "").replace("=", "").replace("-", "").replace(".", "").replace(":", "_")  # noqa: E731
        return f"mined_{self.op}_{clean(self.a)}" + (f"_vs_{clean(self.b)}" if self.b else "") + f"_{self.k}"

    @property
    def deps(self) -> list[str]:
        return [self.a] + ([self.b] if self.b else [])

    def describe(self) -> str:
        return {"ret": f"{self.a} 过去 {self.k} 日对数收益",
                "dev": f"{self.a} 偏离 {self.k} 日均线",
                "updays": f"{self.a} 过去 {self.k} 日上涨天数占比",
                "volr": f"{self.a} 5 日波动 / {self.k} 日波动",
                "chg": f"{self.a} 过去 {self.k} 日变化",
                "z": f"{self.a} 相对过去 {self.k} 日的 z 分数",
                "spread": f"{self.a} 相对 {self.b} 的 {self.k} 日超额收益"}[self.op]


def compute(spec: Spec, p: Panel) -> pd.Series:
    """候选因子的日度取值。只用 rolling / shift(正数)。"""
    a, k = p[spec.a], spec.k
    if spec.op == "ret":
        return log_ret(a, k)
    if spec.op == "dev":
        return np.log(a / a.rolling(k, min_periods=k // 2).mean())
    if spec.op == "updays":
        r = a.pct_change()
        return (r > 0).astype(float).where(r.notna()).rolling(k, min_periods=k // 2).mean()
    if spec.op == "volr":
        r = np.log(a / a.shift(1))
        return r.rolling(5, min_periods=4).std() / r.rolling(k, min_periods=k // 2).std()
    if spec.op == "chg":
        return a - a.shift(k)
    if spec.op == "z":
        m = a.rolling(k, min_periods=k // 2).mean()
        sd = a.rolling(k, min_periods=k // 2).std()
        return (a - m) / sd
    if spec.op == "spread":
        return log_ret(a, k) - log_ret(p[spec.b], k)
    raise ValueError(spec.op)


# 「价格类」序列用收益/均线/上涨天数/波动比；「水平类」（波动率指数、利率、宏观）用变化与 z 分数
PRICE_OPS = [("ret", (5, 10, 20, 60)), ("dev", (10, 20, 50, 200)), ("updays", (10, 20)), ("volr", (60,))]
LEVEL_OPS = [("chg", (5, 20)), ("z", (60, 252)), ("dev", (20,))]
SPREAD_K = (5, 20, 60)
LEVEL_PREFIX = ("^VIX", "^VVIX", "^SKEW", "^MOVE")


def candidates(cfg: dict, panel: Panel) -> list[Spec]:
    """全部候选。目标资产自身用 TARGET（多资产联合训练时会按各资产分别计算）。"""
    sym = cfg["target"]["symbol"]
    prices, levels = ["TARGET"], []
    for t in cfg["data"]["yahoo_daily"]:
        if t == sym or t not in panel:
            continue
        (levels if t.startswith(LEVEL_PREFIX) else prices).append(t)
    for src in ("fred", "defillama"):
        levels += [s for s in cfg["data"].get(src, {}) if s in panel]
    out = []
    for s in prices:
        out += [Spec(op, s, k) for op, ks in PRICE_OPS for k in ks]
    for s in levels:
        out += [Spec(op, s, k) for op, ks in LEVEL_OPS for k in ks]
    for s in prices[1:]:
        out += [Spec("spread", s, k, "TARGET") for k in SPREAD_K]
    return out


def _bh(pvals: np.ndarray, q: float) -> np.ndarray:
    """Benjamini–Hochberg：返回每个假设是否在 FDR q 下拒绝原假设。"""
    n = len(pvals)
    order = np.argsort(pvals)
    passed = pvals[order] <= q * np.arange(1, n + 1) / n
    k = np.flatnonzero(passed).max() + 1 if passed.any() else 0
    out = np.zeros(n, dtype=bool)
    out[order[:k]] = True
    return out


def screen(cfg: dict, panel: Panel, Y: pd.DataFrame, existing: pd.DataFrame, log=print) -> dict:
    """在挖掘期筛选候选。Y 是目标资产的日度标签（含 week_end）；existing 是已启用特征的日度取值。"""
    from scipy.stats import spearmanr

    m = cfg["mining"]
    end = pd.Timestamp(m["end"])
    wk = Y[(Y["week_end"] == 1) & (Y["next_anchor"] < end) & (Y.index >= pd.Timestamp(cfg["sample_start"]))]
    years = wk.index.year
    specs = candidates(cfg, panel)
    log(f"候选因子 {len(specs)} 个；挖掘期 {wk.index[0].date()} – {wk['next_anchor'].iloc[-1].date()}，"
        f"{len(wk)} 个互不重叠的整周")
    rows, values = [], {}
    for s in specs:
        v = compute(s, panel).replace([np.inf, -np.inf], np.nan)
        x = v.reindex(wk.index)
        ok = x.notna()
        if ok.mean() < m["min_coverage"]:
            continue
        ic, pv = spearmanr(x[ok], wk.loc[ok, "y_ret"])
        if not np.isfinite(ic):
            continue
        by_year = pd.Series([spearmanr(x[ok & (years == y)], wk.loc[ok & (years == y), "y_ret"])[0]
                             for y in sorted(set(years[ok]))])
        same = float((np.sign(by_year.dropna()) == np.sign(ic)).mean())
        n = int(ok.sum())
        rows.append({"name": s.name, **asdict(s), "ic": float(ic), "p": float(pv), "n": n,
                     "t": float(ic * np.sqrt(max(n - 2, 1) / max(1 - ic**2, 1e-9))), "same_sign": same})
        values[s.name] = v
    res = pd.DataFrame(rows)
    res["bh"] = _bh(res["p"].to_numpy(), m["fdr_q"])
    res = res.sort_values("t", key=np.abs, ascending=False).reset_index(drop=True)
    log(f"有效候选 {len(res)} 个；通过 BH（q={m['fdr_q']}）{int(res['bh'].sum())} 个；"
        f"逐年同号 ≥ {m['min_same_sign']:.0%} 的 {int((res['same_sign'] >= m['min_same_sign']).sum())} 个")
    # 相关性去重：只在挖掘期的日度取值上算
    ex = existing[existing.index < end]
    chosen: list[str] = []
    for _, r in res[res["same_sign"] >= m["min_same_sign"]].iterrows():
        if len(chosen) >= m["top_k"]:
            break
        v = values[r["name"]]
        v = v[v.index < end]
        pool = pd.concat([ex, pd.DataFrame({c: values[c][values[c].index < end] for c in chosen})], axis=1)
        corr = pool.corrwith(v).abs().max() if pool.shape[1] else 0.0
        if np.isfinite(corr) and corr >= m["max_corr"]:
            continue
        chosen.append(r["name"])
    picked = res[res["name"].isin(chosen)]
    return {"candidates": res, "picked": picked, "window": [str(wk.index[0].date()), str(end.date())],
            "n_weeks": len(wk)}


def save(result: dict) -> None:
    keep = ["name", "op", "a", "b", "k", "ic", "t", "p", "bh", "same_sign", "n"]
    rows = [{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}
            for r in result["picked"][keep].to_dict("records")]
    doc = {"note": "自动挖出的因子定义（qqq mine 生成，勿手改）。只用挖掘期数据筛选，见 docs/DECISIONS.md",
           "window": result["window"], "n_weeks": result["n_weeks"], "factors": rows}
    MINED_FILE.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")


def mined_specs() -> list[Spec]:
    if not MINED_FILE.exists():
        return []
    doc = yaml.safe_load(MINED_FILE.read_text(encoding="utf-8")) or {}
    return [Spec(f["op"], f["a"], int(f["k"]), f.get("b") or "") for f in doc.get("factors", [])]


def mined_names() -> list[str]:
    return [s.name for s in mined_specs()]


def register_mined() -> None:
    """把 configs/mined_features.yaml 里的因子注册成普通特征（重复导入时跳过）。"""
    for s in mined_specs():
        if s.name not in FEATURES:
            feature(s.name, s.deps, "（挖掘）" + s.describe())(lambda p, s=s: compute(s, p))


register_mined()
