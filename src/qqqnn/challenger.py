"""Frozen 2023 development comparison. Never modify the forecast archive."""

from collections import deque

import numpy as np
import pandas as pd

from .v2 import service as s
from .v2.evaluation import compare as compare_paths
from .v2.evaluation import crps
from .v2.inference import hac
from .v2.training import qlike


class Online:
    def __init__(self):
        self.xtx = np.diag([0.0, 10.0, 10.0, 10.0])
        self.xty = np.zeros(4)
        self.ratios = deque(maxlen=26)
        self.pending = None
        self.embargo = None
        self.returns = deque(maxlen=13)
        self.last = None

    def advance(self, day):
        if self.last is not None:
            gap = (day.to_period("W-FRI") - self.last.to_period("W-FRI")).n
            if gap < 1:
                raise ValueError("锚点重复或逆序")
            if gap > 1:
                self.returns.clear()
        if self.pending is not None:
            end, x, up, ratio, ret = self.pending
            if end > day:
                raise ValueError("标签尚未揭晓")
            if end != day:
                self.returns.clear()
            # Inputs may use the latest close, but fitting excludes the newest label.
            if self.embargo is not None:
                old_x, old_up, old_ratio = self.embargo
                self.ratios.append(old_ratio)
                if old_x is not None:
                    self.xtx += np.outer(old_x, old_x)
                    self.xty += old_x * old_up
            self.embargo = (x, up, ratio)
            if end == day:
                self.returns.append(ret)
            self.pending = None
        self.last = day

    def predict(self, b, m):
        if not (np.isfinite([b, m]).all() and min(b, m) > 0):
            raise ValueError("非法方差")
        x = None
        if len(self.returns) == 13:
            r = list(self.returns)
            x = np.array([1.0, *[np.tanh(sum(r[-n:]) / (0.03 * np.sqrt(n))) for n in (1, 4, 13)]])
        p = freq = None
        if x is not None and self.xtx[0, 0] >= 26:
            p = float(np.clip(x @ np.linalg.solve(self.xtx, self.xty), 0.01, 0.99))
            freq = self.xty[0] / self.xtx[0, 0]
        pooled = np.sqrt(b * m)
        factor = np.clip((26 + sum(self.ratios)) / (26 + len(self.ratios)), 0.5, 2.0)
        return x, p, freq, pooled, pooled * factor

    def settle(self, end, x, ret, rv, pooled):
        if (
            self.pending is not None
            or end <= self.last
            or not np.isfinite([ret, rv, pooled]).all()
            or min(rv, pooled) <= 0
        ):
            raise ValueError("标签无效")
        self.pending = (end, x, int(ret > 0), rv / pooled, ret)


def unscaled(pred):
    dates = pd.DatetimeIndex(pred["times"]).normalize()
    sizes = pd.Series(dates).value_counts(sort=False).to_numpy() * 3 + 1
    points = np.concatenate(
        [
            np.arange(3, n, 3) + offset
            for offset, n in zip(np.cumsum([0, *sizes[:-1]]), sizes, strict=True)
        ]
    )
    drift = pred["center"] * (points + 1) / sum(sizes)
    q = np.asarray(pred["log_quantiles"])
    if pred["scale"] <= 0:
        raise ValueError("非法校准倍率")
    return drift, (q - drift) / pred["scale"] + drift


def delta(g):
    g = np.asarray(g, float)
    se = float(np.sqrt(max(0, hac(g, 8)[0, 0])))
    return dict(
        gain=float(g.mean()), ci95=[float(g.mean() - 1.96 * se), float(g.mean() + 1.96 * se)]
    )


def direction(p, y):
    p = np.asarray(p, float)
    y = np.asarray(y, bool)
    if not (y.any() and (~y).any()) or not np.isfinite(p).all():
        raise ValueError("方向样本不完整")
    up = p > 0.5
    down = float((~up[~y]).mean())
    return dict(
        up_weeks=int(up.sum()),
        degenerate=bool(up.all() or not up.any()),
        down_recall=down,
        balanced_accuracy=float((up[y].mean() + down) / 2),
        brier=float(((p - y) ** 2).mean()),
    )


def paired_weeks():
    cfg = s.config()
    s.guard("2023-12-29", cfg)
    root = s.results() / "v2"
    version, conf, cal = s._version(), s.digest(cfg), s._calendar_hash()
    for folder in sorted((root / "shadow").glob("*")):
        day = folder.name
        if not folder.is_dir() or day < "2019-04-18" or day > "2023-12-22":
            continue
        d = s._day(day, cfg)
        future = s.schedule(d)
        end = future[-1]
        s.guard(end, cfg)
        if d.to_period("W-FRI") == future[0].to_period("W-FRI"):
            continue
        b, m = [s.read(folder / (v + ".json")) for v in ("B1", "M1")]
        for v, p in [("B1", b), ("M1", m)]:
            meta = p["meta"]
            s.validate(meta, cfg)
            if (
                p["forecast_id"] != f"{day}-{v}"
                or p["cutoff"] != day
                or p["target_end"] != str(end.date())
                or not p["week_end"]
                or meta["cutoff"] != day
                or meta["model_id"] != v
                or meta["train_end"] >= day
                or meta["feature_hash"] != version
                or meta["config_hash"] != conf
                or meta["calendar_version"] != cal
                or meta["data_hash"] != p["snapshot_hash"]
            ):
                raise ValueError("预测版本或日期不匹配")
        if b["times"] != m["times"] or b["snapshot_hash"] != m["snapshot_hash"]:
            raise ValueError("不配对的模型包")
        t, u = [s.read(root / "truth" / day / (v + ".json")) for v in ("B1", "M1")]
        if (
            t["forecast_id"] != b["forecast_id"]
            or u["forecast_id"] != m["forecast_id"]
            or any(
                t[k] != u[k]
                for k in (
                    "times",
                    "truth_id",
                    "target_end",
                    "observed",
                    "log_returns",
                    "realized_variance",
                    "available_at",
                )
            )
            or t["times"] != b["times"]
            or t["target_end"] != b["target_end"]
            or pd.Timestamp(t["available_at"]) != end + pd.Timedelta(hours=16, minutes=15)
        ):
            raise ValueError("真值错位")
        yield d, end, b, m, t


def compare():
    cfg = s.config()
    root = s.results() / "v2"
    version, conf = s._version(), s.digest(cfg)
    online = Online()
    rows = []
    paired = []
    for d, end, b, m, t in paired_weeks():
        day = str(d.date())
        online.advance(d)
        x, prob, freq, pool, adjusted = online.predict(b["variance"], m["variance"])
        ret = t["log_returns"][-1]
        rv = t["realized_variance"]
        if end.year == 2023:
            if prob is None or len(online.ratios) != 26 or not all(t["observed"]):
                raise ValueError("预热或观测不足")
            drift, raw = unscaled(b)

            def loss(q, levels=b["levels"], y=t["log_returns"]):
                return crps(q, levels, y)

            rows.append(
                dict(
                    date=end,
                    up=ret > 0,
                    prob=prob,
                    freq=freq,
                    old=m["p_up"],
                    base=loss(b["log_quantiles"]),
                    m1=loss(m["log_quantiles"]),
                    raw=loss(raw),
                    shrink=loss(drift + (raw - drift) * np.sqrt(pool / b["variance"])),
                    fixed=loss(drift + (raw - drift) * np.sqrt(adjusted / b["variance"])),
                    over=adjusted > rv,
                    q0=float(qlike(rv, b["variance"])),
                    q1=float(qlike(rv, adjusted)),
                )
            )
            ref = s.read(root / "scores" / day / "B1.json")
            if (
                ref["scorer_version"] != 4
                or ref["feature_hash"] != version
                or ref["config_hash"] != conf
                or ref["truth_id"] != t["truth_id"]
                or ref["forecast_id"] != b["forecast_id"]
                or ref["target_end"] != t["target_end"]
                or abs(ref["crps"] - rows[-1]["base"]) > 1e-12
                or sorted(r["model_id"] for r in ref["references"]) != ["B0", "O"]
                or any(
                    r["truth_id"] != t["truth_id"] or r["target_end"] != t["target_end"]
                    for r in ref["references"]
                )
            ):
                raise ValueError("参照评分版本或真值不符")
            paired.extend(
                [
                    ref,
                    *ref["references"],
                    dict(
                        week_end=True,
                        target_end=t["target_end"],
                        model_id="candidate",
                        crps=rows[-1]["fixed"],
                    ),
                ]
            )
        online.settle(end, x, ret, rv, pool)
    if len(rows) != 52 or not np.all(
        np.diff(pd.DatetimeIndex([r["date"] for r in rows]).to_period("W-FRI").asi8) == 1
    ):
        raise ValueError("需要 2023 年全部 52 个连续周")
    a = pd.DataFrame(rows)
    return dict(
        weeks=len(a),
        direction={k: direction(a[k], a.up) for k in ("old", "freq", "prob")},
        direction_gain=delta((a.freq - a.up) ** 2 - (a.prob - a.up) ** 2),
        means=a[["base", "m1", "raw", "shrink", "fixed", "q0", "q1"]].mean().to_dict(),
        over=int(a.over.sum()),
        variance_gain=delta(a.q0 - a.q1),
        vs_aci=delta(a.base - a.fixed),
        vs_raw=delta(a.raw - a.fixed),
        path_comparison=compare_paths(paired, cfg, "candidate"),
        release=False,
    )
