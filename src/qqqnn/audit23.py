"""Prequential development audit. No access to release or retraining entry points."""

from collections import deque

import numpy as np
import pandas as pd

from .challenger import delta, direction, paired_weeks, unscaled
from .data import calendar
from .v2.evaluation import crps
from .v2.training import qlike


def anchors():
    dates = calendar.rule_trading_days("2019-04-18", "2023-12-22")
    return [
        d
        for d in dates[~dates.to_period("W-FRI").duplicated(keep="last")]
        if str(d.date()) not in {"2019-06-28", "2019-11-22"}
    ]


def validate_grid(day, end, b, m, t):
    days = calendar.rule_trading_days(str(day.date()), str(end.date()))[1:]
    times = [
        str(x + pd.Timedelta(minutes=5)) for d in days for x in calendar.session_slots(d)[2::3]
    ]
    if not times or t["times"] != times or t["cutoff"] != str(day.date()) or t["model_id"] != "B1":
        raise ValueError("目标时间网格错误")
    y = np.asarray(t["log_returns"], float)
    valid = np.asarray(t["observed"])
    if (
        y.shape != (len(times),)
        or valid.shape != y.shape
        or valid.dtype.kind != "b"
        or not valid[-1]
        or not np.isfinite(y).all()
    ):
        raise ValueError("缺失真值或无效掩码")
    if end.year >= 2021 and not valid.all():
        raise ValueError("评估周出现未登记缺口")
    for pred in (b, m):
        if (
            pred["h"] != len(days)
            or pred["times"] != times
            or not np.isfinite(pred["variance"])
            or pred["variance"] <= 0
        ):
            raise ValueError("预测期限或方差无效")
        for k in ("p_up", "p_crash"):
            if not 0 <= pred[k] <= 1:
                raise ValueError("概率越界")
    if not np.isfinite(t["realized_variance"]) or t["realized_variance"] <= 0:
        raise ValueError("实际方差无效")
    return y[valid]


def features(history):
    if len(history) < 13:
        return None
    z = list(history)[-13:]
    y = z[-1][0]
    increments = np.diff(np.r_[0.0, y])
    energy = float(increments @ increments)
    if energy <= 0:
        raise ValueError("无波动路径")
    downside = float(np.minimum(increments, 0) @ np.minimum(increments, 0)) / energy
    low, high = min(0.0, y.min()), max(0.0, y.max())
    location = (y[-1] - low) / (high - low)
    return np.array(
        [
            1.0,
            *[
                np.tanh(sum(a[-1] for a, _ in z[-n:]) / np.sqrt(sum(rv for _, rv in z[-n:])))
                for n in (1, 4, 13)
            ],
            2 * downside - 1,
            2 * location - 1,
        ]
    )


def logistic(x, y, beta):
    """Equal total class weights. Restore prior odds at prediction time."""
    freq = float(y.mean())
    if not 0 < freq < 1:
        raise ValueError("方向训练样本缺少一类")
    w = np.where(y, 0.5 / freq, 0.5 / (1 - freq))
    penalty = np.diag([0.0, 2.0, 2.0, 2.0, 2.0, 2.0])
    for _ in range(30):
        p = 1 / (1 + np.exp(-np.clip(x @ beta, -40, 40)))
        grad = x.T @ (w * (p - y)) + penalty @ beta
        if np.max(np.abs(grad)) < 1e-8:
            return beta, freq
        h = (x.T * (w * p * (1 - p))) @ x + penalty
        beta = beta - np.linalg.solve(h, grad)
    raise ValueError("方向优化未收敛")


def restore_prior(logit, freq):
    if not 0 < freq < 1 or not np.isfinite(logit):
        raise ValueError("先验或方向分数无效")
    return float(1 / (1 + np.exp(-np.clip(logit + np.log(freq / (1 - freq)), -40, 40))))


class History:
    def __init__(self):
        self.ratios = deque(maxlen=26)
        self.paths = deque(maxlen=13)
        self.x = []
        self.y = []
        self.beta = np.zeros(6)
        self.n = self.crashes = 0
        self.latest = None
        self.embargo = None
        self.last_day = None

    def advance(self, day):
        if self.last_day is not None and day <= self.last_day:
            raise ValueError("禁止重复或逆序更新")
        if self.latest is not None:
            end, x, y, rv, forecasts = self.latest
            if end > day:
                raise ValueError("未来标签")
            if end != day:
                self.paths.clear()
            else:
                self.paths.append((y, rv))
            # The latest close is observable as a feature. Its label is embargoed.
            if self.embargo is not None:
                prev_x, ret, ratio = self.embargo
                self.ratios.append(ratio)
                self.n += 1
                self.crashes += int(ret < np.log(0.97))
                if prev_x is not None:
                    self.x.append(prev_x)
                    self.y.append(float(ret > 0))
            self.embargo = (x, y[-1], rv / forecasts)
            self.latest = None
        self.last_day = day

    def settle(self, end, x, y, rv, forecasts):
        if self.last_day is None or end <= self.last_day or self.latest is not None:
            raise ValueError("结算顺序错误")
        self.latest = (end, x, y, rv, forecasts)

    def predict(self, forecasts):
        x = features(self.paths)
        if len(self.ratios) < 26:
            return x, None
        prob = freq = None
        if x is not None and len(self.y) >= 52:
            self.beta, freq = logistic(np.asarray(self.x), np.asarray(self.y), self.beta)
            prob = restore_prior(x @ self.beta, freq)
        v = forecasts * np.clip((26 + np.sum(self.ratios, axis=0)) / 52, 0.5, 2.0)
        return x, (prob, freq, v, (self.crashes + 0.5) / (self.n + 1))


def path_metrics(q, levels, y):
    return (
        float(crps(q, levels, y)),
        float(((q[2] <= y) & (y <= q[-3])).mean()),
        float(q[2, -1] <= y[-1] <= q[-3, -1]),
    )


def summarize(a):
    valid = a.dropna(subset=["prob", "freq"])
    if len(valid) < 26 or not valid.index.equals(a.index[-len(valid) :]):
        raise ValueError("方向评估周数不足或内部缺口")
    d = direction(valid.prob, valid.up)
    gain = delta((valid.freq - valid.up) ** 2 - (valid.prob - valid.up) ** 2)
    net = delta(a.har - a.mix)
    return dict(
        weeks=len(a),
        direction_weeks=len(valid),
        warmup_weeks=len(a) - len(valid),
        direction=d,
        original=direction(valid.old, valid.up),
        relative_weak_weeks=int((valid.prob < valid.freq).sum()),
        frequency_brier=float(((valid.freq - valid.up) ** 2).mean()),
        direction_gain=gain,
        direction_pass=bool(
            not d["degenerate"] and d["balanced_accuracy"] > 0.5 and gain["ci95"][0] > 0
        ),
        network_gain=net,
        network_pass=net["ci95"][0] > 0,
        correction_gain=delta(a.raw - a.har),
        means=a[
            [
                "raw",
                "har",
                "mix",
                "raw_qlike",
                "har_qlike",
                "mix_qlike",
                "raw_cover",
                "har_cover",
                "mix_cover",
                "raw_end",
                "har_end",
                "mix_end",
            ]
        ]
        .mean()
        .to_dict(),
        tail=dict(
            pot_weeks=int(a.pot.sum()),
            crashes=int(a.crash.sum()),
            frequency_brier=float(((a.rate - a.crash) ** 2).mean()),
            path_brier=float(((a.risk - a.crash) ** 2).mean()),
        ),
    )


def audit():
    state = History()
    rows = []
    for expected, (day, end, b, m, t) in zip(anchors(), paired_weeks(), strict=True):
        if expected != day:
            raise ValueError("整周归档缺失或重复")
        state.advance(day)
        forecasts = np.array([b["variance"], np.sqrt(b["variance"] * m["variance"])])
        x, issued = state.predict(forecasts)
        y = validate_grid(day, end, b, m, t)
        rv = t["realized_variance"]
        if end.year >= 2021:
            if issued is None:
                raise ValueError("预热不足")
            prob, freq, v, rate = issued
            drift, raw = unscaled(b)
            row = dict(
                year=end.year,
                prob=prob,
                freq=freq,
                old=m["p_up"],
                up=float(y[-1] > 0),
                crash=float(y[-1] < np.log(0.97)),
                rate=rate,
                risk=m["p_crash"],
                pot=(m.get("evt") or {}).get("p_crash") is not None,
            )
            for key, var in zip(("raw", "har", "mix"), (forecasts[0], *v), strict=True):
                q = drift + (raw - drift) * np.sqrt(var / forecasts[0])
                row[key], row[key + "_cover"], row[key + "_end"] = path_metrics(q, b["levels"], y)
                row[key + "_qlike"] = float(qlike(rv, var))
            rows.append(row)
        state.settle(end, x, y, rv, forecasts)
    a = pd.DataFrame(rows)
    return dict(
        combined=summarize(a),
        years={str(year): summarize(g) for year, g in a.groupby("year")},
        release=False,
    )
