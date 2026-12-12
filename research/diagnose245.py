from statistics import NormalDist

import numpy as np
import pandas as pd

from qqqnn.v2 import service as s
from qqqnn.v2.evaluation import crps
from qqqnn.v2.inference import hac
from qqqnn.v2.training import qlike

root = s.results() / "v2"
rows = []
for f in sorted((root / "scores").glob("*/*.json")):
    if not "2022-12-30" <= f.parent.name <= "2023-12-22":
        continue
    s.guard(f.parent.name, s.config())
    a = s.read(f)
    if not a["target_end"].startswith("2023"):
        continue
    day = f.parent.name
    p, y, m = [s.read(root / c / day / f.name) for c in ("shadow", "truth", "bundles")]
    assert m["meta"]["train_end"] < day < y["target_end"] < "2024-01-01"
    assert a["truth_id"] == y["truth_id"] and a["valid_points"] == len(p["times"])
    assert a["feature_hash"] == s._version()
    assert p["count"] >= 26
    assert p["times"] == y["times"]
    logs = np.asarray(y["log_returns"])
    mins = pd.DatetimeIndex(p["times"]).normalize()
    lengths = pd.Series(mins).value_counts(sort=False).to_numpy() * 3 + 1
    slots = np.concatenate(
        [
            np.arange(3, n, 3) + b
            for b, n in zip(np.cumsum([0, *lengths[:-1]]), lengths, strict=True)
        ]
    )
    drift = p["center"] * (slots + 1) / sum(lengths)
    q = np.array(p["log_quantiles"])
    raw = (q - drift) / p["scale"] + drift
    assert np.allclose(raw[10], p["band_inputs"]["mid"])
    assert abs(crps(q, p["levels"], logs) - a["crps"]) < 1e-12
    rv = y["realized_variance"]
    rows.append(
        dict(
            target=a["target_end"],
            model=a["model_id"],
            points=a["valid_points"],
            h=p["h"],
            variance=p["variance"],
            rv=rv,
            qlike=float(qlike(rv, p["variance"])),
            log_mae=abs(np.log(rv / p["variance"])),
            raw_crps=crps(raw, p["levels"], logs),
            crps=a["crps"],
            B0=a["references"][0]["crps"],
            oracle=a["references"][1]["crps"],
            kernel=a["kernel"],
            width=a["width80"],
            coverage=a["coverage80"],
            terminal=1 - int(a["calibration_record"]["miss"]),
            band=int(a["band_covered"]),
            scale=p["scale"],
            direction=int((p["p_up"] > 0.5) == (logs[-1] > 0)),
            up=int(logs[-1] > 0),
            pred_up=int(p["p_up"] > 0.5),
            crash=int(logs[-1] < np.log(0.97)),
            brier=a["brier"],
            evt_excess=p["evt"]["excess"],
            epochs=m["model"].get("epochs", 0),
        )
    )
df = pd.DataFrame(rows)
b, m = [df[df.model == v].set_index("target") for v in ("B1", "M1")]
assert len(b) == len(m) == 52 and b.index.equals(m.index) and (b.rv == m.rv).all()
print(df.groupby("model").mean(numeric_only=True).T)
print(
    "points",
    m.points.sum(),
    "maxexcess",
    m.evt_excess.max(),
    "epochs",
    m.epochs.value_counts().to_dict(),
)
print(
    "variance ratio",
    (m.variance / b.variance).describe().to_dict(),
    "larger",
    sum(m.variance > b.variance),
)
print("overforecast", sum(b.variance > b.rv), sum(m.variance > m.rv))
print("quarter mean gain", (b.crps - m.crps).groupby(pd.to_datetime(b.index).quarter).mean())
for k in ["qlike", "log_mae", "raw_crps", "crps", "kernel", "brier"]:
    g = (b[k] - m[k]).to_numpy()
    se = np.sqrt(hac(g, 8)[0, 0])
    print(
        k,
        "wins",
        sum(g > 0),
        "gain",
        g.mean(),
        "CI",
        g.mean() + np.array([-1, 1]) * 1.96 * se,
        "two-sided p",
        2 * NormalDist().cdf(-abs(g.mean() / se)),
    )
df.to_csv(root / "weekly2023.csv", index=False)
