"""One-off replay of private Kaggle QQQ245.zip. No training."""

import hashlib
import json
import sys
import tempfile
import zipfile
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from qqqnn.config import ROOT, load_config
from qqqnn.v2 import kaggle as k
from qqqnn.v2 import service as s
from qqqnn.v2.training import qlike

root = s.results() / "v2"
cfg = s.config()
if s.status()["event_vintages"]:
    raise ValueError("Use per-date snapshots when events are enabled")
end = pd.Timestamp("2023-12-29")
days, _ = s._snapshot(end, cfg)
dates = pd.DatetimeIndex([d.date for d in days])
p = ROOT / load_config()["paths"]["data_raw"] / "yahoo" / "QQQ.parquet"


daily = pd.read_parquet(
    p,
    filters=[
        (pq.read_schema(p).pandas_metadata["index_columns"][0], "<", end + pd.Timedelta(days=1))
    ],
)


def prefix(date, settings):
    s.guard(date, settings)
    return days[: dates.get_loc(date) + 1], float(daily.at[date, "Close"])


def load_jobs(archive):
    jobs = {}
    with zipfile.ZipFile(archive) as z:
        if len(z.infolist()) != 490 or any(i.file_size > 2_000_000 for i in z.infolist()):
            raise ValueError("Expected 490 small JSON bundles")
        for v in ["B1", "M1"]:
            key = json.loads(z.read(f"qqq-2023-12-22-{v}.json"))["job_sha256"]
            if len(key) != 64 or any(ch not in "0123456789abcdef" for ch in key):
                raise ValueError("Invalid job hash")
            m = s.read(root / "kaggle" / key / "manifest.json")
            if len(m["tasks"]) != 245 or m["job_sha256"] != key:
                raise ValueError("Invalid manifest")
            for a in m["tasks"]:
                if a["model_id"] != v:
                    raise ValueError("Wrong model")
                s._day(a["cutoff"], cfg)
                jobs[f"qqq-{a['cutoff']}-{v}.json"] = (a, key)
    if len(jobs) != 490 or len({a["cutoff"] for a, _ in jobs.values()}) != 245:
        raise ValueError("Mismatched windows")
    return jobs


def replay():
    path = Path(sys.argv[1])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sys.argv[2]:
        raise ValueError("digest")
    jobs = load_jobs(path)
    with zipfile.ZipFile(path) as z, tempfile.TemporaryDirectory() as tmp:
        if len(z.infolist()) != 490 or set(z.namelist()) != set(jobs):
            raise ValueError("members")
        for name, (a, key) in jobs.items():
            if z.getinfo(name).file_size > 2000000:
                raise ValueError("size")
            source = Path(tmp) / name
            source.write_bytes(z.read(name))
            obj = s.read(source)
            if obj["meta"] != a or obj["job_sha256"] != key:
                raise ValueError("job")
            if a["model_id"] == "M1":
                if obj["model"]["net"]["device"] != "cuda":
                    raise ValueError("device")
                if (
                    obj["model"]["har"]
                    != s.read(Path(tmp) / name.replace("M1", "B1"))["model"]["har"]
                ):
                    raise ValueError("baseline")
        for name, (a, _key) in jobs.items():
            source = Path(tmp) / name
            target = root / "bundles" / a["cutoff"] / (a["model_id"] + ".json")
            if target.exists():
                if s.read(target) != s.read(source):
                    raise ValueError("conflict")
            else:
                k.restore(source)
    print("Verified 490 model files", flush=True)
    scores = []
    stats = []
    skipped = []
    anchors = sorted(set(a["cutoff"] for a, _ in jobs.values()))
    for i, day in enumerate(anchors):
        for v in ["B1", "M1"]:
            shadow, truth, score = [
                root / f / day / (v + ".json") for f in ("shadow", "truth", "scores")
            ]
            if not shadow.exists():
                try:
                    s.predict(day, day, v)
                except ValueError as ex:
                    if str(ex) != "同盘长历史块不足" or day >= "2022-12-30":
                        raise
                    skipped.append([day, v, str(ex)])
                    continue
            if not truth.exists():
                s.make_truth(day, v)
            if not score.exists():
                s.evaluate(truth)
            x = s.read(score)
            if x["target_end"][:4] == "2023":
                scores.append(x)
                scores.extend(x["references"])
                pred = s.read(shadow)
                y = s.read(truth)
                stats.append(
                    dict(
                        model=v,
                        qlike=float(qlike(y["realized_variance"], pred["variance"])),
                        mae=abs(np.log(y["realized_variance"] / pred["variance"])),
                        terminal=1 - int(x["calibration_record"]["miss"]),
                        band=x["band_covered"],
                        calibrated=pred["calibration"] != "未校准",
                        excess=pred["evt"]["excess"],
                        evt=pred["evt"]["p_crash"] is not None,
                    )
                )
        if i % 10 == 0:
            print(i, day, flush=True)
    report = s.report(scores, True)
    report.update(
        skipped=skipped,
        sha256=digest,
        diagnostics=pd.DataFrame(stats).groupby("model").mean().to_dict("index"),
    )
    print(report["comparisons"], report["diagnostics"], skipped)
    print(pd.DataFrame(report["rows"]).groupby("model_id").mean(numeric_only=True).to_string())
    if (root / "report2023.json").exists() and s.read(root / "report2023.json") != report:
        raise ValueError("Report differs from existing file")
    if not (root / "report2023.json").exists():
        s.write_once(root / "report2023.json", report)


with patch.object(s, "_snapshot", prefix), patch.object(s, "read", lru_cache(maxsize=1024)(s.read)):
    replay()
