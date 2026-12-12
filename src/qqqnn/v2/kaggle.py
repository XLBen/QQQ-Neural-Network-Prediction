"""生成一个离线 Notebook。没有网络和凭据入口，默认只做预检。"""

import base64
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np

from . import service
from .contracts import config, digest, guard, results, validate, write_once
from .snapshot import samples, schedule
from .splits import before, inner_blocks, split

# Notebook 只带训练所需模块。使用私有临时目录，不依赖云端 Git 或行情文件。
BOOT = """
import base64, hashlib, json, sys, tempfile, zlib
from pathlib import Path
import pandas as pd
import torch
packed=base64.b64decode(PAYLOAD)
if hashlib.sha256(packed).hexdigest()!=CHECKSUM:
    raise ValueError("Notebook 数据校验失败")
job=json.loads(zlib.decompress(packed))
meta=job['meta']
root=Path(tempfile.mkdtemp(prefix='qqq-job-'))
pkg=root/'qqq_job'/'v2'
pkg.mkdir(parents=True)
(root/'configs').mkdir()
(root/'configs'/'v2.yaml').write_text(json.dumps(job['config']),encoding='utf8')
for filename in ('contracts.py','splits.py','training.py'):
    (pkg/filename).write_text(job['modules'][filename],encoding='utf8')
(pkg.parent/'config.py').write_text(job['config_module'],encoding='utf8')
for name in list(sys.modules):
    if name=='qqq_job' or name.startswith('qqq_job.'):
        del sys.modules[name]
sys.path.insert(0,str(root))
from qqq_job.v2.contracts import config, validate, write_once, guard
from qqq_job.v2.training import fit, runtime_device, Progress
from qqq_job.v2.splits import split
cfg=config()
validate(meta,cfg)
date=pd.Timestamp(meta['cutoff'])
guard(date,cfg)
rows=pd.DataFrame(job['rows'])
for key in ['cutoff','target_end']:
    rows[key]=pd.to_datetime(rows[key])
if not ((rows.cutoff < rows.target_end) & (rows.target_end <= date)).all():
    raise ValueError("训练窗口越界")
train_rows,val_rows=split(rows,date,cfg)
print("预检通过",meta['model_id'],meta['cutoff'],"开发样本",len(rows),"验证周",val_rows.target_end.nunique())
print("设备",runtime_device(cfg["device"]) if meta["model_id"]!="B1" else "cpu","训练授权",APPROVE_TRAINING)
print("已隔离",job["excluded"])
def window(task):
    validate(task,cfg)
    d=pd.Timestamp(task["cutoff"])
    guard(d,cfg)
    subset=rows.loc[rows.target_end<=d].copy()
    split(subset,d,cfg)
    return subset,d
for task in job["tasks"]:
    window(task)
print("锚点任务数",len(job["tasks"]))
"""

RUN = """
if APPROVE_TRAINING is True:
    # 只在显式批准后修改临时副本，绝不修改原始配置。
    cfg["training_enabled"]=True
    (root/'configs'/'v2.yaml').write_text(json.dumps(cfg),encoding='utf8')
    output=Path("/kaggle/working")
    if not output.is_dir():
        raise RuntimeError("未找到 Kaggle 输出目录")
    for task in job["tasks"]:
        subset,d=window(task)
        label="qqq-"+task["cutoff"]+"-"+task["model_id"]
        dest=output/(label+".json")
        resume=Path(RESUME_DIR) if RESUME_DIR else None
        old=dest if dest.exists() else (resume/dest.name if resume else None)
        if old and old.is_file():
            done=json.loads(old.read_text(encoding="utf8"))
            if done["job_sha256"]!=CHECKSUM or done["meta"]!=task or done["model"]["train_end"]!=task["train_end"]:
                raise RuntimeError("已有输出与任务不符")
            if old!=dest:
                write_once(dest,done)
            print("已完成",label)
            continue
        checkpoint=Progress(output/label,CHECKSUM+label,resume/label if resume else None)
        model=fit(subset,d,cfg,task["model_id"],progress=checkpoint)
        if model["train_end"]!=task["train_end"]:
            raise RuntimeError("训练窗口不匹配")
        write_once(dest,dict(meta=task,model=model,job_sha256=CHECKSUM))
        print("已生成",dest.name)
else:
    print("训练锁开启，未拟合或写入模型。")
"""


def cell(text, code=True):
    c = dict(
        cell_type="code" if code else "markdown", metadata={}, source=text.strip().splitlines(True)
    )
    if code:
        c.update(execution_count=None, outputs=[])
    return c


def prepare(day, variant="M1", first=None):
    cfg = config()
    date = service._day(day, cfg)
    future = schedule(date)
    guard(future[-1], cfg)
    if variant not in ("B1", "M1", "M2") or date.to_period("W-FRI") == future[0].to_period("W-FRI"):
        raise ValueError("需要完整开发周锚点及合法候选")
    days, _ = service._snapshot(date, cfg)
    data = samples(days, cfg)
    train, val = split(data, date, cfg)
    if variant != "B1" and next(inner_blocks(train, cfg), None) is None:
        raise ValueError("内层预热期不足")
    end = before(data, date, cfg).target_end.max()
    meta = dict(
        schema=2,
        model_id=variant,
        cutoff=day,
        train_end=str(end.date()),
        config_hash=digest(cfg),
        feature_hash=service._version(),
        data_hash=service._hash(days),
        git_sha=service.revision(),
        seed=cfg["seed"],
        calendar_version=service._calendar_hash(),
    )
    validate(meta, cfg)
    tasks = [meta]
    if first is not None:
        from qqqnn.data import calendar

        start = service._day(first, cfg)
        if start > date or schedule(start)[0].to_period("W-FRI") == start.to_period("W-FRI"):
            raise ValueError("起点必须为不晚于终点的整周锚点")
        anchors = calendar.rule_trading_days(first, day)
        anchors = anchors[~anchors.to_period("W-FRI").duplicated(keep="last")]
        tasks = []
        for d in anchors:
            prefix = [x for x in days if x.date <= d]
            if (
                not prefix
                or prefix[-1].date != d
                or any(x.issue for x in prefix[-max(cfg["windows"]) :])
            ):
                raise ValueError(f"{d.date()} 不具备完整特征")
            part = data[data.target_end <= d]
            a, _ = split(part, d, cfg)
            if variant != "B1" and next(inner_blocks(a, cfg), None) is None:
                raise ValueError("内层预热期不足")
            tasks.append(
                meta
                | dict(
                    cutoff=str(d.date()),
                    train_end=str(before(part, d, cfg).target_end.max().date()),
                    data_hash=service._hash(prefix),
                )
            )
    if variant != "M2":
        data = data.drop(columns="curve")
    if variant == "B1":
        data = data.drop(columns="extra")
    records = data.to_dict("records")
    for row in records:
        for key in ("cutoff", "target_end"):
            row[key] = str(row[key].date())
        if "curve" in row:
            row["curve"] = row["curve"].tolist()
    base = dict(target={"symbol": cfg["symbol"]}, validation={"holdout_start": cfg["holdout"]})
    config_module = (
        "from pathlib import Path\nROOT=Path(__file__).resolve().parents[1]\nCONFIG_DIR=ROOT/'configs'\ndef load_config(): return "
        + repr(base)
    )
    modules = {
        name: (Path(__file__).parent / name).read_text(encoding="utf8")
        for name in ("contracts.py", "splits.py", "training.py")
    }
    modules["contracts.py"] = modules["contracts.py"].replace(
        "from qqqnn.config import", "from ..config import"
    )
    excluded = {str(d.date.date()): d.issue for d in days if d.issue}
    audit = {
        str(d.date.date()): dict(
            halt_slots=list(d.halted), daily_close_reviewed=d.reviewed, missing=list(d.missing)
        )
        for d in days
        if d.halted or d.reviewed or d.issue
    }
    job = dict(
        meta=meta,
        tasks=tasks,
        excluded=excluded,
        audit=audit,
        modules=modules,
        rows=records,
        config_module=config_module,
        config=cfg | dict(training_enabled=False, release_enabled=False),
    )
    payload = zlib.compress(json.dumps(job, allow_nan=False, sort_keys=True).encode(), 9)
    checksum = hashlib.sha256(payload).hexdigest()
    encoded = base64.b64encode(payload).decode()
    chunks = "\n".join(repr(encoded[i : i + 120]) for i in range(0, len(encoded), 120))
    cells = [
        cell(
            f"# {cfg['symbol']} · {variant} · {day}\n仅限私有使用。含开发期衍生数据。默认仅预检。无需联网、密钥或外部数据。",
            False,
        ),
        cell('APPROVE_TRAINING = False\nRESUME_DIR = ""  # 可选：自己上次保存的 Kaggle 输出目录'),
        cell(f'CHECKSUM = "{checksum}"\nPAYLOAD = (\n{chunks}\n)'),
        cell(BOOT),
        cell(RUN),
    ]
    notebook = dict(
        nbformat=4,
        nbformat_minor=4,
        metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")),
        cells=cells,
    )
    folder = results() / "v2" / "kaggle" / checksum
    manifest = dict(
        meta=meta,
        tasks=tasks,
        job_sha256=checksum,
        rows=len(data),
        weeks=data.target_end.nunique(),
        train_weeks=train.target_end.nunique(),
        val_weeks=val.target_end.nunique(),
        excluded=excluded,
        audit=audit,
    )
    label = f"{first}_to_{day}" if first else day
    path = folder / f"{label}-{variant}.ipynb"
    for p, content in [(folder / "manifest.json", manifest), (path, notebook)]:
        if not p.exists():
            write_once(p, content)
        elif service.read(p) != content:
            raise ValueError("本地文件与清单不匹配，拒绝覆盖")
    return path


def restore(source):
    """只导入与本机任务清单完全一致的 JSON，不加载 pickle 或执行云端代码。"""
    source = Path(source)
    if source.suffix != ".json" or source.stat().st_size > 2_000_000:
        raise ValueError("仅接受小型 JSON 模型包")
    bundle = service.read(source)
    checksum = bundle["job_sha256"]
    if (
        not isinstance(checksum, str)
        or len(checksum) != 64
        or any(c not in "0123456789abcdef" for c in checksum)
    ):
        raise ValueError("任务摘要无效")
    root = results() / "v2"
    manifest = service.read(root / "kaggle" / checksum / "manifest.json")
    cfg = config()
    meta = bundle["meta"]
    validate(meta, cfg)
    day = meta["cutoff"]
    date = service._day(day, cfg)
    variant = meta["model_id"]
    model = bundle["model"]
    if (
        meta not in manifest.get("tasks", [manifest["meta"]])
        or meta["feature_hash"] != service._version()
        or meta["calendar_version"] != service._calendar_hash()
        or variant not in ("B1", "M1", "M2")
        or model["variant"] != variant
        or model["train_end"] != meta["train_end"]
    ):
        raise ValueError("任务版本不匹配")

    def check(array, shape):
        x = np.asarray(array, float)
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError("参数维度或数值无效")

    n = len(cfg["windows"]) + 2
    for k in ("center", "scale", "coef"):
        check(model["har"][k], (n,))
    check(model["har"]["intercept"], ())
    if np.min(model["har"]["scale"]) <= 0:
        raise ValueError("无效尺度")
    if variant != "B1":
        net = model["net"]
        tr = net["transform"]
        n += 5
        if variant == "M2":
            check(tr["basis"], (cfg["components"], 26))
            check(tr["mean"], (26,))
            n += cfg["components"]
        for k in ("scale", "center"):
            check(tr[k], (n,))
        if np.min(tr["scale"]) <= 0 or ("basis" in tr) != (variant == "M2"):
            raise ValueError("非法神经网络变换")
        for (w, b), out in zip(net["layers"], [*cfg["widths"], 1], strict=True):
            check(w, (out, n))
            check(b, (out,))
            n = out
    history, _ = service._snapshot(date, cfg)
    if service._hash(history) != meta["data_hash"]:
        raise ValueError("行情版本已变化")
    write_once(root / "bundles" / day / f"{variant}.json", bundle)
