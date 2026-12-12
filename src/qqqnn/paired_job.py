"""Package paired Kaggle work without fitting a second identical HAR baseline."""

import json

from .v2 import kaggle, service
from .v2.contracts import digest, write_once

EXPORT = """
if APPROVE_TRAINING is True:
    from zipfile import ZipFile, ZIP_DEFLATED
    files=[]
    for task,b in zip(job["tasks"], BASE_TASKS,strict=True):
        if (task | {"model_id":"B1"}) != b:
            raise ValueError("配对任务不同")
        src=output/("qqq-"+task["cutoff"]+"-M1.json")
        obj=json.loads(src.read_text(encoding="utf8"))
        m=obj["model"]
        if obj["job_sha256"]!=CHECKSUM or obj["meta"]!=task or m["variant"]!="M1" or m["train_end"]!=b["train_end"]:
            raise ValueError("训练结果与清单不同")
        dest=output/("qqq-"+task["cutoff"]+"-B1.json")
        result=dict(meta=b,model=dict(variant="B1",har=m["har"],train_end=m["train_end"]),job_sha256=BASE_SHA,derived_from=CHECKSUM)
        if not dest.exists():
            write_once(dest,result)
        if json.loads(dest.read_text(encoding="utf8"))!=result:
            raise ValueError("既有 B1 结果冲突")
        files.extend([src,dest])
    target=output/("paired-"+CHECKSUM+".zip")
    tmp=target.with_suffix(".partial")
    with ZipFile(tmp,"w",ZIP_DEFLATED) as z:
        for f in files:
            z.write(f,f.name)
    tmp.replace(target)
    print("Verified",len(files),hashlib.sha256(target.read_bytes()).hexdigest())
"""


def prepare(day, first=None):
    primary = kaggle.prepare(day, "M1", first)
    baseline = kaggle.prepare(day, "B1", first)
    m, b = [service.read(p.parent / "manifest.json") for p in (primary, baseline)]
    if [t | dict(model_id="B1") for t in m["tasks"]] != b["tasks"]:
        raise ValueError("两个清单不匹配")
    n = service.read(primary)
    n["cells"][0] = kaggle.cell(
        "# QQQ · M1 + B1\n私有开发任务。默认仅预检。B1 复用 M1 内部 HAR。", False
    )
    n["cells"].append(
        kaggle.cell(
            "BASE_SHA="
            + repr(b["job_sha256"])
            + "\nBASE_TASKS=json.loads("
            + repr(json.dumps(b["tasks"]))
            + ")\n"
            + EXPORT
        )
    )
    path = primary.with_name(primary.stem + "-paired-" + digest(n)[:12] + ".ipynb")
    if not path.exists():
        write_once(path, n)
    elif service.read(path) != n:
        raise ValueError("配对文件冲突")
    return path
