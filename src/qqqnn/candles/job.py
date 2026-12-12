"""Kaggle 任务：打包私有数据与 Notebook，核对并导入结果。不上传、不联网、不接触凭据。"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from qqqnn.config import ROOT, load_config
from qqqnn.data import calendar
from qqqnn.v2.contracts import config as v2_config
from qqqnn.v2.contracts import digest, guard, write_once
from qqqnn.v2.kaggle import cell

from . import model as net
from .data import panel, settings

PORTABLE = ("model.py", "decode.py")


def folder() -> Path:
    return ROOT / load_config()["paths"]["results"] / "candles"


def code_hash() -> str:
    """只覆盖会影响权重与选线的代码，页面和评分改动不会让模型失效。"""
    here = Path(__file__).parent
    return digest([(here / n).read_text(encoding="utf8") for n in PORTABLE])


def anchors(first: str, last: str) -> list[dict]:
    """目标周结束日落在 [first, last] 的整周锚点：本周最后一个交易日，以及下周有几个交易日。"""
    days = calendar.rule_trading_days()
    days = days[(days >= pd.Timestamp(first) - pd.Timedelta(days=14)) & (days <= pd.Timestamp(last))]
    final = days[~days.to_period("W-FRI").duplicated(keep="last")]
    ends = calendar.target_ends(final)
    n = calendar.days_in_window(final, ends)
    keep = (ends >= pd.Timestamp(first)) & (ends <= pd.Timestamp(last))
    return [
        dict(cutoff=str(d.date()), target_end=str(ends[d].date()), days=int(n[d])) for d in final[keep]
    ]


def tasks(cfg: dict) -> list[dict]:
    out = []
    dev = cfg["development"]
    for year in range(dev["first_test_year"], dev["last_test_year"] + 1):
        weeks = anchors(f"{year}-01-01", f"{year}-12-31")
        guard(weeks[-1]["target_end"], v2_config())
        out.append(dict(name=str(year), train_end=weeks[0]["cutoff"], anchors=weeks))
    out.append(dict(name="production", train_end=cfg["production"]["train_end"], anchors=[]))
    return out


HEAD = """
import hashlib, io, json, sys, time, zipfile
from pathlib import Path
import numpy as np
import torch
JOB=json.loads(JOB_JSON)
hits=[p for p in Path("/kaggle/input").rglob("*.npz") if hashlib.sha256(p.read_bytes()).hexdigest()==JOB["data_sha256"]]
if not hits:
    raise RuntimeError("未找到与任务一致的数据文件，请先挂载私有数据集")
raw=dict(np.load(hits[0],allow_pickle=False))
code=Path("/kaggle/working/code"); code.mkdir(parents=True,exist_ok=True)
for name,text in JOB["modules"].items():
    (code/name).write_text(text,encoding="utf8")
sys.path.insert(0,str(code))
import model as net
import decode
cfg=JOB["config"]; OUT=Path("/kaggle/working")
device="cuda" if torch.cuda.is_available() else "cpu"
number={int(d):i for i,d in enumerate(raw["date"])}
print("数据",raw["values"].shape,list(raw["symbols"]),"设备",device,torch.__version__)
"""

TRAIN = """
panel=net.Panel(raw,cfg,device)
for task in JOB["tasks"]:
    end=net.day_number(task["train_end"])
    pairs=panel.windows(end)
    assert (panel.date[pairs[:,1]+cfg["horizon_days"]]<=end).all()
    assert all(net.day_number(a["cutoff"])>=end for a in task["anchors"])
    print(task["name"],"训练截止",task["train_end"],"窗口",len(pairs),"预测周",len(task["anchors"]))
if APPROVE_TRAINING is True:
    if device!="cuda":
        raise RuntimeError("未分配 GPU，未开始训练")
    for task in JOB["tasks"]:
        label=OUT/("candlenet-"+task["name"])
        if label.with_suffix(".json").exists():
            print("已完成",task["name"]); continue
        begun=time.time()
        fitted,info=net.fit(panel,net.day_number(task["train_end"]),cfg)
        weeks=[]
        for a in task["anchors"]:
            d=number[net.day_number(a["cutoff"])]
            parts=net.rollout(fitted,panel,0,d,a["days"],cfg["decode"]["samples"],cfg["decode"]["seed"])
            part=slice(int(panel.end[d]),int(panel.end[d+a["days"]]))
            bars=decode.rebuild(parts,panel.close[0,panel.end[d]-1],panel.sigma[0,d],panel.volume_base[0,d][panel.slot[part]],cfg["model"]["wick_eps"])
            weeks.append(dict(a,candles=decode.choose(bars)))
        np.savez(label.with_suffix(".npz"),**net.weights(fitted))
        result=dict(task=task["name"],train_end=task["train_end"],job_sha256=JOB["job_sha256"],info=info,weeks=weeks,seconds=time.time()-begun,
                    weights_sha256=hashlib.sha256(label.with_suffix(".npz").read_bytes()).hexdigest())
        label.with_suffix(".json").write_text(json.dumps(result),encoding="utf8")
        print("已生成",task["name"],round(time.time()-begun),"秒")
    target=OUT/"candles-output.zip"
    with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.glob("candlenet-*")):
            z.write(f,f.name)
    print("全部完成",hashlib.sha256(target.read_bytes()).hexdigest())
else:
    print("训练锁开启，只完成预检。")
"""

KRONOS = """
import subprocess
repo=Path("/kaggle/working/Kronos")
if not repo.exists():
    subprocess.run(["git","clone","-q","https://github.com/shiyu-coder/Kronos",str(repo)],check=True)
k=cfg["kronos"]
subprocess.run(["git","-C",str(repo),"checkout","-q",k["commit"]],check=True)
subprocess.run([sys.executable,"-m","pip","install","-q","einops","huggingface_hub","safetensors"],check=True)
# 自己的 model.py 与仓库里的 model 包重名，先卸下再加载。
sys.path.remove(str(code)); sys.modules.pop("model",None); sys.path.insert(0,str(repo))
import pandas as pd
from model import Kronos, KronosTokenizer, KronosPredictor
tokenizer=KronosTokenizer.from_pretrained(k["tokenizer"],revision=k["tokenizer_revision"])
kronos=Kronos.from_pretrained(k["model"],revision=k["model_revision"])
predictor=KronosPredictor(kronos,tokenizer,device="cuda:0" if device=="cuda" else "cpu",max_context=512)
panel=net.Panel(raw,cfg,"cpu")
stamps=pd.Series(pd.to_datetime(raw["time"],unit="s"))
for a in JOB["kronos_anchors"]:
    d=number[net.day_number(a["cutoff"])]
    e=int(panel.end[d]); part=slice(e,int(panel.end[d+a["days"]]))
    past=slice(e-k["context_bars"],e)
    frame=pd.DataFrame(raw["values"][0][:,past].T,columns=["open","high","low","close","volume"]).astype(float)
    frame["close"]=frame["close"].ffill()
    for name in ("open","high","low"):
        frame[name]=frame[name].fillna(frame["close"])
    frame["volume"]=frame["volume"].fillna(0.0)
    frame["amount"]=frame["volume"]*frame[["open","high","low","close"]].mean(axis=1)
    torch.manual_seed(cfg["decode"]["seed"])
    n=k["samples"]; steps=part.stop-part.start
    # predict 会把多条抽样取平均，所以把同一段输入复制 n 份，每份只抽一条。
    made=[]
    for i in range(0,n,16):
        size=min(16,n-i)
        made+=predictor.predict_batch(df_list=[frame]*size,x_timestamp_list=[stamps[past].reset_index(drop=True)]*size,
            y_timestamp_list=[stamps[part].reset_index(drop=True)]*size,pred_len=steps,T=k["temperature"],top_p=k["top_p"],sample_count=1,verbose=False)
    bars=np.stack([m[["open","high","low","close","volume"]].to_numpy(float).T for m in made])
    bars[:,1]=bars[:,:4].max(1); bars[:,2]=bars[:,:4].min(1); bars[:,4]=bars[:,4].clip(1)
    result=dict(a,model="kronos",job_sha256=JOB["job_sha256"],commit=k["commit"],revisions=[k["model_revision"],k["tokenizer_revision"]],candles=decode.choose(bars),
                spread=float(np.std(np.log(bars[:,3,-1]))))
    (OUT/("kronos-"+a["cutoff"]+".json")).write_text(json.dumps(result),encoding="utf8")
    print("已生成",a["cutoff"],steps,"根，末端离散度",result["spread"])
"""


def notebook(title: str, cells: list[str]) -> dict:
    return dict(
        nbformat=4,
        nbformat_minor=4,
        metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")),
        cells=[cell(title, False), *[cell(c) for c in cells]],
    )


def pack(arrays: dict) -> bytes:
    """无损压成 npz。用 LZMA 是为了让文件小于浏览器单次上传的 10 MB 上限；时间戳固定，同一输入得到同一校验码。"""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for name, value in arrays.items():
            item = io.BytesIO()
            np.save(item, np.asarray(value), allow_pickle=False)
            z.writestr(zipfile.ZipInfo(f"{name}.npy"), item.getvalue(), zipfile.ZIP_LZMA)
    return buffer.getvalue()


def prepare(cutoff: str, approve: bool = False) -> Path:
    """在本机生成数据包与 Notebook。同一份输入得到同一个目录。"""
    cfg = settings()
    raw = panel(cutoff, cfg)
    raw["values"] = raw["values"].astype(np.float64)
    data = pack(raw)
    here = Path(__file__).parent
    weeks = [a for a in anchors(cfg["production"]["train_end"], "2030-12-31") if a["cutoff"] <= cutoff]
    weeks = [a for a in weeks if a["cutoff"] >= cfg["production"]["train_end"]]
    job = dict(
        config=cfg,
        code_hash=code_hash(),
        data_sha256=hashlib.sha256(data).hexdigest(),
        tasks=tasks(cfg),
        kronos_anchors=weeks,
        modules={n: (here / n).read_text(encoding="utf8") for n in PORTABLE},
    )
    job["job_sha256"] = digest(job)
    root = folder() / "kaggle" / job["job_sha256"][:16]
    if not (root / "job.json").exists():
        root.mkdir(parents=True, exist_ok=True)
        (root / "qqq-candles.npz").write_bytes(data)
        write_once(root / "job.json", job)
    source = "JOB_JSON=" + repr(json.dumps(job))
    books = dict(
        candlenet=notebook(
            f"# 逐根 15 分钟 K 线 · CandleNet · {cutoff}\n仅限私有使用。默认只预检。",
            [f"APPROVE_TRAINING = {bool(approve)}", source, HEAD, TRAIN],
        ),
        kronos=notebook(
            f"# 逐根 15 分钟 K 线 · Kronos 对照 · {cutoff}\n仅限私有使用，需要联网下载公开代码与权重。不训练。",
            [source, HEAD, KRONOS],
        ),
    )
    for name, book in books.items():
        (root / f"{name}.ipynb").write_text(json.dumps(book, ensure_ascii=False), encoding="utf8")
    return root


def find_job(checksum: str) -> dict:
    if not isinstance(checksum, str) or len(checksum) != 64 or set(checksum) - set("0123456789abcdef"):
        raise ValueError("任务校验码无效")
    path = folder() / "kaggle" / checksum[:16] / "job.json"
    if not path.is_file():
        raise ValueError("本机没有对应的任务清单，拒绝导入")
    job = json.loads(path.read_text(encoding="utf8"))
    if job["job_sha256"] != checksum or digest({k: v for k, v in job.items() if k != "job_sha256"}) != checksum:
        raise ValueError("任务清单与校验码不符")
    return job


def load_weights(data: bytes, cfg: dict):
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return net.restore({k: z[k] for k in z.files}, cfg)


def restore(source: Path) -> list[str]:
    """导入 Kaggle 输出的压缩包。逐项核对清单、校验码、权重形状，已有结果不覆盖。"""
    done = []
    with zipfile.ZipFile(source) as z:
        names = set(z.namelist())
        for name in sorted(n for n in names if n.endswith(".json")):
            result = json.loads(z.read(name))
            job = find_job(result["job_sha256"])
            task = next((t for t in job["tasks"] if t["name"] == result["task"]), None)
            if task is None or result["train_end"] != task["train_end"] or name != f"candlenet-{task['name']}.json":
                raise ValueError("结果与任务清单不符")
            if [{k: w[k] for k in ("cutoff", "target_end", "days")} for w in result["weeks"]] != task["anchors"]:
                raise ValueError("预测周与任务清单不符")
            data = z.read(name.replace(".json", ".npz"))
            if hashlib.sha256(data).hexdigest() != result["weights_sha256"]:
                raise ValueError("权重校验码不符")
            load_weights(data, job["config"])
            if task["name"] == "production":
                target = folder() / "models" / task["train_end"]
            else:
                target = folder() / "dev" / result["job_sha256"][:16] / task["name"]
            write_once(target.with_suffix(".json"), result | dict(code_hash=job["code_hash"], config=job["config"]))
            target.with_suffix(".npz").write_bytes(data)
            done.append(task["name"])
    return done
