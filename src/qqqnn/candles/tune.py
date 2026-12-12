"""Kronos 微调：打包 Kaggle 任务、导入权重、开发期成对评分、本机逐周预测。不上传、不接触凭据。"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import yaml

from qqqnn.config import CONFIG_DIR
from qqqnn.v2.contracts import config as v2_config
from qqqnn.v2.contracts import digest, guard, write_once
from qqqnn.v2.inference import hac

from . import decode, job, kronos, service
from . import model as net
from .data import panel, settings
from .score import measure, references, summarize, target

PORTABLE = ("kronos.py", "decode.py")
KINDS = ("zero", "tuned")  # 原版零样本、微调版


def options() -> dict:
    return yaml.safe_load((CONFIG_DIR / "kronos.yaml").read_text(encoding="utf8"))


def code_hash() -> str:
    here = Path(__file__).parent
    return digest([(here / n).read_text(encoding="utf8") for n in PORTABLE])


SCRIPT = '''
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
here=Path(sys.argv[2]); sys.path.insert(0,str(here))
import decode
import kronos
JOB=json.loads((here/"job.json").read_text(encoding="utf8")); c=JOB["config"]; task=JOB["tasks"][sys.argv[1]]; OUT=Path(sys.argv[3])
device="cuda" if torch.cuda.is_available() else "cpu"
torch.set_float32_matmul_precision("high")
raw=dict(np.load(sys.argv[4],allow_pickle=False))
def say(x): print(time.strftime("%H:%M:%S"),sys.argv[1],x,flush=True)
windows=kronos.Windows(raw,c["past_bars"],c["steps"],c["decode"]["clip"],device)
day=lambda text: int(np.datetime64(text,"D").astype("int64"))
number={int(d):i for i,d in enumerate(raw["date"])}
public=dict(np.load(here/"public.npz",allow_pickle=False))
def load(): return tuple(x.to(device) for x in kronos.restore(public,JOB["shapes"]))
def week(nets,a,aligned):
    at=int(windows.end[number[day(a["cutoff"])]]); steps=int(windows.end[number[day(a["cutoff"])]+a["days"]])-at
    bars,stamp=windows.anchor(at,steps)
    o=c["decode"]
    return dict({k:a[k] for k in ("cutoff","target_end","days")},candles=decode.choose(kronos.rollout(*nets,bars,stamp,o["samples"],o["seed"],o,aligned)))
end=day(task["train_end"])
assert all(day(a["cutoff"])>=end for a in task["anchors"])
full=windows.pairs(end)
assert raw["date"][raw["day"][full[:,1]+c["steps"]-1]].max()<=end
say(f"设备 {device} 训练截止 {task['train_end']} 窗口 {len(full)} 预测周 {len(task['anchors'])}")
if len(sys.argv)>5:  # 测速：每阶段跑 30 步，再生成一周
    nets=load(); rate={}
    for name,part in (("tokenizer",nets[0]),("predictor",nets[1])):
        o=c[name]; opt=torch.optim.AdamW(part.parameters(),lr=1e-6); part.train(); begun=0.
        for i in range(35):
            if i==5:
                if device=="cuda": torch.cuda.synchronize()
                begun=time.time()
            x,s=windows.batch(full[i*o["batch"]:(i+1)*o["batch"]])
            with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=="cuda"):
                loss=part.loss(x)[0] if name=="tokenizer" else part.loss(*nets[0].encode(x),s)[0]
            opt.zero_grad(); loss.backward(); opt.step(); loss.item()
        rate[name]=(time.time()-begun)/30
        per=len(full)/o["batch"]*rate[name]
        say(f"{name} 每步 {rate[name]:.3f} 秒，全部训练段每轮约 {per/60:.1f} 分钟")
        del opt
    nets=load(); begun=time.time(); week(nets,task["anchors"][0],True); one=time.time()-begun
    hours=sum(len(full)/c[n]["batch"]*rate[n]*(3 if n=="tokenizer" else 2)*c[n]["max_epochs"] for n in rate)/3600+one*len(task["anchors"])*len(task["kinds"])/3600
    say(f"生成一周 {one:.1f} 秒；上限估计 {hours:.2f} 小时")
    (OUT/f"speed-{sys.argv[1]}.json").write_text(json.dumps(dict(hours=hours)))
    sys.exit()
begun=time.time()
tuned=kronos.fit(load,windows,end,c,say)
info=tuned[2]; arrays=kronos.export(*tuned[:2])
nets=dict(tuned=tuple(x.to(device) for x in kronos.restore(arrays,JOB["shapes"])),zero=load())
weeks={}
for kind in task["kinds"]:
    weeks[kind]=[]
    for i,a in enumerate(task["anchors"]):
        weeks[kind].append(week(nets[kind],a,kind=="tuned"))
        if i%50==0: say(f"{kind} 已生成 {i+1}/{len(task['anchors'])} 周")
label=OUT/f"kronos-{sys.argv[1]}"
np.savez(label.with_suffix(".npz"),**arrays)
result=dict(task=sys.argv[1],train_end=task["train_end"],job_sha256=JOB["job_sha256"],info=info,weeks=weeks,seconds=time.time()-begun,
            weights_sha256=hashlib.sha256(label.with_suffix(".npz").read_bytes()).hexdigest())
label.with_suffix(".json").write_text(json.dumps(result),encoding="utf8")
say(f"已完成，{time.time()-begun:.0f} 秒")
'''

RUN = """
import hashlib, json, os, subprocess, sys, zipfile
from pathlib import Path
import numpy as np
import torch
JOB=json.loads(JOB_JSON); OUT=Path("/kaggle/working"); code=OUT/"code"; code.mkdir(exist_ok=True)
hits=[p for p in Path("/kaggle/input").rglob("*.npz") if hashlib.sha256(p.read_bytes()).hexdigest()==JOB["data_sha256"]]
if not hits:
    raise RuntimeError("未找到与任务一致的数据文件，请先挂载私有数据集")
for name,text in JOB["modules"].items():
    (code/name).write_text(text,encoding="utf8")
(code/"job.json").write_text(json.dumps(JOB),encoding="utf8"); (code/"run.py").write_text(SCRIPT,encoding="utf8")
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file
k=JOB["public"]; arrays={}
for part,repo,revision in (("tokenizer",k["tokenizer"],k["tokenizer_revision"]),("predictor",k["model"],k["model_revision"])):
    shape=json.loads(Path(hf_hub_download(repo,"config.json",revision=revision)).read_text())
    if shape!=JOB["shapes"][part]:
        raise RuntimeError("公开权重的结构与登记不符")
    arrays|={f"{part}/{n}":v for n,v in load_file(hf_hub_download(repo,"model.safetensors",revision=revision)).items()}
np.savez(code/"public.npz",**arrays)
count=torch.cuda.device_count(); print("显卡",count,torch.__version__)
if count<2:
    raise RuntimeError("需要 T4 x2，未开始训练")
def both(*extra):
    runs=[subprocess.Popen([sys.executable,"-W","ignore",str(code/"run.py"),name,str(code),str(OUT),str(hits[0]),*extra],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i))) for i,name in enumerate(JOB["tasks"])]
    if any([r.wait() for r in runs]):
        raise RuntimeError("任务失败，见上方日志")
both("speed")
hours=max(json.loads(p.read_text())["hours"] for p in OUT.glob("speed-*.json"))
print("两张卡并行，上限估计",round(hours,2),"小时，限额",LIMIT_HOURS)
if APPROVE_TRAINING is not True:
    print("训练锁开启，只完成测速。")
elif hours>LIMIT_HOURS:
    raise RuntimeError("超出登记的时间上限，未开始训练")
else:
    both()
    target=OUT/"kronos-output.zip"
    with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.glob("kronos-*.*")):
            if f!=target: z.write(f,f.name)
    print("全部完成",hashlib.sha256(target.read_bytes()).hexdigest())
"""


def plan(c: dict, cutoff: str) -> dict:
    dev, made = c["development"], c["production"]
    weeks = job.anchors(dev["first_test"], dev["last_test"])
    guard(weeks[-1]["target_end"], v2_config())
    recent = [a for a in job.anchors(made["train_end"], "2030-12-31") if made["train_end"] <= a["cutoff"] <= cutoff]
    return dict(
        development=dict(train_end=dev["train_end"], anchors=weeks, kinds=list(KINDS)),
        production=dict(train_end=made["train_end"], anchors=recent, kinds=["tuned"]),
    )


def prepare(source: str, cutoff: str, shapes: dict, approve: bool = False, limit_hours: float = 6.0) -> Path:
    """复用已上传的行情包（source 为其任务校验码），只生成新的 Notebook。"""
    data = job.find_job(source)
    c = options()
    here = Path(__file__).parent
    task = dict(
        kind="kronos-tune",
        config=c,
        public={k: settings()["kronos"][k] for k in ("model", "model_revision", "tokenizer", "tokenizer_revision", "commit")},
        shapes=shapes,
        source=source,
        code_hash=code_hash(),
        data_sha256=data["data_sha256"],
        tasks=plan(c, cutoff),
        modules={n: (here / n).read_text(encoding="utf8") for n in PORTABLE},
    )
    task["job_sha256"] = digest(task)
    root = job.folder() / "kaggle" / task["job_sha256"][:16]
    if not (root / "job.json").exists():
        write_once(root / "job.json", task)
    book = job.notebook(
        f"# 逐根 15 分钟 K 线 · Kronos 微调 · {cutoff}\n仅限私有使用，需要联网下载公开权重。先测速，超出上限不训练。",
        [
            f"APPROVE_TRAINING = {bool(approve)}\nLIMIT_HOURS = {float(limit_hours)}",
            "JOB_JSON=" + repr(json.dumps(task)),
            "SCRIPT=" + repr(SCRIPT),
            RUN,
        ],
    )
    (root / "kronos-tune.ipynb").write_text(json.dumps(book, ensure_ascii=False), encoding="utf8")
    return root


def weights(data: bytes, shapes: dict):
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return kronos.restore({k: z[k] for k in z.files}, shapes)


def restore(source: Path) -> list[str]:
    """核对清单、预测周与校验码后导入。已有结果不覆盖。"""
    done = []
    with zipfile.ZipFile(source) as z:
        for name in sorted(n for n in z.namelist() if n.endswith(".json") and n.startswith("kronos-")):
            result = json.loads(z.read(name))
            detail = job.find_job(result["job_sha256"])
            task = detail["tasks"].get(result["task"])
            if task is None or result["train_end"] != task["train_end"] or name != f"kronos-{result['task']}.json":
                raise ValueError("结果与任务清单不符")
            keys = ("cutoff", "target_end", "days")
            if set(result["weeks"]) != set(task["kinds"]) or any([{k: w[k] for k in keys} for w in v] != task["anchors"] for v in result["weeks"].values()):
                raise ValueError("预测周与任务清单不符")
            data = z.read(name.replace(".json", ".npz"))
            if hashlib.sha256(data).hexdigest() != result["weights_sha256"]:
                raise ValueError("权重校验码不符")
            weights(data, detail["shapes"])
            if result["task"] == "production":
                path = job.folder() / "kronos" / task["train_end"]
            else:
                path = job.folder() / "dev" / result["job_sha256"][:16] / result["task"]
            write_once(path.with_suffix(".json"), result | dict(code_hash=detail["code_hash"], config=detail["config"], shapes=detail["shapes"]))
            path.with_suffix(".npz").write_bytes(data)
            done.append(result["task"])
    return done


def predict(cutoff: str) -> Path:
    """用已导入的微调权重在 CPU 上生成下周 K 线。不训练、不联网。"""
    w = service.week(cutoff)
    found = [p for p in (job.folder() / "kronos").glob("*.json") if p.stem <= cutoff]
    if not found:
        raise ValueError("没有训练截止日不晚于该周的 Kronos 微调权重")
    source = max(found)
    meta, data = service.read(source), source.with_suffix(".npz").read_bytes()
    c = meta["config"]
    if meta["code_hash"] != code_hash() or any(c[k] != options()[k] for k in ("past_bars", "decode")):
        raise ValueError("模型包与当前代码或配置不符")
    if hashlib.sha256(data).hexdigest() != meta["weights_sha256"]:
        raise ValueError("权重校验码不符")
    view = net.Panel(panel(cutoff, assets=False), settings())
    part = target(view, service.at(view, cutoff), w["days"])
    windows = kronos.Windows(view.raw, c["past_bars"], c["steps"], c["decode"]["clip"])
    bars, stamp = windows.anchor(part.start, part.stop - part.start)
    o = c["decode"]
    made = kronos.rollout(*weights(data, meta["shapes"]), bars, stamp, o["samples"], o["seed"], o, True)
    record = service.base_record(view, w, "kronos_tuned", decode.choose(made))
    record.update(trained_to=meta["train_end"], weights_sha256=meta["weights_sha256"])
    return service.archive(record)


def paired(tuned: list[dict], zero: list[dict], lags: int) -> dict:
    """微调减原版的逐周改善（正数表示微调更好）。"""
    out = {}
    for name, (key, sign) in dict(振幅=("range", -1), 成交量=("volume", -1), 收盘路径=("close", -1), 涨跌颜色=("color", 1)).items():
        gain = np.array([sign * (a[key] - b[key]) for a, b in zip(tuned, zero, strict=True)])
        half = 1.959964 * float(np.sqrt(hac(gain, lags)[0, 0]))
        out[name] = dict(
            tuned=float(np.mean([r[key] for r in tuned])),
            zero=float(np.mean([r[key] for r in zero])),
            gain=float(gain.mean()),
            ci95=[float(gain.mean() - half), float(gain.mean() + half)],
            better_weeks=int((gain > 0).sum()),
            passed=bool(gain.mean() - half > 0),
        )
    return out


def development(checksum: str) -> dict:
    """2019–2023 成对比较。公开权重的预训练语料覆盖这段历史，只能比较微调前后，不能证明预测力。"""
    detail = job.find_job(checksum)
    result = service.read(job.folder() / "dev" / checksum[:16] / "development.json")
    for w in result["weeks"]["tuned"]:
        guard(w["target_end"], v2_config())
    cfg = settings()
    view = net.Panel(panel(result["weeks"]["tuned"][-1]["target_end"], cfg, assets=False), cfg)
    rows = {}
    for kind in KINDS:
        rows[kind] = []
        for w in result["weeks"][kind]:
            d = service.at(view, w["cutoff"])
            part = target(view, d, w["days"])
            rows[kind].append(measure(w["candles"], view.raw["values"][0][:, part], view.ok[0, part], references(view, d, w["days"])))
    lags = cfg["score"]["hac_lags"]
    compare = paired(rows["tuned"], rows["zero"], lags)
    return dict(
        job_sha256=checksum,
        trained_to=detail["tasks"]["development"]["train_end"],
        weeks=len(rows["tuned"]),
        improved=bool(compare["振幅"]["passed"] and compare["成交量"]["passed"]),
        tuned_vs_zero=compare,
        tuned=summarize(rows["tuned"], lags),
        zero=summarize(rows["zero"], lags),
        training={k: result["info"][k] for k in ("epochs", "windows")} | dict(seconds=result["seconds"]),
    )
