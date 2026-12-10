"""训练进度记录：每次运行一个目录 results/runs/<run_id>/。

- progress.jsonl：逐条追加的事件（epoch 损失、折完成、日志）
- status.json：当前阶段与整体进度（前端轮询它来画进度条）

训练进程只写，前端只读，二者互不依赖。
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

from qqqnn.config import path


class Tracker:
    def __init__(self, cfg: dict, kind: str):
        self.run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{kind}"
        self.dir = path(cfg, "results") / "runs" / self.run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self._progress = (self.dir / "progress.jsonl").open("a", encoding="utf-8")
        self.status(stage="启动", done=False, pid=os.getpid())

    def log(self, **event) -> None:
        event["t"] = datetime.now().isoformat(timespec="milliseconds")
        self._progress.write(json.dumps(event, ensure_ascii=False, default=float) + "\n")
        self._progress.flush()

    def message(self, text: str) -> None:
        print(text, flush=True)
        self.log(kind="message", text=text)

    def status(self, **fields) -> None:
        f = self.dir / "status.json"
        cur = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        cur.update(fields, updated=datetime.now().isoformat(timespec="seconds"))
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(cur, ensure_ascii=False, default=float), encoding="utf-8")
        tmp.replace(f)

    def close(self, ok: bool = True, error: str | None = None) -> None:
        self.status(done=True, ok=ok, error=error, stage="完成" if ok else "失败")
        self._progress.close()


class NullTracker:
    """测试或不需要记录时使用。"""

    run_id = "null"

    def log(self, **event) -> None: ...
    def message(self, text: str) -> None: ...
    def status(self, **fields) -> None: ...


def list_runs(cfg: dict) -> list[Path]:
    d = path(cfg, "results") / "runs"
    return sorted([p for p in d.iterdir() if p.is_dir()], reverse=True) if d.exists() else []


def read_progress(run_dir: Path) -> list[dict]:
    f = run_dir / "progress.jsonl"
    if not f.exists():
        return []
    out = []
    for line in f.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # 正在写入的最后一行可能不完整
    return out


def read_status(run_dir: Path) -> dict:
    f = run_dir / "status.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    except json.JSONDecodeError:
        return {}


class SubTracker:
    """把一个子阶段的 0–1 进度映射到整体进度的 [lo, hi] 区间，其余调用原样转发。

    用于多阶段任务（如逐周实验先挑污染强度、再正式回放），让前端进度条单调前进而不是每个阶段从 0 重来。
    """

    def __init__(self, parent, lo: float, hi: float):
        self.parent, self.lo, self.hi = parent, lo, hi
        self.run_id = getattr(parent, "run_id", "null")
        self.dir = getattr(parent, "dir", None)

    def log(self, **event) -> None:
        self.parent.log(**event)

    def message(self, text: str) -> None:
        self.parent.message(text)

    def status(self, **fields) -> None:
        if "progress" in fields and fields["progress"] is not None:
            fields["progress"] = self.lo + (self.hi - self.lo) * float(fields["progress"])
        self.parent.status(**fields)


class WorkerTracker:
    """并行子进程里用的记录器：只往同一个 progress.jsonl 追加事件（每行一次写入，追加模式下不会互相截断），
    不改 status.json（整体进度由主进程统一更新）。"""

    def __init__(self, run_dir: Path | None):
        self.run_id = run_dir.name if run_dir else "null"
        self.dir = None  # 子进程不写结果文件
        self._f = (run_dir / "progress.jsonl").open("a", encoding="utf-8") if run_dir else None

    def log(self, **event) -> None:
        if self._f is None:
            return
        event["t"] = datetime.now().isoformat(timespec="milliseconds")
        self._f.write(json.dumps(event, ensure_ascii=False, default=float) + "\n")
        self._f.flush()

    def message(self, text: str) -> None:
        self.log(kind="message", text=text)

    def status(self, **fields) -> None: ...
