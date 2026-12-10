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
