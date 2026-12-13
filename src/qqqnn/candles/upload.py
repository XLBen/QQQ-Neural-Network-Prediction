"""把新的预测与复盘存档提交并推送到 GitHub。只碰存档目录，不带上任何其他改动，从不强推。"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from pathlib import Path

from qqqnn.config import ROOT

ARCHIVES = ("results/candles/live", "results/candles/backfill", "results/candles/reviews")
TIMEOUT = 120


def git(root: Path, *args: str) -> str:
    """运行一条 git 命令。后台没有人能输密码，所以禁止弹出登录提示，直接报错。"""
    env = os.environ | dict(GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")
    done = subprocess.run(
        ["git", *args], cwd=root, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=TIMEOUT
    )
    if done.returncode:
        lines = (done.stderr or done.stdout).strip().splitlines()
        raise RuntimeError(lines[0] if lines else f"git {args[0]} 失败")
    return done.stdout


def names(text: str) -> list[str]:
    return [x for x in text.split("\0") if x]


def archived(path: str) -> bool:
    return path.endswith(".json") and path.startswith(tuple(f"{d}/" for d in ARCHIVES))


def upload(log: Callable[[str], None] = print, root: Path = ROOT) -> None:
    """只提交新增的存档（存档不可改，已有文件的改动不会被提交），再推送当前分支。"""
    git(root, "rev-parse", "--abbrev-ref", "@{u}")  # 没有对应的远端分支时在这里停下
    git(root, "fetch", "--quiet")
    if int(git(root, "rev-list", "--count", "HEAD..@{u}")):
        raise RuntimeError("GitHub 上有本机没有的提交，请先合并再上传")
    # 推送会带上所有未推送的提交。里面有存档以外的内容时不替用户做主。
    extra = [p for p in names(git(root, "log", "-z", "--format=", "--name-only", "@{u}..HEAD")) if not archived(p.strip())]
    if extra:
        raise RuntimeError("本机还有未推送的其他提交，请先自己推送")
    fresh = names(git(root, "ls-files", "-z", "--others", "--exclude-standard", "--", *ARCHIVES))
    fresh += names(git(root, "diff", "--cached", "-z", "--name-only", "--diff-filter=A", "--", *ARCHIVES))
    fresh = sorted({p for p in fresh if archived(p)})
    if fresh:
        git(root, "add", "--", *fresh)
        weeks = "、".join(sorted({Path(p).parent.name for p in fresh}))
        git(root, "commit", "--quiet", "-m", f"每周更新：新增 {weeks} 的预测与复盘存档", "--only", "--", *fresh)
    if not int(git(root, "rev-list", "--count", "@{u}..HEAD")):
        log("  没有新存档需要上传")
        return
    git(root, "push", "--quiet")
    log(f"  已上传 {len(fresh)} 个新存档" if fresh else "  已补传上次没传成的存档")
