"""v2 入口。只读状态、训练、开发预测和评分相互独立。"""

import json
import subprocess
import sys
from pathlib import Path

import typer

from qqqnn.config import ROOT, load_config
from qqqnn.v2 import service

app = typer.Typer(help="价格路径研究 v2 · 默认禁止训练与发布", no_args_is_help=True)


def execute(fn, *args):
    try:
        return fn(*args)
    except (PermissionError, ValueError, OSError, KeyError) as exc:
        typer.echo(f"未执行完成：{exc}", err=True)
        raise typer.Exit(2) from exc


@app.command()
def status():
    """只读查看配置与文件状态。"""
    typer.echo(json.dumps(service.status(), ensure_ascii=False, indent=2))


@app.command()
def fetch():
    """显式更新行情缓存，不训练。"""
    from qqqnn.data.sources import fetch_all

    fetch_all(load_config())


@app.command()
def train(day: str, model: str):
    """仅在研究登记且训练锁明确解除后，单独拟合指定开发周。"""
    execute(service.train, day, model)


@app.command()
def predict(day: str, anchor: str, model: str):
    """只用已有 v2 包生成开发影子记录，不补训，不发布。"""
    execute(service.predict, day, anchor, model)


@app.command()
def truth(day: str, model: str):
    """仅生成已存在开发预测的分钟真值，不训练。"""
    execute(service.make_truth, day, model)


@app.command()
def score(truth: Path):
    """以指定的开发期真值 JSON 追加评分。"""
    execute(service.evaluate, truth)


@app.command(name="app")
def run_app(port: int = 8501):
    """启动只读研究前端。"""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(ROOT / "app" / "Home.py"),
            "--server.port",
            str(port),
            "--server.headless",
            "true",
        ],
        check=True,
    )


if __name__ == "__main__":
    app()
