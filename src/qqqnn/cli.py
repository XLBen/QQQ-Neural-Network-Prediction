"""命令行入口：uv run qqq <命令>"""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime

import typer

from qqqnn.config import ROOT, load_config

app = typer.Typer(help="QQQ 神经网络预测", no_args_is_help=True)


@app.command()
def fetch():
    """下载/更新全部数据到 data/raw/。"""
    from qqqnn.data.sources import fetch_all

    fetch_all(load_config())


@app.command()
def backtest(
    model: list[str] = typer.Option(["mlp", "always_up", "logistic", "gbm"], help="要回测的模型，可多次指定"),
    unlock_holdout: bool = typer.Option(False, help="评估锁定的保留集（需先在 DECISIONS.md 登记）"),
    notes: str = typer.Option("", help="写入 experiments.csv 的备注"),
    pool: bool = typer.Option(None, "--pool/--no-pool", help="是否多资产联合训练（默认按配置）"),
):
    """滚动前推回测，结果追加到 results/experiments.csv。"""
    from qqqnn.data.calendar import now_ny
    from qqqnn.features.build import build_dataset
    from qqqnn.pipeline import run_backtest
    from qqqnn.tracking import Tracker

    cfg = load_config()
    pool = cfg["multi_asset"]["enabled"] if pool is None else pool  # 名字上标明实际用的训练方式
    tracker = Tracker(cfg, "backtest")
    try:
        run_backtest(cfg, model, tracker, build_dataset(cfg, now_ny()), unlock_holdout, notes,
                     suffix="[pool]" if pool else "", pool=pool)
        tracker.close(ok=True)
    except Exception as e:
        tracker.close(ok=False, error=repr(e))
        raise


@app.command()
def ablation(notes: str = typer.Option("ablation", help="写入 experiments.csv 的备注")):
    """对照实验：A 市场+宏观 / B 加政策代理 / C 再加隐变量 z。"""
    from qqqnn.data.calendar import now_ny
    from qqqnn.features.build import build_dataset
    from qqqnn.pipeline import run_ablation
    from qqqnn.tracking import Tracker

    cfg = load_config()
    tracker = Tracker(cfg, "ablation")
    try:
        run_ablation(cfg, tracker, build_dataset(cfg, now_ny()), notes)
        tracker.close(ok=True)
    except Exception as e:
        tracker.close(ok=False, error=repr(e))
        raise


@app.command()
def weekly(
    now: str = typer.Option(None, help="模拟的当前美东时间，如 2026-12-12T10:00（默认为真实时间）"),
    no_fetch: bool = typer.Option(False, help="不下载新数据，直接用本地缓存"),
):
    """每周流程：更新数据 → 复盘 → 训练 → 预测下一周 → 存档。"""
    from qqqnn.pipeline import run_weekly

    run_weekly(load_config(), datetime.fromisoformat(now) if now else None, fetch=not no_fetch)


@app.command(name="app")
def run_app(port: int = 8501):
    """启动前端。"""
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "Home.py"),
                    "--server.port", str(port), "--server.headless", "true"], check=False)


if __name__ == "__main__":
    app()
