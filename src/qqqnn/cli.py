"""命令行入口：uv run qqq <命令>"""

from __future__ import annotations

import json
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
    model: list[str] = typer.Option(["mlp_har", "always_up", "logistic", "gbm"], help="要回测的模型，可多次指定"),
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


@app.command("weekly-exp")
def weekly_exp(
    arm: str = typer.Option(..., help="W1 逐周微调 / W1G +闸门剪枝 / W2 先过拟合再加污染 / W3 随机标签对照"),
    notes: str = typer.Option("", help="写入 experiments.csv 的备注"),
):
    """逐周训练实验：底模 + 每周微调，写评分卡、逐周追踪表与网络快照（供训练视频）。"""
    from qqqnn.data.calendar import now_ny
    from qqqnn.pipeline import run_weekly_experiment
    from qqqnn.tracking import Tracker

    cfg = load_config()
    tracker = Tracker(cfg, "weeklyexp")
    try:
        run_weekly_experiment(cfg, arm, tracker, now_ny(), notes)
        tracker.close(ok=True)
    except Exception as e:
        tracker.close(ok=False, error=repr(e))
        raise


@app.command()
def render(
    run: str = typer.Option(..., help="逐周实验的 run 目录名（results/runs/ 下）"),
    fmt: str = typer.Option("both", "--format", help="16x9 / 9x16 / both"),
    frames_per_week: int = typer.Option(3, help="每周几帧（两周之间对权重插值）"),
):
    """把逐周训练实验渲染成训练回放视频（MP4），输出到 results/videos/。"""
    from qqqnn.config import path
    from qqqnn.tracking import Tracker
    from qqqnn.viz import video

    cfg = load_config()
    run_dir = path(cfg, "results") / "runs" / run
    tracker = Tracker(cfg, "render")
    meta = json.loads((run_dir / "experiment.json").read_text(encoding="utf-8"))
    tracker.status(**{k: meta[k] for k in ("data_start", "data_end") if k in meta})
    layouts = ["16x9", "9x16"] if fmt == "both" else [fmt]
    try:
        outs = []
        for k, lay in enumerate(layouts):
            out = path(cfg, "results") / "videos" / f"{run}_{lay}.mp4"
            tracker.status(stage=f"渲染 {lay}", progress=k / len(layouts), output=str(out))
            video.render(run_dir, out, lay, frames_per_week,
                         progress=lambda f, d, k=k, lay=lay: tracker.status(
                             stage=f"渲染 {lay}：{d.date()}", progress=(k + f) / len(layouts),
                             data_cursor=str(d.date())))
            outs.append(str(out))
            tracker.message(f"已生成 {out}")
        tracker.status(stage="完成", progress=1.0, outputs=outs, source_run=run)
        tracker.close(ok=True)
    except Exception as e:
        tracker.close(ok=False, error=repr(e))
        raise


@app.command("compare-groups")
def compare_groups(
    add: list[str] = typer.Option(..., help="候选特征组（configs/features.yaml），可多次指定"),
    notes: str = typer.Option("", help="写入 experiments.csv 的备注"),
):
    """特征组对照实验：基线 vs 逐个加入候选组 vs 全部加入（主模型）。"""
    from qqqnn.data.calendar import now_ny
    from qqqnn.pipeline import run_group_comparison
    from qqqnn.tracking import Tracker

    cfg = load_config()
    tracker = Tracker(cfg, "backtest")
    try:
        run_group_comparison(cfg, tracker, now_ny(), add, notes)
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


@app.command("tune-gates")
def tune_gates(stage: str = typer.Option("select", help="select（2013–2018 选冠军）或 confirm（2019–2023 确认）")):
    """神经元开关比例调参：输入闸门 L1 × 隐藏层剪枝阈值。每段只能跑一次，结果写 results/gate_tuning.json。"""
    from qqqnn.pipeline import run_gate_tuning
    from qqqnn.tracking import Tracker

    cfg = load_config()
    tracker = Tracker(cfg, "tunegates")
    try:
        out = run_gate_tuning(cfg, tracker, stage)
        tracker.close(ok=True)
    except Exception as e:
        tracker.close(ok=False, error=repr(e))
        raise
    typer.echo(out)


@app.command("model-card")
def model_card():
    """按每周流程的数据和固定超参数训练一次主模型，写出「网络里都有什么、各占多少」（不预测、不存档）。"""
    from qqqnn.pipeline import fit_model_card
    from qqqnn.tracking import Tracker

    cfg = load_config()
    tracker = Tracker(cfg, "modelcard")
    try:
        card = fit_model_card(cfg, tracker)
        tracker.close(ok=True)
    except Exception as e:
        tracker.close(ok=False, error=repr(e))
        raise
    if card:
        print(f"已写出 {tracker.dir / 'model_card.json'}：隐藏层 {card['hidden_sizes']} → 平均剩 {card['active']}")


@app.command()
def daily(
    now: str = typer.Option(None, help="模拟的当前美东时间，如 2026-12-11T17:00（默认为真实时间）"),
    no_fetch: bool = typer.Option(False, help="不下载新数据，直接用本地缓存"),
    retrain: bool = typer.Option(False, help="不管本周是否已训练，都重新训练一次"),
):
    """每天收盘后：更新数据 → 复盘 → （每周一次）重训 → 预测到本周最后一个交易日 → 存档。"""
    from qqqnn.pipeline import run_daily

    run_daily(load_config(), datetime.fromisoformat(now) if now else None, fetch=not no_fetch, retrain=retrain)


@app.command()
def weekly(
    now: str = typer.Option(None, help="模拟的当前美东时间"),
    no_fetch: bool = typer.Option(False, help="不下载新数据，直接用本地缓存"),
):
    """强制重训一次再预测（等同 daily --retrain）。"""
    from qqqnn.pipeline import run_daily

    run_daily(load_config(), datetime.fromisoformat(now) if now else None, fetch=not no_fetch, retrain=True)


@app.command(name="app")
def run_app(port: int = 8501):
    """启动前端。"""
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "Home.py"),
                    "--server.port", str(port), "--server.headless", "true"], check=False)


if __name__ == "__main__":
    app()
