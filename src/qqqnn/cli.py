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
    except (ValueError, OSError, KeyError, RuntimeError, TypeError) as exc:
        typer.echo(f"未执行完成：{exc}", err=True)
        raise typer.Exit(2) from exc


@app.command()
def status():
    """只读查看配置与文件状态。"""
    typer.echo(json.dumps(service.status(), ensure_ascii=False, indent=2))


@app.command("kaggle-prepare")
def kaggle_prepare(
    day: str,
    model: str = "M1",
    first: str = typer.Option(None, help="可选首个周末锚点，按周批量打包"),
):
    """只在本地生成单文件 Notebook，不上传、不训练。"""
    from qqqnn.v2.kaggle import prepare

    typer.echo(str(execute(prepare, day, model, first)))


@app.command("kaggle-pair")
def kaggle_pair(day: str, first: str = typer.Option(None)):
    """生成 M1 与 B1 的共享拟合任务，默认只预检。"""
    from qqqnn.paired_job import prepare

    typer.echo(str(execute(prepare, day, first)))


@app.command("audit-23")
def audit_23():
    """复核 2021 至 2023 年方向、校准、尾部和网络净贡献。"""
    from qqqnn.audit23 import audit

    typer.echo(json.dumps(execute(audit), ensure_ascii=False, indent=2, allow_nan=False))


@app.command("compare-2023")
def compare_2023():
    """只读开发期归档，逐周比较在线修正与原始模型。"""
    from qqqnn.challenger import compare

    typer.echo(json.dumps(execute(compare), ensure_ascii=False, indent=2, allow_nan=False))


@app.command("candle-fetch")
def candle_fetch():
    """更新逐根 K 线所需的 5 分钟行情：主资产增量，其余 11 个 ETF 整段重下。"""
    from qqqnn.data import sources

    cfg = load_config()
    sources.fetch_alpaca_intraday(cfg)
    sources.fetch_intraday(cfg)
    execute(sources.fetch_alpaca_universe, cfg)


@app.command("candle-week")
def candle_week(publish: bool = typer.Option(False, help="最后把新存档提交并推送到 GitHub")):
    """每周更新：补行情 → 复盘走完的周 → 在用模型做下周预测。做过的会跳过，可重复运行。"""
    from qqqnn.candles import weekly

    failed = execute(weekly.run, typer.echo, None, publish)
    if failed:
        typer.echo(f"还有没做成的：{'、'.join(failed)}", err=True)
        raise typer.Exit(2)
    typer.echo("全部完成。")


@app.command("candle-prepare")
def candle_prepare(
    cutoff: str,
    approve: bool = typer.Option(False, help="Notebook 打开后直接训练；默认只预检"),
):
    """在本机打包 Kaggle 私有数据与 Notebook，不上传。"""
    from qqqnn.candles.job import prepare

    typer.echo(str(execute(prepare, cutoff, approve)))


@app.command("candle-import")
def candle_import(source: Path):
    """核对并导入 Kaggle 输出：candles-output.zip、kronos-output.zip，或 Kronos 的单周 json。"""
    from qqqnn.candles import job, tune
    from qqqnn.candles import service as candles

    if source.suffix == ".json":
        run = candles.import_kronos
    else:
        run = tune.restore if source.stem.startswith("kronos") else job.restore
    typer.echo(str(execute(run, source)))


@app.command("candle-predict")
def candle_predict(cutoff: str, model: str = "candlenet"):
    """用已导入的权重生成下周每根 15 分钟 K 线。model 可选 candlenet、kronos_tuned、copy。"""
    from qqqnn.candles import service as candles
    from qqqnn.candles import tune

    run = dict(candlenet=candles.predict, kronos_tuned=tune.predict, copy=candles.copy_week)
    if model not in run:
        raise typer.BadParameter("可选 candlenet、kronos_tuned 或 copy")
    typer.echo(str(execute(run[model], cutoff)))


@app.command("candle-review")
def candle_review():
    """给已走完的实盘周写复盘，不覆盖。"""
    from qqqnn.candles import service as candles

    typer.echo(f"已复盘：{execute(candles.review) or '无新的完整实盘周'}")


@app.command("candle-report")
def candle_report(job: str):
    """给导入的 2019–2023 开发期结果评分，写入 reports/candles-metrics.json。"""
    from qqqnn.candles import service as candles

    result = execute(candles.development, job)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    (ROOT / "reports" / "candles-metrics.json").write_text(text, encoding="utf8")
    typer.echo(text)


@app.command("kronos-prepare")
def kronos_prepare(
    source: str,
    cutoff: str,
    shapes: Path = typer.Option(..., help="公开权重的结构参数 json：tokenizer 与 predictor 两节"),
    approve: bool = typer.Option(False, help="测速通过后直接训练；默认只测速"),
    limit_hours: float = 6.0,
):
    """打包 Kronos 微调 Notebook。source 为已上传行情包的完整任务校验码。不上传。"""
    from qqqnn.candles import tune

    text = json.loads(shapes.read_text(encoding="utf8"))
    typer.echo(str(execute(tune.prepare, source, cutoff, text, approve, limit_hours)))


@app.command("kronos-report")
def kronos_report(job: str):
    """微调版与原版在 2019–2023 的成对比较，写入 reports/kronos-metrics.json。"""
    from qqqnn.candles import tune

    text = json.dumps(execute(tune.development, job), ensure_ascii=False, indent=2, allow_nan=False)
    (ROOT / "reports" / "kronos-metrics.json").write_text(text, encoding="utf8")
    typer.echo(text)


@app.command("kaggle-import")
def kaggle_import(source: Path):
    """核对版本并导入已下载的 JSON 模型包。"""
    from qqqnn.v2.kaggle import restore

    execute(restore, source)


@app.command("repair-gaps")
def repair_gaps():
    """仅补取已登记未知缺口的 SIP 一分钟数据，验证后写独立补丁。"""
    from qqqnn.v2.repair import repair

    typer.echo(f"缺口核验：{execute(repair)}")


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
