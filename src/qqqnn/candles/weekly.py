"""每周更新：一条命令补行情、复盘走完的周、给在用模型做下周预测。哪天运行都可以，做过的会跳过。"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from collections.abc import Callable

import pandas as pd

from qqqnn import catalog
from qqqnn.config import ROOT, load_config, path
from qqqnn.data import calendar, sources

from . import job, service, tune, upload

RUN = dict(candlenet=service.predict, kronos_tuned=tune.predict)
WEIGHTS = dict(candlenet="models", kronos_tuned="kronos")  # results/candles/ 下存放权重的目录

LOG = "candle_week.log"  # 页面上最近一次更新的输出，不入库
_lock = threading.Lock()
_child: subprocess.Popen | None = None


def due(now: pd.Timestamp) -> dict:
    """现在该有哪一周的预测：最近一个已收盘的交易周之后的那一周。"""
    anchor = calendar.complete_week_anchors(calendar.rule_trading_days(), now)[-1]
    w = service.week(str(anchor.date()))
    days = calendar.rule_trading_days()
    return w | dict(first=calendar.session_slots(days[days > anchor][0])[0])


def bars_index(cfg: dict) -> pd.DatetimeIndex:
    bars = sources.load_intraday(cfg)
    return pd.DatetimeIndex([]) if bars is None else pd.DatetimeIndex(bars.index)


def whole(day: pd.Timestamp, have: pd.DatetimeIndex) -> bool:
    """这一天收盘前最后一根 5 分钟线已经到了。盘中停牌造成的缺口不算没下全（2016 年以来有 6 天）。"""
    return calendar.session_slots(day)[-1] in have


def state(now: pd.Timestamp | None = None) -> dict:
    """行情、预测、复盘和模型各到哪一步。只读，页面和命令共用。"""
    now = now or pd.Timestamp(calendar.now_ny())
    have = bars_index(load_config())
    closed = calendar.complete_trading_days(calendar.rule_trading_days(), now)[-1]
    w = due(now)
    made, names = service.forecasts(w["cutoff"]), catalog.load()["active"]
    trained = {}
    for name in names:
        found = [p.stem for p in (job.folder() / WEIGHTS[name]).glob("*.json") if p.stem <= w["cutoff"]]
        trained[name] = max(found, default=None)
    waiting = [
        path.parent.name
        for path in sorted((job.folder() / "live").glob("*/*.json"))
        if not (job.folder() / "reviews" / path.parent.name / path.name).exists() and service.stage(service.read(path), now) == "已走完"
    ]
    known = [pd.Timestamp(t) for t in trained.values() if t]
    age = (pd.Timestamp(w["cutoff"]) - min(known)).days // 7 if known else None
    return w | dict(
        now=now,
        data_to=have.max() + pd.Timedelta(minutes=calendar.BAR_MIN) if len(have) else None,
        closed=closed,
        stale=not whole(closed, have),
        opened=now >= w["first"],
        forecasts={name: made[name]["kind"] if name in made else None for name in names},
        waiting=list(dict.fromkeys(waiting)),
        trained=trained,
        age=age,
        retrain=age is not None and age >= catalog.retrain_weeks(),
    )


def fetch(cfg: dict, log: Callable[[str], None]) -> None:
    """只更新主资产。其余 ETF 只在重训时用，由 candle-fetch 下载。"""
    sources.fetch_alpaca_intraday(cfg, log)
    sources.fetch_intraday(cfg, log)


def run(log: Callable[[str], None] = print, now: pd.Timestamp | None = None, publish: bool = False) -> list[str]:
    """依次更新行情、复盘、预测，publish 时再把新存档推送到 GitHub。某一步失败不影响其他步骤，返回没做成的事。"""
    failed = update(log, now)
    if publish:
        log("上传到 GitHub")
        try:
            upload.upload(log)
        except Exception as exc:  # noqa: BLE001 断网、未登录、有冲突都只报告；存档留在本机，下次再传
            failed.append("上传到 GitHub")
            log(f"  没做成：上传到 GitHub（{exc}）")
    return failed


def start() -> bool:
    """页面按钮：在后台跑一次更新并上传。已经在跑时不重复启动，返回 False。"""
    global _child
    with _lock:
        if running():
            return False
        env = os.environ | dict(PYTHONUTF8="1", PYTHONUNBUFFERED="1")
        with (path(load_config(), "results") / LOG).open("w", encoding="utf-8") as out:
            _child = subprocess.Popen(
                [sys.executable, "-m", "qqqnn.cli", "candle-week", "--publish"],
                cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
            )
        return True


def running() -> bool:
    return _child is not None and _child.poll() is None


def last() -> dict | None:
    """本次打开前端后最近一次更新：是否还在跑、是否全部做成、输出。"""
    if _child is None:
        return None
    code = _child.poll()
    text = (path(load_config(), "results") / LOG).read_text(encoding="utf-8", errors="replace")
    return dict(running=code is None, ok=code == 0, text=text)


def update(log: Callable[[str], None], now: pd.Timestamp | None) -> list[str]:
    failed = []
    names = {k: v["name"] for k, v in catalog.load()["active"].items()}

    def attempt(label: str, fn: Callable, *args):
        try:
            return fn(*args)
        except Exception as exc:  # noqa: BLE001 联网与读档的错误种类很多，这里统一报告
            failed.append(label)
            log(f"  没做成：{label}（{exc}）")
            return None

    log("1/3 更新行情")
    attempt("更新行情", fetch, load_config(), log)

    # 复盘和预测写入后都不能改，缺最后几根就动手会把错误的收盘价永久留下。
    now = now or pd.Timestamp(calendar.now_ny())
    have = bars_index(load_config())
    closed = calendar.complete_trading_days(calendar.rule_trading_days(), now)[-1]
    log("2/3 复盘已走完的实盘周")
    if whole(closed, have):
        done = attempt("复盘", service.review, now)
        if done is not None:
            log("  " + ("、".join(done) if done else "没有新的可复盘"))
    else:
        failed.append("复盘")
        log(f"  {closed:%m/%d} 的行情还不完整，先不复盘。稍后再运行一次。")

    w = due(now)
    log(f"3/3 预测 {w['first']:%m/%d} – {pd.Timestamp(w['target_end']):%m/%d}")
    made = service.forecasts(w["cutoff"])
    todo = [k for k in names if k not in made]
    for name in names:
        if name in made:
            log(f"  {names[name]}：已有{'盘前存档' if made[name]['kind'] == 'live' else '补算'}，跳过")
    if todo and not whole(pd.Timestamp(w["cutoff"]), have):
        log(f"  {w['cutoff']} 的行情还不完整，先不预测。稍后再运行一次。")
        return [*failed, *(f"{names[k]} 预测" for k in todo)]
    for name in todo:
        path = attempt(f"{names[name]} 预测", RUN[name], w["cutoff"])
        if path:
            late = service.read(path)["kind"] != "live"
            log(f"  {names[name]}：已生成{'（开盘后才做，只算补算，不计成绩）' if late else '，盘前存档'}")
    return failed
