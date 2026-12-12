"""只读原始缓存，写入独立、可审计的历史缺口补丁。"""

import numpy as np
import pandas as pd
import requests

from qqqnn.config import ROOT, load_config, secret

from .contracts import config, digest, guard, results, write_once

FIELDS = ["Open", "High", "Low", "Close", "Volume"]


def aggregate(minutes, existing, missing):
    """限定连续缺口，并核对两端完整的五分钟 OHLC。"""
    span = pd.Timedelta(minutes=5)
    if not len(missing) or not missing.equals(pd.date_range(missing[0], missing[-1], freq="5min")):
        raise ValueError("需要单个连续缺口")
    first, last = missing[0] - span, missing[-1] + span
    if (
        first not in existing.index
        or last not in existing.index
        or existing.index.intersection(missing).size
    ):
        raise ValueError("不允许覆盖或缺少边界")
    required = pd.date_range(first, last + pd.Timedelta(minutes=4), freq="min")
    if not minutes.index.is_unique or not required.isin(minutes.index).all():
        raise ValueError("一分钟记录不完整或重复")
    x = minutes.loc[required, FIELDS].astype(float)
    if (
        not np.isfinite(x.to_numpy()).all()
        or (x <= 0).any().any()
        or (x.Low > x[["Open", "Close"]].min(axis=1)).any()
        or (x.High < x[["Open", "Close"]].max(axis=1)).any()
    ):
        raise ValueError("一分钟价格或成交量无效")
    bars = x.resample("5min").agg(
        dict(Open="first", High="max", Low="min", Close="last", Volume="sum")
    )
    if not np.allclose(
        bars.loc[[first, last], FIELDS[:4]],
        existing.loc[[first, last], FIELDS[:4]],
        atol=0.0001,
        rtol=0,
    ):
        raise ValueError("相邻行情不匹配")
    return bars.loc[missing]


def _fetch(symbol, missing):
    key, sec = secret("ALPACA_API_KEY"), secret("ALPACA_SECRET_KEY")
    if not key or not sec:
        raise ValueError("未配置行情凭据")

    def utc(d):
        return d.tz_localize("America/New_York").tz_convert("UTC").isoformat()

    params = dict(
        symbols=symbol,
        feed="sip",
        adjustment="raw",
        timeframe="1Min",
        limit=1000,
        start=utc(missing[0] - pd.Timedelta(minutes=5)),
        end=utc(missing[-1] + pd.Timedelta(minutes=9)),
    )
    try:
        r = requests.get(
            "https://data.alpaca.markets/v2/stocks/bars",
            params=params,
            headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec},
            timeout=12,
            allow_redirects=False,
        )
        if r.status_code != 200:
            raise ValueError(f"行情响应 {r.status_code}")
        data = r.json()
    except requests.RequestException as exc:
        raise ValueError("行情连接失败，保留原缺口") from exc
    rows = data.get("bars", {}).get(symbol, [])
    if not rows or data.get("next_page_token"):
        raise ValueError("行情为空或分页不完整")
    df = pd.DataFrame(rows).rename(columns=dict(o="Open", h="High", l="Low", c="Close", v="Volume"))
    df.index = (
        pd.DatetimeIndex(pd.to_datetime(df["t"], utc=True))
        .tz_convert("America/New_York")
        .tz_localize(None)
    )
    return df[FIELDS]


def secondary(symbol, day):
    """只接受 Alpha Vantage 纽约本地时间、未复权、常规时段的 1 分钟导出。"""
    path = (
        ROOT
        / load_config()["paths"]["data_raw"]
        / "alpha_vantage"
        / f"{symbol}_{day.date()}_1min_raw.csv"
    )
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    df.columns = [name.lower() for name in df.columns]
    if not {"timestamp", "open", "high", "low", "close", "volume"} <= set(df.columns):
        raise ValueError("第二来源 CSV 列不完整")
    idx = pd.DatetimeIndex(pd.to_datetime(df.pop("timestamp")))
    if idx.tz is not None:
        idx = idx.tz_convert("America/New_York").tz_localize(None)
    if idx.hasnans or not (idx.normalize() == day).all():
        raise ValueError("第二来源日期不符")
    df.index = idx
    df.columns = [name.title() for name in df.columns]
    return df[FIELDS].sort_index()


def verify_sources(primary, other, existing, missing):
    a = aggregate(primary, existing, missing)
    b = aggregate(other, existing, missing)
    if not np.allclose(a[FIELDS[:4]], b[FIELDS[:4]], rtol=0, atol=0.0001):
        raise ValueError("两个来源的缺口 OHLC 冲突，拒绝使用")
    return a


def overlay(bars, dates, cfg, fetch=False):
    """缓存分钟明细，每次读取均重新聚合验证。仅显式 repair 命令发起请求。"""
    import json

    from .snapshot import _slots

    additions = []
    for date in cfg["quarantine"]:
        day = pd.Timestamp(date)
        if day not in dates:
            continue
        guard(day, cfg)
        slots = pd.DatetimeIndex(_slots(day))
        missing = slots.difference(bars.index)
        if not len(missing):
            continue
        path = results() / "v2" / "repairs" / cfg["symbol"] / f"{date}.json"
        conflict = path.with_suffix(".conflict.json")
        if conflict.exists():
            raise ValueError("该日期有冲突记录，需要复核")
        fresh = not path.exists()
        if fresh and not fetch:
            continue
        other = secondary(cfg["symbol"], day)
        if fresh:
            label = "Alpaca SIP 1Min raw"
            try:
                minutes = _fetch(cfg["symbol"], missing)
            except ValueError:
                if other is None:
                    raise
                minutes = other
                label = "Alpha Vantage CSV 1Min raw"
            raw = minutes.to_json(orient="split", double_precision=15, date_format="iso")
            record = dict(
                date=date,
                symbol=cfg["symbol"],
                source=label,
                cross_checked=other is not None and minutes is not other,
                secondary_hash=digest(other.to_json(orient="split", double_precision=15))
                if other is not None
                else None,
                retrieved_at=pd.Timestamp.now(tz="UTC").isoformat(),
                raw=raw,
                sha256=digest(raw),
            )
        else:
            record = json.loads(path.read_text("utf8"))
        if (
            record["date"] != date
            or record["symbol"] != cfg["symbol"]
            or record["sha256"] != digest(record["raw"])
        ):
            raise ValueError("补丁版本或摘要不符")
        body = json.loads(record["raw"])
        minutes = pd.DataFrame(
            body["data"], columns=body["columns"], index=pd.to_datetime(body["index"])
        )
        if other is not None:
            patch = verify_sources(minutes, other, bars, missing)
        else:
            patch = aggregate(minutes, bars, missing)
        if fetch and not fresh and record["source"].startswith("Alpha Vantage"):
            primary = _fetch(cfg["symbol"], missing)
            try:
                verify_sources(primary, minutes, bars, missing)
            except ValueError:
                write_once(conflict, dict(date=date, reason="独立行情与缓存不一致"))
                raise
        if fresh:
            write_once(path, record)
        additions.append(patch)
    return pd.concat([bars, *additions], verify_integrity=True).sort_index() if additions else bars


def repair():
    from .service import _snapshot

    cfg = config()
    outcomes = {}
    for key in cfg["quarantine"]:
        date = pd.Timestamp(key)
        guard(date, cfg)
        # 只读取缺口当日与相邻收盘，不让其他日期的失败阻塞本日。
        try:
            _snapshot(date, cfg | dict(start=key, quarantine=[key]), fetch_missing=True)
            outcomes[key] = "网格完整"
        except (OSError, ValueError, KeyError) as exc:
            outcomes[key] = str(exc)
    return outcomes
