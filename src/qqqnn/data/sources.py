"""数据源。每个数据源是一个 fetch 函数，签名统一，结果写入本地缓存。

加新数据源：写一个 fetch_xxx(cfg) 函数，在 FETCHERS 里注册，再在 configs/base.yaml 里加配置。
"""

from __future__ import annotations

import io
import time
from collections.abc import Callable

import pandas as pd
import requests
import yfinance as yf

from qqqnn.config import secret
from qqqnn.data import calendar, store

NY = calendar.NY


def _yahoo_daily_one(ticker: str, start: str) -> pd.DataFrame:
    df = yf.download(ticker, start=start, interval="1d", auto_adjust=False, progress=False)
    if df is None or df.empty:
        raise RuntimeError(f"Yahoo 没有返回 {ticker} 的数据")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "date"
    return df[["Open", "High", "Low", "Close", "Adj Close", "Volume"]].dropna(subset=["Close"])


def fetch_yahoo_daily(cfg: dict, log: Callable[[str], None] = print) -> None:
    start = cfg["data"]["daily_start"]
    for ticker in cfg["data"]["yahoo_daily"]:
        for attempt in range(3):
            try:
                df = _yahoo_daily_one(ticker, start)
                store.save(cfg, "yahoo", ticker, df)
                log(f"Yahoo 日线 {ticker}: {len(df)} 行，截至 {df.index[-1].date()}")
                break
            except Exception as e:  # 网络抖动或限流时重试
                if attempt == 2:
                    log(f"⚠️ Yahoo 日线 {ticker} 失败：{e}")
                time.sleep(2 * (attempt + 1))


def fetch_fred(cfg: dict, log: Callable[[str], None] = print) -> None:
    for sid in cfg["data"]["fred"]:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
            df.columns = ["date", "value"]
            df["date"] = pd.to_datetime(df["date"])
            df["value"] = pd.to_numeric(df["value"], errors="coerce")
            df = df.dropna().set_index("date")
            store.save(cfg, "fred", sid, df)
            log(f"FRED {sid}: {len(df)} 行，截至 {df.index[-1].date()}")
        except Exception as e:
            log(f"⚠️ FRED {sid} 失败：{e}")


def fetch_defillama(cfg: dict, log: Callable[[str], None] = print) -> None:
    """DefiLlama 公开接口：稳定币总市值等（日度，UTC 0 点快照）。缓存格式与 FRED 相同（date → value）。"""
    for name, opts in cfg["data"].get("defillama", {}).items():
        try:
            r = requests.get(opts["url"], timeout=60)
            r.raise_for_status()
            rows = [(pd.Timestamp(int(x["date"]), unit="s"), x["totalCirculatingUSD"].get("peggedUSD"))
                    for x in r.json()]
            df = pd.DataFrame(rows, columns=["date", "value"]).dropna().set_index("date")
            store.save(cfg, "defillama", name, df)
            log(f"DefiLlama {name}: {len(df)} 行，截至 {df.index[-1].date()}")
        except Exception as e:
            log(f"⚠️ DefiLlama {name} 失败：{e}")


def _regular_session_ny(df: pd.DataFrame) -> pd.DataFrame:
    """时间索引统一为美东时间（无时区），只保留常规交易时段（configs/base.yaml 的 market）开始的 K 线。"""
    idx = pd.to_datetime(df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx
    df.index = idx.tz_convert(NY).tz_localize(None)
    df.index.name = "time"
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    minutes = df.index.hour * 60 + df.index.minute
    return df[(minutes >= calendar.OPEN_MIN) & (minutes < calendar.CLOSE_MIN)]


def _intraday_name(cfg: dict) -> str:
    return f"{cfg['target']['symbol']}_{cfg['data']['intraday']['interval']}"


def _alpaca_bars(cfg: dict, sym: str, start: pd.Timestamp, end: pd.Timestamp, adjustment: str,
                 log: Callable[[str], None]) -> list[dict]:
    """分页下载一个标的的 5 分钟 K 线，返回原始记录。"""
    a = cfg["data"]["alpaca"]
    url = f"{a['base_url']}/v2/stocks/{sym}/bars"
    params = {"timeframe": "5Min", "start": start.tz_convert("UTC").isoformat(), "end": end.isoformat(),
              "limit": 10000, "feed": a["feed"], "adjustment": adjustment, "sort": "asc"}
    headers = {"APCA-API-KEY-ID": secret("ALPACA_API_KEY"), "APCA-API-SECRET-KEY": secret("ALPACA_SECRET_KEY")}
    rows, pages = [], 0
    while True:
        for attempt in range(4):
            r = requests.get(url, params=params, headers=headers, timeout=60)
            if r.status_code == 429:  # 限流：稍等重试
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            break
        else:
            raise RuntimeError("Alpaca 持续限流，稍后重试")
        body = r.json()
        rows += body.get("bars") or []
        pages += 1
        if pages % 10 == 0:
            log(f"Alpaca 5 分钟 {sym}：已下载 {pages} 页，{len(rows)} 根")
        if not body.get("next_page_token"):
            return rows
        params["page_token"] = body["next_page_token"]


def _alpaca_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows).rename(columns={"t": "time", "o": "Open", "h": "High", "l": "Low",
                                            "c": "Close", "v": "Volume"})
    return _regular_session_ny(df.set_index(pd.to_datetime(df["time"], utc=True)))


def fetch_alpaca_universe(cfg: dict, log: Callable[[str], None] = print) -> None:
    """多资产（multi_asset.assets）的 5 分钟历史，按拆股调整，供逐根 K 线模型训练用。

    拆股会改写全部历史价格，所以每次整段重下，不做增量合并。不在 FETCHERS 里，需单独调用。
    """
    if not (secret("ALPACA_API_KEY") and secret("ALPACA_SECRET_KEY")):
        raise RuntimeError("未配置 Alpaca 密钥")
    a = cfg["data"]["alpaca"]
    start = pd.Timestamp(a["start"], tz=NY)
    end = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=a["delay_minutes"])
    for sym in cfg["multi_asset"]["assets"]:
        df = _alpaca_frame(_alpaca_bars(cfg, sym, start, end, "split", log))
        store.save(cfg, "intraday_split", f"{sym}_5m", df)
        log(f"Alpaca 5 分钟 {sym}（拆股调整）：{len(df)} 根，截至 {df.index[-1]}")


def fetch_alpaca_intraday(cfg: dict, log: Callable[[str], None] = print) -> None:
    """Alpaca 的 5 分钟历史（SIP 全市场成交，未复权），从本地缓存的最后时刻增量下载。

    需要 .env 中的 ALPACA_API_KEY / ALPACA_SECRET_KEY；没有密钥时跳过。
    免费账户不能请求最近 15 分钟的 SIP 数据，所以结束时间取 delay_minutes（configs/base.yaml）之前。
    """
    key, sec = secret("ALPACA_API_KEY"), secret("ALPACA_SECRET_KEY")
    if not (key and sec):
        log("未配置 Alpaca 密钥，跳过（只用 Yahoo 最近约 60 天的 5 分钟数据）")
        return
    a = cfg["data"]["alpaca"]
    sym = cfg["target"]["symbol"]
    old = store.load(cfg, "intraday", _intraday_name(cfg))
    start = pd.Timestamp(a["start"], tz=NY)
    if old is not None and len(old) and old.index.min() <= start.tz_localize(None) + pd.Timedelta(days=7):
        start = pd.Timestamp(old.index.max(), tz=NY) + pd.Timedelta(minutes=5)  # 已有完整历史：增量
    end = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=a["delay_minutes"])
    if start >= end:  # Yahoo 已补到比 Alpaca 允许的更晚：这次没有可请求的区间（否则 Alpaca 返回 403）
        log("Alpaca 5 分钟：没有新数据（本地已比延迟上限更新）")
        return
    rows = _alpaca_bars(cfg, sym, start, end, "raw", log)
    if not rows:
        log("Alpaca 5 分钟：没有新数据")
        return
    df = _alpaca_frame(rows)
    merged = store.merge_save(cfg, "intraday", _intraday_name(cfg), df)
    log(f"Alpaca 5 分钟 {sym}: 新增 {len(df)} 根，本地共 {len(merged)} 根，"
        f"{merged.index[0].date()} 至 {merged.index[-1]}")


def fetch_intraday(cfg: dict, log: Callable[[str], None] = print) -> None:
    """yfinance 的 5 分钟数据（最近约 60 天），补上 Alpaca 免费账户拿不到的最近一段，合并到同一缓存。"""
    c = cfg["data"]["intraday"]
    df = yf.download(
        cfg["target"]["symbol"], period=c["period"], interval=c["interval"],
        auto_adjust=False, prepost=False, progress=False,
    )
    if df is None or df.empty:
        log("⚠️ 5 分钟数据为空")
        return
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = _regular_session_ny(df)
    # 盘中运行时最后一根还在变动；已存的数据之后不会被覆盖，所以没收完的不能存。
    df = df[df.index + pd.Timedelta(minutes=calendar.BAR_MIN) <= pd.Timestamp(calendar.now_ny())]
    old = store.load(cfg, "intraday", _intraday_name(cfg))
    if old is not None and len(old):
        df = df[df.index > old.index.max()]  # 不覆盖已有的（更完整的 Alpaca）数据
    merged = store.merge_save(cfg, "intraday", _intraday_name(cfg), df)
    log(f"5 分钟数据 {cfg['target']['symbol']}: 本地共 {len(merged)} 根，截至 {merged.index[-1]}")


FETCHERS: dict[str, Callable[..., None]] = {
    "yahoo_daily": fetch_yahoo_daily,
    "fred": fetch_fred,
    "defillama": fetch_defillama,
    "alpaca_intraday": fetch_alpaca_intraday,  # 先下载长历史
    "intraday": fetch_intraday,                # 再用 Yahoo 补最近一段
}


def fetch_all(cfg: dict, log: Callable[[str], None] = print) -> None:
    for name, fn in FETCHERS.items():
        log(f"—— 拉取 {name} ——")
        fn(cfg, log)


def load_intraday(cfg: dict) -> pd.DataFrame | None:
    return store.load(cfg, "intraday", _intraday_name(cfg))
