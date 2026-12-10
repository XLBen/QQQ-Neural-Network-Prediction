"""本地 parquet 缓存：data/raw/<source>/<name>.parquet。"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from qqqnn.config import path


def _file(cfg: dict, source: str, name: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
    d = path(cfg, "data_raw") / source
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{safe}.parquet"


def save(cfg: dict, source: str, name: str, df: pd.DataFrame) -> None:
    df.to_parquet(_file(cfg, source, name))


def load(cfg: dict, source: str, name: str) -> pd.DataFrame | None:
    f = _file(cfg, source, name)
    return pd.read_parquet(f) if f.exists() else None


def merge_save(cfg: dict, source: str, name: str, new: pd.DataFrame) -> pd.DataFrame:
    """与已有缓存合并（新数据覆盖旧数据的同一时间戳），用于累积 5 分钟数据。"""
    old = load(cfg, source, name)
    if old is not None and not old.empty:
        new = pd.concat([old, new])
        new = new[~new.index.duplicated(keep="last")].sort_index()
    save(cfg, source, name, new)
    return new
