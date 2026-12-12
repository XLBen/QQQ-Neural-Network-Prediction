"""版本、不可变记录和权限边界。"""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import pandas as pd
import yaml

from qqqnn.config import CONFIG_DIR, ROOT, load_config


def config():
    settings = yaml.safe_load((CONFIG_DIR / "v2.yaml").read_text(encoding="utf8"))
    base = load_config()
    settings["symbol"] = (base.get("target") or base["data"]["intraday"])["symbol"]
    settings["holdout"] = min(str(base["validation"]["holdout_start"]), settings["holdout"])
    return settings


def results():
    return ROOT / load_config()["paths"]["results"]


def digest(value):
    if isinstance(value, dict) and "training_enabled" in value:
        value = {k: v for k, v in value.items() if k not in {"training_enabled", "release_enabled"}}
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def guard(end, cfg):
    if pd.isna(pd.Timestamp(end)) or pd.Timestamp(end) >= pd.Timestamp(cfg["holdout"]):
        raise PermissionError("保留集锁定，禁止跨界评分或开发拟合")


def require_training(cfg):
    if cfg.get("training_enabled") is not True or config()["training_enabled"] is not True:
        raise PermissionError("尚未批准训练，未读取行情或创建任务")


REQUIRED = {
    "schema",
    "model_id",
    "cutoff",
    "train_end",
    "config_hash",
    "feature_hash",
    "data_hash",
    "git_sha",
    "seed",
    "calendar_version",
}


def validate(meta, cfg):
    if not REQUIRED <= meta.keys() or any(meta[k] in ("", None) for k in REQUIRED):
        raise ValueError("缺少版本信息")
    if (
        meta["schema"] != 2
        or meta["config_hash"] != digest(cfg)
        or meta["seed"] != cfg["seed"]
        or pd.Timestamp(meta["train_end"]) > pd.Timestamp(meta["cutoff"])
    ):
        raise ValueError("版本、配置或训练截止时间不匹配")


def write_once(path: Path, obj):
    """同卷硬链接原子发布，目标存在时绝不替换。"""
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.link(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)
