"""读取 configs/*.yaml 与 .env。整个项目只通过这里拿配置。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"


def load_config() -> dict[str, Any]:
    """合并 base / model / features 三个配置文件。"""
    load_dotenv(ROOT / ".env")
    cfg = yaml.safe_load((CONFIG_DIR / "base.yaml").read_text(encoding="utf-8"))
    cfg["models"] = yaml.safe_load((CONFIG_DIR / "model.yaml").read_text(encoding="utf-8"))
    cfg["features"] = yaml.safe_load((CONFIG_DIR / "features.yaml").read_text(encoding="utf-8"))
    return cfg


def path(cfg: dict[str, Any], key: str) -> Path:
    """返回 paths 下某项的绝对路径，并确保目录存在。"""
    p = ROOT / cfg["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p


def secret(name: str) -> str | None:
    """读取密钥（只来自 .env 或环境变量，绝不写进代码或配置）。"""
    load_dotenv(ROOT / ".env")
    return os.environ.get(name) or None
