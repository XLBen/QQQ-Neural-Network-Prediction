"""前端的模型目录与成绩汇总：哪些模型在用、哪些已归档、各自成绩如何。只读，不训练也不预测。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from qqqnn.candles import job
from qqqnn.candles.service import read
from qqqnn.config import CONFIG_DIR, ROOT
from qqqnn.v2 import service as v2

# 指标 → (对照叫什么, 是否按对数误差换算成百分比)
MEASURES = {
    "振幅": ("近 20 日均值", True),
    "成交量": ("近 20 日均值", True),
    "收盘路径": ("画一条平线", False),
    "涨跌颜色": ("永远猜涨", False),
}


def load() -> dict:
    """返回 {active: {标识: 说明}, archived: {标识: 说明}}，顺序与配置文件一致。"""
    raw = yaml.safe_load((CONFIG_DIR / "catalog.yaml").read_text(encoding="utf-8"))
    models, active = raw["models"], raw["active"]
    for name, item in models.items():
        if (name in active) == ("archived" in item):
            raise ValueError(f"{name} 必须二选一：列入 active，或写明 archived 日期")
    return dict(
        active={k: models[k] for k in active},
        archived={k: v for k, v in models.items() if k not in active},
    )


def retrain_weeks() -> int:
    return int(yaml.safe_load((CONFIG_DIR / "catalog.yaml").read_text(encoding="utf-8"))["retrain_weeks"])


def tests() -> dict[str, dict]:
    """两个在用模型（及 Kronos 原版）在 2019–2023 的成绩。没有报告的模型不出现。"""
    out = {}
    path = ROOT / "reports" / "candles-metrics.json"
    if path.is_file():
        data = read(path)
        out["candlenet"] = data["candlenet"] | dict(years=data["years"])
    path = ROOT / "reports" / "kronos-metrics.json"
    if path.is_file():
        data = read(path)
        out["kronos_tuned"], out["kronos"] = data["tuned"], data["zero"]
    return out


def verdict(check: dict) -> str:
    """改善的 95% 区间整段大于 0 才算更准，整段小于 0 算更差，其余都是分不出。"""
    low, high = check["ci95"]
    return "更准" if low > 0 else "更差" if high < 0 else "分不出"


def live_scores(names: dict[str, str]) -> pd.DataFrame:
    """已走完的实盘周复盘，一行一个模型一周。补算周从不进入这里。"""
    rows = []
    for path in sorted((job.folder() / "reviews").glob("*/*.json"), reverse=True):
        m = read(path)
        rows.append({"截止日": path.parent.name, "模型": names.get(path.stem, path.stem)} | m)
    return pd.DataFrame(rows)


def v2_scores(root: Path) -> tuple[list[dict], int]:
    """v2 的逐周成绩与读不了的份数。筛选规则同 v2 服务，但代码版本只核对一次，否则几百份文件要十几秒。"""
    cfg = v2.config()
    current = (4, v2._version(), v2.digest(cfg))
    rows, broken = [], 0
    for path in sorted((root / "v2" / "scores").glob("*/*.json"), reverse=True):
        if path.parent.name >= cfg["holdout"]:
            continue
        try:
            record = read(path)
            v2.guard(record["target_end"], cfg)
            if (record.get("scorer_version"), record.get("feature_hash"), record.get("config_hash")) == current:
                rows += [record, *record.get("references", [])]
        except (ValueError, TypeError, OSError, KeyError, PermissionError, AttributeError):
            broken += 1
    return rows, broken


def backtests(path: Path | None = None) -> pd.DataFrame:
    """v1 时期每次回测的记录，最新在前。"""
    path = path or ROOT / "results" / "experiments.csv"
    keep = {
        "time": "时间", "model": "模型", "period": "检验年份", "n_weeks": "样本数", "dir_hit": "方向命中",
        "dir_hit_base": "永远猜涨", "vol_mae_log": "波动率误差", "auc_crash": "大跌 AUC", "notes": "备注",
    }
    frame = pd.read_csv(path)[list(keep)].rename(columns=keep)
    return frame.iloc[::-1].reset_index(drop=True)
