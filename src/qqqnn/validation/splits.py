"""滚动前推切分（walk-forward），带 purge/embargo 和保留集锁。

对每个测试年份 Y：
- 训练集：标签窗口（到 next_anchor）在 Y 年开始之前就已结束的周，再额外空出 embargo 周
- 验证集：训练集末尾 inner_val_weeks 周（用于早停），同样与训练主体之间做 purge
- 测试集：锚点在 Y 年内的周
- 保留集（holdout_start 之后）默认不进入任何测试集
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class Fold:
    name: str
    train: pd.DatetimeIndex
    val: pd.DatetimeIndex
    test: pd.DatetimeIndex


class HoldoutLockedError(RuntimeError):
    pass


def _train_val(next_anchor: pd.Series, before: pd.Timestamp, embargo: int, inner_val: int):
    """标签窗口在 before 之前结束的样本，拆成训练主体 + 验证尾部。"""
    usable = next_anchor[next_anchor < before].index
    if embargo:
        usable = usable[:-embargo]
    val = usable[-inner_val:]
    train_part = next_anchor.loc[usable]
    train = train_part[train_part < val[0]].index  # purge：训练标签不能伸进验证期
    return train, val


def rows_per_week(Y: pd.DataFrame) -> int:
    """日度样本（Y 里有目标期长度 h）每周约 5 行，embargo、验证集长度按行数换算；周度样本为 1。"""
    return 5 if "h" in Y.columns else 1


def walk_forward(Y: pd.DataFrame, cfg: dict, unlock_holdout: bool = False) -> list[Fold]:
    v = cfg["validation"]
    k = rows_per_week(Y)
    holdout = pd.Timestamp(v["holdout_start"])
    last_year = v["last_test_year"]
    if unlock_holdout:
        last_year = int(Y.index[-1].year)
    folds = []
    for year in range(v["first_test_year"], last_year + 1):
        start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
        test = Y.index[(Y.index >= start) & (Y.index < end)]
        if not unlock_holdout:
            test = test[Y.loc[test, "next_anchor"] < holdout]
        if len(test) == 0:
            continue
        train, val = _train_val(Y["next_anchor"], start, v["embargo_weeks"] * k, v["inner_val_weeks"] * k)
        folds.append(Fold(str(year), train, val, test))
    return folds


def live_fold(Y: pd.DataFrame, pred_anchor: pd.Timestamp, cfg: dict) -> Fold:
    """正式预测用：用全部已知标签训练（含保留集期间，这是允许的），预测 pred_anchor 那一周。"""
    v = cfg["validation"]
    train, val = _train_val(Y["next_anchor"], pred_anchor + pd.Timedelta(days=1), 0,
                            v["inner_val_weeks"] * rows_per_week(Y))
    return Fold("live", train, val, pd.DatetimeIndex([pred_anchor]))


def assert_no_holdout(index: pd.DatetimeIndex, cfg: dict) -> None:
    if (index >= pd.Timestamp(cfg["validation"]["holdout_start"])).any():
        raise HoldoutLockedError("评估集触碰了锁定的保留集；如确需评估，请加 --unlock-holdout 并登记 DECISIONS.md")


def weekly_walk_forward(Y: pd.DataFrame, cfg: dict, start: str, end: str) -> list[Fold]:
    """逐周前推：每个测试周 t 一折，训练/验证用 t 收盘时已知的全部标签（与每周按钮的正式训练一致）。

    只取 [start, end] 内、且标签窗口在保留集之前结束的周。
    """
    v = cfg["validation"]
    holdout = pd.Timestamp(v["holdout_start"])
    weeks = Y.index[(Y.index >= pd.Timestamp(start)) & (Y.index <= pd.Timestamp(end))]
    weeks = weeks[Y.loc[weeks, "next_anchor"] < holdout]
    folds = []
    for t in weeks:
        train, val = _train_val(Y["next_anchor"], t + pd.Timedelta(days=1), 0, v["inner_val_weeks"])
        folds.append(Fold(str(t.date()), train, val, pd.DatetimeIndex([t])))
    return folds
