"""特征注册表。

每个特征是一个函数：输入「日度面板」（名称 -> 按交易日对齐的序列），输出一条日度序列。
函数内部只能用 rolling / shift 等「只看过去」的运算，这是防泄漏的第一道防线；
tests/test_leakage.py 会自动检查所有已注册特征。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

Panel = dict[str, pd.Series]


@dataclass(frozen=True)
class Feature:
    name: str
    deps: tuple[str, ...]
    description: str
    func: Callable[[Panel], pd.Series]


FEATURES: dict[str, Feature] = {}


def feature(name: str, deps: list[str], description: str):
    def deco(func: Callable[[Panel], pd.Series]):
        if name in FEATURES:
            raise ValueError(f"特征重名：{name}")
        FEATURES[name] = Feature(name, tuple(deps), description, func)
        return func

    return deco


# —— 常用的「只看过去」运算 ——

def log_ret(s: pd.Series, n: int) -> pd.Series:
    return np.log(s / s.shift(n))


def rel_ret(a: pd.Series, b: pd.Series, n: int) -> pd.Series:
    """a 相对 b 的 n 日超额对数收益。"""
    return log_ret(a, n) - log_ret(b, n)


def rolling_z(s: pd.Series, window: int = 252, min_periods: int = 126) -> pd.Series:
    m = s.rolling(window, min_periods=min_periods).mean()
    sd = s.rolling(window, min_periods=min_periods).std()
    return (s - m) / sd
