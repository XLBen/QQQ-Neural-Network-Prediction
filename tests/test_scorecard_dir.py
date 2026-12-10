"""方向显著性：McNemar p 值的基本性质。"""

import pandas as pd

from qqqnn.validation.scorecard import dir_pvalue


def test_dir_pvalue():
    y = pd.Series([1, 0, 0, 0, 0, 0, 0, 0, 1, 1])
    p_all_up = pd.Series([0.6] * 10)
    assert dir_pvalue(p_all_up, y) == 1.0  # 和永远猜涨完全一样
    good = pd.Series([0.6, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.6, 0.6])
    assert dir_pvalue(good, y) < 0.01  # 判跌的 7 周全对
    bad = pd.Series([0.4, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.4, 0.4])
    assert dir_pvalue(bad, y) == 1.0  # 判跌的 3 周全错
