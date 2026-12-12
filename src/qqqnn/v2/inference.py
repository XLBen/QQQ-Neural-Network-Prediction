"""连续周配对推断，Fieller 反演允许分裂或无界集合。"""

from math import sqrt
from statistics import NormalDist

import numpy as np


def hac(values, lags):
    x = np.asarray(values, float)
    n = len(x)
    if n < 2 or not np.isfinite(x).all():
        raise ValueError("周损失不足或无效")
    residual = x - x.mean(0)
    if np.isscalar(residual[0]):
        residual = residual[:, None]
    residual[:, np.ptp(x.reshape(n, -1), axis=0) == 0] = 0
    cov = residual.T @ residual
    m = min(lags, n - 1)
    for lag in range(1, m + 1):
        cross = residual[lag:].T @ residual[:-lag]
        cov += (1 - lag / (m + 1)) * (cross + cross.T)
    return cov / (n * n)


def fieller(mean, cov):
    """反演 (x-r*y)^2 <= z^2 Var(x-r*y)。端点用分数刻度，None 表示无穷。"""
    x, y = mean
    z = NormalDist().inv_cdf(0.975) ** 2
    a = y * y - z * cov[1, 1]
    b = -2 * (x * y - z * cov[0, 1])
    c = x * x - z * cov[0, 0]
    norm = max(abs(a), abs(b), abs(c))
    if norm:
        a, b, c = a / norm, b / norm, c / norm
    eps = 1e-13

    def out(kind, intervals):
        return dict(kind=kind, intervals=intervals)

    all_real = out("全实数", [[None, None]])
    empty = out("空集", [])
    if abs(a) < eps:
        if abs(b) < eps:
            return all_real if c <= 0 else empty
        k = float(-100 * c / b)
        return out("半无限", [[None, k]] if b > 0 else [[k, None]])
    disc = b * b - 4 * a * c
    if disc < -eps:
        return all_real if a < 0 else empty
    if abs(disc) < eps:
        disc = 0
    if disc == 0 and a < 0:
        return all_real
    lo, hi = sorted(float(50 * (-b + sgn * sqrt(disc)) / a) for sgn in (-1, 1))
    return out("有界", [[lo, hi]]) if a > 0 else out("分裂", [[None, lo], [hi, None]])


def tests(b, h, m, o, lags):
    pairs = np.column_stack([b - m, b - o, h - m])
    mean = pairs.mean(0)
    cov = hac(pairs, lags)

    def test(weights):
        d = float(mean @ weights)
        se = sqrt(max(0.0, float(weights @ cov @ weights)))
        return dict(gain=d, se=se, p=float(NormalDist().cdf(-d / se)) if se > 0 else None)

    return dict(
        fieller=fieller(mean[:2], cov[:2, :2]),
        against_b0=test(np.array([1.0, 0, 0])),
        against_b1=test(np.array([0.0, 0, 1.0])),
        target70=test(np.array([1.0, -0.7, 0]))
        if mean[1] > 1.96 * sqrt(max(0.0, cov[1, 1]))
        else None,
    )
