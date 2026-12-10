"""市场类特征：价格、波动率、领先板块、市场宽度、信用、汇率、商品。

所有特征都已平稳化（收益率、比值、Z 分数），不直接使用价格水平。
"""

from __future__ import annotations

import numpy as np

from qqqnn.features.registry import feature, log_ret, rel_ret, rolling_z

W = 5  # 一周 5 个交易日


# —— 目标资产自身（TARGET：预测 QQQ 时就是 QQQ；多资产联合训练时换成各自的资产）——

@feature("own_ret_1w", ["TARGET"], "目标资产过去 1 周对数收益")
def _(p):
    return log_ret(p["TARGET"], W)


@feature("own_ret_4w", ["TARGET"], "目标资产过去 4 周对数收益")
def _(p):
    return log_ret(p["TARGET"], 4 * W)


@feature("own_ret_12w", ["TARGET"], "目标资产过去 12 周对数收益")
def _(p):
    return log_ret(p["TARGET"], 12 * W)


@feature("own_dist_ma50", ["TARGET"], "目标资产相对 50 日均线的偏离")
def _(p):
    return np.log(p["TARGET"] / p["TARGET"].rolling(50).mean())


@feature("own_rv_4w", ["TARGET"], "目标资产过去 4 周已实现波动率（周化）")
def _(p):
    return log_ret(p["TARGET"], 1).rolling(4 * W).std() * np.sqrt(W)


# —— 波动率 ——

@feature("vix_log", ["^VIX"], "VIX 的对数")
def _(p):
    return np.log(p["^VIX"])


@feature("vix_term", ["^VIX", "^VIX3M"], "VIX 期限结构：VIX / VIX3M，大于 1 为倒挂（恐慌）")
def _(p):
    return np.log(p["^VIX"] / p["^VIX3M"])


@feature("vrp", ["^VIX", "QQQ"], "波动率风险溢价：隐含波动（周化）相对已实现波动的对数比")
def _(p):
    implied_w = p["^VIX"] / 100 / np.sqrt(52)
    realized_w = log_ret(p["QQQ"], 1).rolling(4 * W).std() * np.sqrt(W)
    return np.log(implied_w / realized_w)


# —— 领先板块与市场宽度 ——

@feature("smh_vs_qqq_4w", ["SMH", "QQQ"], "半导体相对纳指 100 的 4 周超额收益")
def _(p):
    return rel_ret(p["SMH"], p["QQQ"], 4 * W)


@feature("rsp_vs_spy_12w", ["RSP", "SPY"], "等权重相对市值加权标普的 12 周超额收益（市场宽度）")
def _(p):
    return rel_ret(p["RSP"], p["SPY"], 12 * W)


@feature("iwm_vs_spy_4w", ["IWM", "SPY"], "小盘股相对大盘的 4 周超额收益")
def _(p):
    return rel_ret(p["IWM"], p["SPY"], 4 * W)


@feature("xly_vs_xlp_4w", ["XLY", "XLP"], "可选消费相对必选消费的 4 周超额收益（风险偏好）")
def _(p):
    return rel_ret(p["XLY"], p["XLP"], 4 * W)


@feature("kre_vs_spy_4w", ["KRE", "SPY"], "区域银行相对大盘的 4 周超额收益（信贷健康）")
def _(p):
    return rel_ret(p["KRE"], p["SPY"], 4 * W)


# —— 信用、汇率、商品 ——

@feature("hyg_vs_ief_4w", ["HYG", "IEF"], "高收益债相对中期国债的 4 周超额收益（信用利差的价格代理）")
def _(p):
    return rel_ret(p["HYG"], p["IEF"], 4 * W)


@feature("dxy_ret_4w", ["DX-Y.NYB"], "美元指数 4 周对数收益")
def _(p):
    return log_ret(p["DX-Y.NYB"], 4 * W)


@feature("usdjpy_ret_4w", ["JPY=X"], "美元兑日元 4 周对数收益（套利交易）")
def _(p):
    return log_ret(p["JPY=X"], 4 * W)


@feature("copper_gold_4w", ["HG=F", "GC=F"], "铜金比 4 周变化（经济预期）")
def _(p):
    return rel_ret(p["HG=F"], p["GC=F"], 4 * W)



# —— P3 补充：运输、公用事业、房地产、尾部风险、债市波动 ——

@feature("itb_vs_spy_4w", ["ITB", "SPY"], "房屋建筑商相对大盘的 4 周超额收益（利率敏感、领先周期）")
def _(p):
    return rel_ret(p["ITB"], p["SPY"], 4 * W)


@feature("djt_vs_spy_4w", ["^DJT", "SPY"], "道琼斯运输指数相对大盘的 4 周超额收益（道氏理论）")
def _(p):
    return rel_ret(p["^DJT"], p["SPY"], 4 * W)


@feature("dju_vs_spy_4w", ["^DJU", "SPY"], "道琼斯公用事业指数相对大盘的 4 周超额收益（资金转向防守）")
def _(p):
    return rel_ret(p["^DJU"], p["SPY"], 4 * W)


@feature("skew_z", ["^SKEW"], "SKEW 尾部风险指数的 1 年滚动 Z 分数")
def _(p):
    return rolling_z(p["^SKEW"])


@feature("move_log", ["^MOVE"], "MOVE 美债波动率指数的对数")
def _(p):
    return np.log(p["^MOVE"])
