"""市场类特征：价格、波动率、领先板块、市场宽度、信用、汇率、商品。

所有特征都已平稳化（收益率、比值、Z 分数），不直接使用价格水平。
"""

from __future__ import annotations

import numpy as np

from qqqnn.features.registry import feature, log_ret, rel_ret, rolling_z

W = 5  # 一周 5 个交易日


# —— 目标资产自身（TARGET：预测目标资产时就是它；多资产联合训练时换成各自的资产）——
# MAIN 永远是目标资产本身（configs/base.yaml 的 target.symbol），不随多资产训练替换。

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


@feature("own_dist_ma200", ["TARGET"], "目标资产相对 200 日均线的偏离（经典趋势过滤用）")
def _(p):
    return np.log(p["TARGET"] / p["TARGET"].rolling(200).mean())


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


@feature("vrp", ["^VIX", "MAIN"], "波动率风险溢价：隐含波动（周化）相对已实现波动的对数比")
def _(p):
    implied_w = p["^VIX"] / 100 / np.sqrt(52)
    realized_w = log_ret(p["MAIN"], 1).rolling(4 * W).std() * np.sqrt(W)
    return np.log(implied_w / realized_w)


# —— 领先板块与市场宽度 ——

@feature("smh_vs_qqq_4w", ["SMH", "MAIN"], "半导体相对纳指 100 的 4 周超额收益")
def _(p):
    return rel_ret(p["SMH"], p["MAIN"], 4 * W)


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


# —— 候选组 fx_risk：风险汇率 ——
@feature("audjpy_ret_1w", ["AUDJPY=X"], "澳元兑日元 1 周对数收益（风险开关：套息平仓时急跌）")
def _(p):
    return log_ret(p["AUDJPY=X"], W)


@feature("audjpy_ret_4w", ["AUDJPY=X"], "澳元兑日元 4 周对数收益")
def _(p):
    return log_ret(p["AUDJPY=X"], 4 * W)


@feature("asia_fx_4w", ["KRW=X", "TWD=X"], "美元兑韩元、新台币 4 周对数收益的平均（上升 = 亚洲货币走弱、外资流出）")
def _(p):
    return (log_ret(p["KRW=X"], 4 * W) + log_ret(p["TWD=X"], 4 * W)) / 2


# —— 候选组 crypto：加密资产与稳定币（2014 年以前没有，训练时按训练集中位数填补）——
@feature("btc_ret_1w", ["BTC-USD"], "比特币最近 5 个交易日的对数收益（含周末）")
def _(p):
    return log_ret(p["BTC-USD"], W)


@feature("btc_ret_4w", ["BTC-USD"], "比特币 4 周对数收益")
def _(p):
    return log_ret(p["BTC-USD"], 4 * W)


@feature("eth_vs_btc_4w", ["ETH-USD", "BTC-USD"], "以太坊相对比特币 4 周超额收益（风险偏好更强的一端）")
def _(p):
    return rel_ret(p["ETH-USD"], p["BTC-USD"], 4 * W)


@feature("stablecoin_chg_4w", ["STABLECOIN_MCAP"], "稳定币总市值 4 周对数变化（场外资金进出）")
def _(p):
    return log_ret(p["STABLECOIN_MCAP"], 4 * W)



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


# —— 量价（目标资产自身；依赖原始开高低收与成交量）——

def _r(p):
    return log_ret(p["TARGET"], 1)


@feature("own_volume_ratio_1w", ["TARGET:Volume"], "量比（周版本）：最近 5 日均量 / 之前 20 日均量，取对数")
def _(p):
    v = p["TARGET:Volume"]
    return np.log(v.rolling(W).mean() / v.shift(W).rolling(4 * W).mean())


@feature("own_volume_z_52w", ["TARGET:Volume"], "周成交量相对过去一年的 Z 分数（异常放量/缩量）")
def _(p):
    return rolling_z(np.log(p["TARGET:Volume"].rolling(W).sum()), 252)


@feature("own_updown_volume_4w", ["TARGET", "TARGET:Volume"], "近 4 周上涨日成交量 / 下跌日成交量，取对数")
def _(p):
    r, v = _r(p), p["TARGET:Volume"]
    up = v.where(r > 0, 0.0).rolling(4 * W).sum()
    down = v.where(r < 0, 0.0).rolling(4 * W).sum()
    return np.log((up + 1) / (down + 1))


@feature("own_obv_chg_4w", ["TARGET", "TARGET:Volume"], "OBV 能量潮近 4 周变化 / 同期总成交量")
def _(p):
    r, v = _r(p), p["TARGET:Volume"]
    return (np.sign(r) * v).rolling(4 * W).sum() / v.rolling(4 * W).sum()


@feature("own_pv_corr_4w", ["TARGET", "TARGET:Volume"], "近 4 周日收益与成交量变化的相关系数")
def _(p):
    return _r(p).rolling(4 * W).corr(np.log(p["TARGET:Volume"]).diff())


@feature("own_amihud_4w", ["TARGET", "TARGET:Close", "TARGET:Volume"],
         "Amihud 非流动性：|收益| / 成交额 的 4 周均值，取对数后做 1 年 Z 分数")
def _(p):
    illiq = (_r(p).abs() / (p["TARGET:Close"] * p["TARGET:Volume"])).rolling(4 * W).mean()
    return rolling_z(np.log(illiq), 252)


@feature("own_rv_parkinson_4w", ["TARGET:High", "TARGET:Low"], "Parkinson 波动率：用日内最高/最低价估计（周化）")
def _(p):
    hl = np.log(p["TARGET:High"] / p["TARGET:Low"]) ** 2 / (4 * np.log(2))
    return np.sqrt(hl.rolling(4 * W).mean() * W)


@feature("own_rv_gk_4w", ["TARGET:Open", "TARGET:High", "TARGET:Low", "TARGET:Close"],
         "Garman-Klass 波动率：用开高低收估计（周化）")
def _(p):
    hl = np.log(p["TARGET:High"] / p["TARGET:Low"]) ** 2
    co = np.log(p["TARGET:Close"] / p["TARGET:Open"]) ** 2
    var = (0.5 * hl - (2 * np.log(2) - 1) * co).clip(lower=0)
    return np.sqrt(var.rolling(4 * W).mean() * W)


# —— 波动率补充 ——

@feature("vvix_log", ["^VVIX"], "VVIX（VIX 的波动率）的对数")
def _(p):
    return np.log(p["^VVIX"])


@feature("vix9d_term", ["^VIX9D", "^VIX"], "超短期期限结构：VIX9D / VIX，大于 1 表示短期恐慌")
def _(p):
    return np.log(p["^VIX9D"] / p["^VIX"])


# —— HAR：日 / 周 / 月三个时间尺度的已实现波动（Corsi 2009），业内预测波动率的标准基准 ——
# 每日已实现方差 = 隔夜跳空² + 盘中方差；结果换算成「周波动率」并取对数，和标签 y_vol 同一量纲。

def _overnight2(p, close: str, open_: str):
    return np.log(p[open_] / p[close].shift(1)) ** 2


def _gk_day(p):
    hl = np.log(p["TARGET:High"] / p["TARGET:Low"]) ** 2
    co = np.log(p["TARGET:Close"] / p["TARGET:Open"]) ** 2
    return (0.5 * hl - (2 * np.log(2) - 1) * co).clip(lower=0) + _overnight2(p, "TARGET:Close", "TARGET:Open")


def _har(daily_var, days: int):
    return 0.5 * np.log(daily_var.rolling(days).mean() * W)


@feature("own_har_1d", ["TARGET:Open", "TARGET:High", "TARGET:Low", "TARGET:Close"],
         "HAR 日分量：最近 1 天的已实现波动（隔夜跳空 + 开高低收估计的盘中波动），周化取对数")
def _(p):
    return _har(_gk_day(p), 1)


@feature("own_har_1w", ["TARGET:Open", "TARGET:High", "TARGET:Low", "TARGET:Close"],
         "HAR 周分量：最近 5 天已实现波动的平均，周化取对数")
def _(p):
    return _har(_gk_day(p), W)


@feature("own_har_1m", ["TARGET:Open", "TARGET:High", "TARGET:Low", "TARGET:Close"],
         "HAR 月分量：最近 22 天已实现波动的平均，周化取对数")
def _(p):
    return _har(_gk_day(p), 22)


def _rv5_day(p):
    return p["MAIN:RV5"] + _overnight2(p, "MAIN:Close", "MAIN:Open")


@feature("qqq_rv5_1d", ["MAIN:RV5", "MAIN:Open", "MAIN:Close"],
         "QQQ 最近 1 天的 5 分钟已实现波动（+ 隔夜跳空），周化取对数；2016 年起才有")
def _(p):
    return _har(_rv5_day(p), 1)


@feature("qqq_rv5_1w", ["MAIN:RV5", "MAIN:Open", "MAIN:Close"], "QQQ 最近 5 天的 5 分钟已实现波动，周化取对数")
def _(p):
    return _har(_rv5_day(p), W)


@feature("qqq_rv5_1m", ["MAIN:RV5", "MAIN:Open", "MAIN:Close"], "QQQ 最近 22 天的 5 分钟已实现波动，周化取对数")
def _(p):
    return _har(_rv5_day(p), 22)
