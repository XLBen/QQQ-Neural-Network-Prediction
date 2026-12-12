"""特征的中文短名（前端表格、训练视频共用）。新增特征时在这里补一个短名。"""

FEATURE_LABELS: dict[str, str] = {
    "own_dist_ma200": "离200日线",
    "own_har_1d": "HAR日波动", "own_har_1w": "HAR周波动", "own_har_1m": "HAR月波动",
    "qqq_rv5_1d": "5分钟RV日", "qqq_rv5_1w": "5分钟RV周", "qqq_rv5_1m": "5分钟RV月",
    "own_ret_1w": "近1周涨跌", "own_ret_4w": "近4周涨跌", "own_ret_12w": "近12周涨跌", "own_dist_ma50": "偏离50日线",
    "own_rv_4w": "近4周波动", "vix_log": "VIX", "vix_term": "VIX期限结构", "vrp": "波动风险溢价",
    "skew_z": "SKEW尾部", "move_log": "MOVE债市波动", "smh_vs_qqq_4w": "半导体强弱", "rsp_vs_spy_12w": "等权vs市值",
    "iwm_vs_spy_4w": "小盘vs大盘", "xly_vs_xlp_4w": "可选vs必选", "kre_vs_spy_4w": "地区银行",
    "itb_vs_spy_4w": "住宅建筑", "djt_vs_spy_4w": "道指运输", "dju_vs_spy_4w": "道指公用",
    "hyg_vs_ief_4w": "信用利差", "dxy_ret_4w": "美元指数", "usdjpy_ret_4w": "美元日元", "copper_gold_4w": "铜金比",
    "us10y_chg_4w": "10年美债", "curve_2s10s": "2s10s利差", "claims_trend": "初请失业金", "nfci": "金融条件", "audjpy_ret_1w": "澳元日元1周", "audjpy_ret_4w": "澳元日元4周",
    "asia_fx_4w": "韩元台币", "btc_ret_1w": "比特币1周", "btc_ret_4w": "比特币4周", "eth_vs_btc_4w": "以太坊/比特币",
    "stablecoin_chg_4w": "稳定币市值", "net_liq_chg_4w": "净流动性4周", "net_liq_chg_12w": "净流动性12周",
    "nfci_chg_4w": "金融条件变化", "epu_z": "政策不确定性", "fomc_next_week": "目标期FOMC", "cpi_next_week": "目标期CPI",
    "own_volume_ratio_1w": "量比", "own_volume_z_52w": "异常成交量", "own_updown_volume_4w": "涨跌量比",
    "own_obv_chg_4w": "OBV能量潮", "own_pv_corr_4w": "量价相关", "own_amihud_4w": "流动性",
    "own_rv_parkinson_4w": "高低价波动", "own_rv_gk_4w": "GK波动", "vvix_log": "VVIX", "vix9d_term": "VIX9D期限",
    "opex_next_week": "目标期期权到期", "days_left": "剩余交易日", "month_end_next_week": "目标期月末", "short_week_next": "目标周缩短",
}


def label(name: str) -> str:
    """特征短名；兼容旧存档里的 qqq_* 名称（后来改名为 own_*）。"""
    return FEATURE_LABELS.get(canonical(name), name)


def canonical(name: str) -> str:
    if name.startswith("qqq_") and "own_" + name[4:] in FEATURE_LABELS:
        return "own_" + name[4:]
    return name
