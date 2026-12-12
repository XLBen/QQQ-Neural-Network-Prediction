# 三十三家机构手册把扇面改进推向度量

本轮核实了 33 家机构公开的量化手册、方法文档、规则手册和因子库，结论很集中：**没有一家机构公开过周度股指方向可预测的证据，它们能直接借给 QQQ 15 分钟扇面方案的，几乎都是「怎么估波动、怎么评估风险预测、怎么防止自欺」的惯例，而不是新因子**。方向一侧，AQR 用盈利收益率预测 1 个月收益的 R² 为 0.00 [I4]；Dimensional 2026 年用 7 种机器学习模型、35 个滞后预测变量择时市场溢价，平均每年落后买入持有约 0.2% [I15]。这与本项目「方向无信号」的结论同向，支持方案 K1② 把漂移锚定在历史均值上。波动一侧，Man AHL、AQR、MSCI（Barra 与 RiskMetrics）和多家银行的指数规则手册都在用零均值指数加权、长短窗口取大、多尺度长记忆这几种做法 [I7][I8][I24][I26][I28][I43]，HAR 和方案 K5 里的 HExp 已经覆盖了其中大半。所以本报告的建议**不占用 C1 的任何候选名额**：K0–K5 保持不变；建议集中在度量和基础设施上，包括加入 Barra 偏差统计量、配三个零拟合的波动基线、计入挖因子用掉的 453 次试验、修正评分卡对重叠日度样本的处理，另有一项可选的共用零件，即第三个周五的收盘倍数。Cboe 的隐含相关性、离散度、OFR 金融压力指数和波动目标资金流都是免费数据或公开机制，但要么正式发布前的历史是回算的，要么和已有的 VIX 族高度共线，所以全部放到下一轮。需要用户或 DECISIONS.md 拍板的主要有三件。第一是 NFCI：用户已登记接受它每周修订的偏差，但它在节假日周会晚一天发布，而且挖因子里唯一通过多重检验的方向候选就建立在它上面，这已经触发了那条登记里「重新评估」的条件。第二是 Cboe 回算历史的使用口径。第三是评分卡里的夏普和回撤是在重叠的日度行上算的。

**阅读说明。**
- **编号**：[In] 指本文文末参考文献；「前表 [n]」指 `docs/LITERATURE-path-score.md`，「补表 [Sn]」指 `docs/LITERATURE-path-score-2.md`。「方案 K5」「方案 B0」等指 `docs/PLAN-path-score.md` 的段落。
- **证据类型**：「同行评审」指期刊论文（含 JPM、JOIM、FAJ、JFDS 这类实务期刊）；「机构文档」指机构自己发布的白皮书、方法文档、规则手册、产品资料、数据页和官方政策报告，都**未经同行评审**；「工作论文」「二手」另行标注；「推断」是研究笔记或本文的推理；「本文自算」是本文的算术。
- **h 的定义**：周五收盘后的预测覆盖下一整周，周五 h = 5，周一 h = 4，……，周四 h = 1。
- **利益冲突**：Cboe 对 0DTE 的评估来自 0DTE 产品的发行方 [I37][I38]；各指数商、风险模型商、银行和数据商的文档都是在说明或推销自家产品。

**对研究笔记的项目事实核对（已对照代码与数据文件）。**
- **评分卡对重叠样本的处理只对了一半**。`validation/scorecard.py` 的 `dir_pvalue` 和 `conf_pvalue` 只在 `week_end == 1` 的互不重叠行上计算，这一点没有问题。但 `score()` 收到的是日度行（`targets.make_targets_daily`：每天一行，`y_ret` 是「当天收盘 → 本周最后一个交易日收盘」，同一周内互相重叠），所以有三处要改：`strat_sharpe`、`bh_sharpe` 用 √52 年化，`strat_maxdd`、`bh_maxdd` 用 `cumprod` 连乘，这两类数字在重叠行上没有意义；`n_weeks` 实际是行数。AUC、Brier、`vol_mae_log` 作为点估计还可以用，但不能拿行数去算置信区间。
- **NFCI 正在主模型里**。`configs/features.yaml` 已启用的 macro 组含 `nfci`、`nfci_chg_4w`。`configs/base.yaml` 里 NFCI 的 `lag_days: 5`，按「周五观测、下周三公布」设定；芝加哥联储写明节假日周顺延到周四发布 [I62]，这时晚了一天。挖因子的结果里，`mined_z_NFCI_60` 被选进 `configs/mined_features.yaml`（mined 组目前未启用）。`results/mining_candidates.csv` 共 453 个候选，|t| 最大、也是**唯一**通过 BH 多重检验（`bh = True`）的是 `mined_chg_NFCI_5`（t = −4.44）；筛选目标是 `y_ret`，也就是方向。
- **NFCI 修订偏差已有用户决定**：DECISIONS.md 2026-12-11「接受 NFCI 等 FRED 宏观序列的修订偏差」登记了继续使用当前下载值、不改用 ALFRED，并写明「若之后发现宏观特征对冠军贡献很大，再重新评估」。该条认为 `lag_days: 5` 的对齐正确，但没有考虑节假日周顺延的情况。
- **VXN 的来源**：一份笔记说 Cboe 的 VIX 历史数据页上没有 VXN [I49]，另一份笔记直接读到了 Cboe 官方 CSV，从 2009-09-14 开始 [I53]。两者不矛盾：CSV 存在，只是没列在那个页面上。方案 K5 用的 FRED VXNCLS 从 2001 年开始（补表 [S5]），覆盖更长，应保留。
- 方案「风险与预期」一节已经把「NFCI、初请失业金用的是修订后的值」列为已知局限，本方案不修。本报告第 5 节 D-1 讨论这一处理在挖因子结果出来之后是否还够。

---

## 1. 机构覆盖：33 家核实，方法论高度趋同

下表每行一家机构，只收本轮实际打开原文（网页或 PDF 全文）读到内容的；只看到检索摘要的文档在「核实到的文档」一栏单独注明。「可用性」针对的是本项目的周度 QQQ 扇面。

| # | 机构 | 类型 | 核实到的文档 | 方法论要点 | 对本项目可用性 | 文档类型标注 |
|---|---|---|---|---|---|---|
| 1 | AQR | 系统化资管 | TSMOM（JFE 2012）[I1]；百年趋势（JPM 2017）[I2]；You Can't Always Trend（JPM 2020）[I3]；Sin a Little（JOIM 2017）[I4]；数据集库 [I5][I6] | 12 个月回看、持有 ≥1 个月的时间序列动量；事前方差用质心 60 天的 EWMA，仓位 = 目标 / 事前波动；盈利收益率对 1 个月收益的 R² = 0.00 | 部分 | 同行评审（作者为机构员工）；数据库 |
| 2 | Man Group / Man AHL | 系统化资管 | Impact of Volatility Targeting（JPM 2018）[I7]；Volatility is Back（2018）[I8]；Need for Speed（2023）[I9]；Backtesting（2015）[I10]；Overfitting 圆桌（2015）[I11] | 零均值 EWMA，主用半衰期 20 天（另有 10、90 天）；只用到 t−2 的收益；预热至少 3 个最慢半衰期（270 天）；5 分钟 RV 的 EWMA 略优于日度；慢估计（约 1 年）与快估计（12 天）背离时切换；记录全部试验、看参数热力图、t 门槛提到 3、haircut Sharpe | **可用** | 同行评审 1 篇；其余为机构文档 |
| 3 | Research Affiliates | 系统化资管 | Backtesting Protocol（JFDS 2019）[I12]；Breaking Bad Trends（FAJ 2023，初稿写于作者在 RA 任职期间）[I13] | 7 类回测协议：数据变换也算一次试验，迭代的样本外不算样本外，实盘表现差时不调模型，复杂模型要在经济意义上明显胜过线性模型；12 个月与 1–2 个月收益符号组合出 4 种趋势状态（月度） | **可用**（流程） | 同行评审 |
| 4 | Dimensional | 系统化资管 | 30 vs 690 个择时策略（2023）[I14]；机器学习也择不了时（2026）[I15] | 720 个规则型择时策略只有 30 个有效，最好的那个改一个参数超额就掉一半以上；7 种 ML 模型加集成、35 个已滞后的变量、滚动训练，择时市场溢价平均每年落后约 0.2% | **可用**（反证与流程） | 机构文档（白皮书，总结自家论文） |
| 5 | Robeco | 系统化资管 | Better by design（2024）[I16]；Groundbreaking papers 页 [I17]；另有作者含 Robeco 的 Baltussen 等（JFE 2021，见补表 [S35]） | 同一套信号做出 1,056 种设计组合，Sharpe 在 0.08–1.82 之间；目标定义和训练窗口影响最大；集成通常胜过单个模型；用新样本检验 | 部分（流程） | 机构文档；补表中为同行评审 |
| 6 | Two Sigma | 系统化资管 | Factor Lens 介绍（2018）[I18]、扩展（2022）[I19]；GMM 体制模型（2021）[I20] | 因子设计讲究全面、简约、正交、可操作；4 个体制簇，作者明确说**不做预测** | 部分（只作描述） | 机构文档 |
| 7 | Winton | 系统化资管 | What is trend following?（2022）[I21] | 只有定义，没有参数 | 不可用 | 机构文档 |
| 8 | Bridgewater | 系统化资管 | The All Weather Story（2012）[I22] | 明确不预测；按增长 × 通胀四种环境平衡风险 | 不可用 | 机构文档 |
| 9 | Invesco | 系统化资管 | Dynamic Multifactor Strategies: A Macro Regime Approach（约 2020）[I23] | 增长水平 × 加速/减速定义四体制；月度；用自有领先指标 | 部分（低） | 机构文档 |
| 10 | MSCI（含 Barra、RiskMetrics） | 指数与风险模型商 | USE4 Methodology Notes（2011）[I24]；RM2006 入门（2006/2007）[I26]；Risk Control Indexes 方法（2022）[I28] | 波动率状态调整 VRA：横截面偏差 B_t 先做 EWMA（半衰期 42/168 天）再开方，作乘数 λ；偏差统计量及 1 ± √(2/T) 区间、滚动 12 期、MRAD；因子波动半衰期 84/252 天；RM2006 的 LM-ARCH：多个时间尺度上的 EMA 求和、各资产通用参数、t(ν=5) 残差、用 PIT / φ(z) / d_p 回测；风险控制指数取 max(20 日, 60 日) 波动，滞后 2 日 | **部分**（评估与基线可用） | 机构文档；USE4 为第三方托管的全文 |
| 11 | Bloomberg | 风险模型商 | MAC2 演讲幻灯片（2017）[I25] | 预测无偏但有噪声时，偏差统计量期望约 1.02–1.03；半衰期太短会让组合杠杆和换手暴涨；波动用短半衰期、相关性用长半衰期 | 部分 | 机构文档（演讲材料） |
| 12 | Nasdaq | 指数商 / 交易所 | NDX 方法文档（2026 版）[I29]；2023 特别再平衡公告 [I30]；2026 年 2 月咨询结论 [I31] | 季度再平衡和 12 月年度重构在第三个周五之后第一个交易日开盘生效；单一公司 > 24% 或「权重 > 4.5% 的公司合计 > 48%」可能触发特别再平衡；2026-05-01 起把更多调整集中到季度再平衡日 | **可用**（日历） | 机构文档 |
| 13 | FTSE Russell / LSEG | 指数商 | Global Factor Index Ground Rules v8.8（2026）[I32] | 动量 ≈ 12 个月减最近 1 个月；波动 = 5 年周收益标准差（至少 52 个观测）；Z 分数截断到 ±3 并反复归一化 | 不可用（截面打分）；定义可参考 | 机构文档 |
| 14 | SimCorp（Axioma） | 风险模型商 | 产品页 [I33] | 只列出期限和模型类型，没有参数 | 不可用 | 产品页 |
| 15 | Barclays | 卖方 | Trailblazer Sectors 5 规则（SEC 424B2，2022）[I43] | 目标波动 5%；EWMA 半衰期 21 天与 63 天取大；敞口上限 150%；10% 缓冲带；1 日滞后 | 部分（惯例） | 机构文档（规则手册） |
| 16 | Goldman Sachs | 卖方 | Momentum Builder 5S 规则（2022）[I44]；Dash for Cash（RFS 2020，一作当时在高盛）[I40] | 用约 1 个日历月的窗口，滞后 2–3 个营业日，波动上限 6%；月末 T-8..T-4 收益偏低、T-3..T+3 偏高，说的是方向，且是 T+3 结算时代的样本 | 部分 | 机构文档；同行评审 |
| 17 | J.P. Morgan | 卖方 | Mojave 指数规则（SEC 424B2，2020）[I45] | 目标波动 5%；每天算短期、长期两个实现波动；每日再平衡（窗口天数在附录，本轮没读到） | 部分 | 机构文档（规则手册） |
| 18 | Citi | 卖方 | Radar 4 指数规则（SEC 424B2，2021）[I46] | 两级目标波动，分别用 6 个月和 1 个月窗口；文件自己承认 1 个月回看在急跌中会滞后 | 部分 | 机构文档（规则手册） |
| 19 | BofA | 卖方 | Nasdaq Fast Convergence 指数 factsheet（2026-11）[I47] | 唯一标的是 NDX 总收益指数，目标波动 12.5%，盘中再平衡，敞口 0–175%；2026-11-30 的敞口为 33.1% | 部分（只证明纳指上有盘中波动控制资金） | 机构文档（产品资料） |
| 20 | Cboe | 交易所 / 指数商 | 0DTE 白皮书（2023、2025）[I37][I38]；COR3M 白皮书 [I50]；官方日度 CSV [I53]；put/call CSV [I56]；历史数据页 [I49]；隐含相关性页 [I52] | 0DTE 做市商的净 gamma 对冲最多约占 SPX 日流动性的 0.2%（**发行方自评，有利益冲突**）；COR 用组合方差公式反解平均相关性；免费 CSV：COR 系列 2006 年起，DSPX、VIXEQ 2014-06-19 起（正式发布前为回算），VXN 2009-09-14 起；put/call 数据停在 2019-10-04 | **可用**（数据） | 机构文档与数据页；发布日期来自新闻稿检索摘要 [I51][I54] |
| 21 | SqueezeMetrics | 衍生品数据商 | GEX 白皮书（2016/2017）[I36] | GEX = Σ Γ × OI × (±100)，假设做市商多看涨、空看跌；证据只有一张散点图 | 不可用（没有免费历史） | 机构文档（第三方托管） |
| 22 | ECB | 公共机构 | 金融稳定评估专栏（2020）[I42] | 全球可能有最多 2 万亿美元在某种波动策略里，其中约 3000 亿在风险平价基金；波动目标是顺周期的，但贡献**难以量化** | 部分（机制） | 政策报告 |
| 23 | BIS | 公共机构 | 季报专栏（2018）[I70]；Bulletin 90、95（2024）[I71][I72] | 2018-02-05 波动率 ETP 的尾盘反馈循环；2024 年 8 月套息交易平仓（日元套息约 40 万亿日元）；VIX 用期权报价计算，极端日会高估预期波动 | 部分（机制、稳健处理） | 政策报告 |
| 24 | IMF | 公共机构 | 博客 Volatility Strikes Back（2018）[I73]；GFSR 2026 年 4 月第 1 章 [I74] | 动态波动策略约 6000 亿美元；0DTE 约占 SPX 期权成交 60%；杠杆 ETF 在压力日放大波动；2020 年后熊市平均跌幅约 −17%（2009–2020 约 −9%） | 部分（非平稳提示） | 政策报告 |
| 25 | OFR（美国财政部金融研究办公室） | 公共机构 | 金融压力指数页与 CSV [I58] | 日度，33 个变量，分 5 类（含波动率）和 3 个区域；数据比发布日晚 2 个工作日；2000-01-03 起 | 部分（下一轮） | 机构文档；方法论文仅检索摘要 [I59][I60] |
| 26 | 芝加哥联储 | 公共机构 | NFCI About、Current Data 页 [I61][I62] | 105 个指标；每周三 8:30 发布，节假日周顺延到周四；**历史值每周修订** | 部分（已在用；有铁律 1 问题） | 机构文档 |
| 27 | 纽约联储 | 公共机构 | SR957 公司债市场压力指数 CMDI [I63]；Liberty Street 上的 FOMC 前漂移跟进（2018）[I64] | CMDI 能预测其他市场功能指标（数据页无法读取）；2011–2018 年只有召开记者会的议息会议还有会前漂移 | 部分（低） | 工作论文；官方博客 |
| 28 | Numerai | 开源平台 | Data、Models 文档（2026 在线版）[I67] | 一个 era 当作一个数据点计分；20D 目标清除 8 个 era、60D 清除 16 个 era；逐 era 做特征中性化 | **可用**（验证规范） | 开源文档 |
| 29 | Microsoft（Qlib） | 开源因子库 | Qlib 数据层文档与 `loader.py` [I68] | Alpha158 = 9 个 K 线特征 + 4 个价格特征 + 29 个算子 × 5 个窗口；Alpha360 = 6 个字段 × 60 个滞后；截面标准化；标签为 `Ref($close, -2)` | 不可用（截面） | 开源文档 |
| 30 | WorldQuant（Kakushadze） | 量化公司 / 开源公式 | 101 Formulaic Alphas（arXiv 2016，Wilmott）[I69] | 101 个公式化 alpha，平均持有 0.6–6.4 天，两两平均相关 15.9%，收益与波动强相关 | 不可用（截面） | 行业杂志 |
| 31 | Kenneth French Data Library（Dartmouth Tuck） | 开源因子库 | 数据库页面 [I75] | 三因子有周度文件；2026-12-11 时数据只到 2026-10-31，发布滞后超过 1 个月；2025 年起改用 CRSP CIZ 格式 | 不可用（实时特征）；可作事后归因 | 开源数据库 |
| 32 | JKP Global Factor Data | 开源因子库 | jkpfactors.com [I76]（配套论文见前表 [104]） | 153 个因子、13 个主题、93 个国家；CC BY-NC 4.0 | 不可用 | 开源数据库 |
| 33 | Open Source Asset Pricing | 开源因子库 | openassetpricing.com 与 GitHub [I77] | 月度、日度组合收益；2026-10 迁移到 CRSP v2 | 不可用 | 开源数据库 |

**未能核实的机构**（不计入上表，也不作为证据）：**BlackRock Systematic**，没有找到能打开的原文，只见一份另类数据白皮书的检索摘要；**Acadian**，crowding 研究的 PDF 返回 404；**S&P Dow Jones Indices**，Index Mathematics、Risk Control 2.0、VIX 期货指数的方法 PDF 对抓取一律返回 403，摘要里的「0.94/0.97 双 EWMA 取大」无法核实；**Northfield**，只有第三方转载的会议幻灯片摘要；**Morgan Stanley**，ETF-MAP 指数补充文件两次抓取都连接重置；**Société Générale**，规则文件返回 403 或只能读到标题；**UBS、Nomura**，没有可打开的公开方法文件，资金流数字只见于媒体转述；**Deutsche Bank**，「Seven Sins of Quantitative Investing」原 PDF 返回 404，只读到教材的二手转述 [I48]；**CME Group**，cmegroup.com 多次超时，CVOL 只有行业媒体的二手报道 [I57]。另有几家机构本身已核实，但个别文档没打开：Nasdaq 的 VOLQ 页面超时；J.P. Morgan《Big Data and AI Strategies》（2017）只有第三方镜像，两次超时；Two Sigma 的 Venn 因子数据，域名解析失败；Axioma 模型手册被重定向到产品页；RiskMetrics 1996 技术文档的镜像拒绝连接。

---

## 2. 七个主题：方向没有证据，波动有惯例，度量有缺口

### 2.1 方向择时：机构证据都在月度以上，结论与本项目的负结果同向

已核实的方向证据，持有期**最短也是 1 个月**。AQR 的时间序列动量用 12 个月回看预测下 1 个月，回看期和持有期的网格都以月为单位；文中只是把日、周正自相关当作前人文献引用 [I1]。估值的预测力随预测期缩短而消失：Shiller 盈利收益率对 10 年收益的 R² 为 0.24，对 1 年为 0.05，**对 1 个月为 0.00**；纯估值择时的 Sharpe 是 0.37，买入持有是 0.38 [I4]。Research Affiliates 系的「Breaking Bad Trends」用快慢收益符号定义 4 种趋势状态，样本同样是月度 [I13]。

两项负结果与本项目最接近。Dimensional 2023 年测了 720 个规则型择时策略，只有 30 个稳定跑赢；最好的那个改一个参数，超额收益就掉一半以上，换到别的地区也不成立 [I14]。Dimensional 2026 年的研究设计几乎就是本项目的外部复刻：7 种模型（Ridge、Lasso、Elastic Net、随机傅里叶特征、GAM、随机森林、XGBoost）加等权集成，输入是 Goyal–Welch–Zafirov 的 35 个已滞后变量（前表 [45]），滚动窗口训练和调参，288 个全球策略平均每年**落后**买入持有约 0.2%；换成扩展窗口、分类目标或 LSTM，结论都不变 [I15]。Man AHL 从另一面给出了同样的信息：把美股按上月波动分成五档，下个月的波动有明显持续性，**平均收益在各档之间却没有规律** [I7]。所以「可学的是波动，不是方向」不是本项目的特殊发现，而是机构研究的共识。

日历类方向效应也都落在方向上，而且在变弱。月末 T-8..T-4 收益偏低、T-3..T+3 偏高，机制绑定在 T+3 结算周期上 [I40]；养老金再平衡在股票超配后的次日压低收益约 17 个基点，但这是工作论文 [I41]；期权到期周的收益偏高只在个股层面检验过，样本止于 2013 年以前 [I39]；FOMC 前漂移在 2011–2018 年只在有记者会的会议上还显著，2019 年起每次会议都开记者会，作者自己说是否会被套利掉「还有待观察」[I64]，补表 [S27] 已经记录了它的消失。

**对方案的含义**：这些证据支持方案 K1② 把漂移锚定在历史均值、只用 λ < 1 小幅移动，也支持 C0 拒绝所有方向型输入。不新增方向候选。建议把 Dimensional 2026 写进 DECISIONS.md，作为「主模型方向部分未换」的外部旁证。值得保留的只有**状态变量**用法：快趋势在危机月表现更好、偏度更高 [I9]，趋势拐点多的年份趋势策略更差、而拐点频率与波动几乎无关 [I13]。它们可以接到波动头和大跌头，而不是 P(涨) 头；这属于下一轮。

### 2.2 波动预测惯例：零均值 EWMA、长短取大、多尺度长记忆，HAR 已覆盖大半

各机构的波动估计做法高度一致，差别只在半衰期和取大规则上：

| 机构 | 估计方式 | 窗口 / 半衰期 | 滞后 | 其他 |
|---|---|---|---|---|
| Man AHL [I7] | 日收益的指数加权标准差，**均值设为 0** | 主用 20 天，另测 10、90 天；Sharpe 对半衰期不敏感（0.48–0.51） | 只用到 t−2 | 预热 ≥ 3 个最慢半衰期（270 天）；S&P 500 上 5 分钟 RV 的 EWMA 略优于日度；加入隔夜收益会让持续性略降 |
| Man Group [I8] | 慢、快两套估计 | 慢约 1 年，快 12 天 | — | 只在两者明显背离时切到快估计，是开关而不是连续混合 |
| AQR [I1] | 261 × 指数加权的日平方收益 | 质心 60 天 | — | 收益 ÷ 事前波动，便于跨资产汇总 |
| MSCI Barra USE4 [I24] | 因子波动 EWMA + Newey-West（5 阶） | 短期版 84 天，长期版 252 天；相关性 504 天 | — | 再乘一个 VRA 乘数 λ（半衰期 42/168 天） |
| RiskMetrics RM1994 / RM2006 [I26][I27] | RM1994：单一 EWMA（0.94 / 0.97）；RM2006：多个时间尺度上的 EMA 求和（LM-ARCH） | RM2006 的开源实现默认 τ_k = 4·(√2)^(k−1)，k = 1..14 | — | 权重随预测期变化，**各资产通用同一组参数**；残差用 t(ν=5)；风险期限可覆盖 1 天到 1 年 |
| MSCI 风险控制指数 [I28] | 等权日收益波动 | **max(20 日, 60 日)** | 2 日 | 杠杆上限 150%，5% 换手缓冲 |
| Barclays [I43] | EWMA | **max(半衰期 21 天, 63 天)** | 1 日 | 10% 缓冲带，另有触发条件 |
| Goldman Sachs [I44] | 对数收益平方和 × 252 / N | 约 1 个日历月 | 2–3 日 | 上限 6%，不加杠杆 |
| Citi [I46] | 两级 | 6 个月；1 个月 | — | 文件承认 1 个月回看在急跌中会滞后 |

换算成半衰期（本文自算，部分取自笔记）：λ = 0.94 约 11.2 个交易日，0.97 约 22.8 个交易日，USE4S 的 84 天对应 λ ≈ 0.9918。方案 K5 里 HExp 的质心 25 天、125 天，分别对应半衰期约 17.7 天和 87 天。

这些做法和方案的对应关系很直接。HAR 的日、周、月三个分量，是「多个半衰期混合」的回归版本；HExp 用质心 1/5/25/125 天的指数平均，几乎就是 RM2006 的 LM-ARCH 截成四项。RM2006 的核心论点是：波动的长记忆形状（|r| 的滞后相关大致按对数衰减）**在各资产间几乎相同**，所以可以对所有资产用同一组参数 [I26]。这为方案 K5② 的「12 个 ETF 中心化后共用一组系数」提供了机构层面的理由，与补表 [S44] 的面板证据互相印证。Man 的「5 分钟 RV 的 EWMA 略优于日度」[I7]，又从实务一侧支持了方案 K2① 把波动标签换成 5 分钟 RV（前表 [19][56]）。

机构惯例还提供了三个**零拟合**的波动基线：零均值 EWMA-20 天 [I7]；RM2006，没有需要从数据学习的参数 [I26][I27]；max(20 日, 60 日) [I28]。它们不用拟合，所以天然满足铁律 1、2。方案 B7② 已经要求「每个头都和逻辑回归 / HAR 比」，但还缺这类「行业惯例」参照。如果 K0 在 B6 的偏差分上赢不了「同一套扇面零件 + EWMA-20 天波动」，神经网络和 HAR 的增量就要打问号。Research Affiliates 的协议也要求复杂模型必须「在经济意义上明显」胜过简单模型才值得采用 [I12]。

**Barra VRA 是隐变量 z 的横截面版本。** USE4 的做法是：先用当天 K 个因子的标准化收益算横截面偏差 B_t = √(mean_k (f_kt/σ_kt)²)，再对 B_t² 做半衰期 42 天的指数平均，开方得到 λ，所有波动预测统一乘以 λ。这样只改尺度、不改相关性。效果上，1998 年和 2008 年 λ 很快升到 1.4–1.45，2009 年波动骤降后降到 0.7；没有 VRA 时，会出现「进入危机时低估风险、危机过后高估风险」的典型模式 [I24]。本项目的 z 只看 QQQ 自己的残差，每周只有约 1 个独立样本；方案 A1 改成严格因果后，z 带来的波动改善从 0.0866 降到 0.0027（方案 A1）。VRA 每天有 12 个观测，信噪比更高。但 12 个 ETF 高度相关，有效横截面远小于 12（推断）；而且方案里已经有 z、按 h 分开的 ACI（A3）、随状态变化的 s_res（K1④）三层尺度修正，再加一层容易重复加宽。所以本轮只把 VRA 当作诊断（第 3 节 #8），下一轮再考虑**用它替换 z**，而不是叠加上去。

### 2.3 风险预测评估：偏差统计量只量尺度，正好补上 CRPS 看不清的方向

风险模型商检验风险预测用的是**偏差统计量**：b_t = r_t/σ̂_t，B = b 的样本标准差。正态且预测完美时，约 95% 的 B 落在 1 ± √(2/T) 之内；但肥尾会让这个区间偏窄，峰度为 5、T = 120 时只能覆盖 86%。USE4 另外报告滚动 12 期的偏差统计量（理想的 5% 和 95% 分位约为 0.66 和 1.34），以及 MRAD = mean|B − 1|（完美时约 0.17，峰度 3.5–4 时约 0.19）[I24]。Bloomberg 补充了一点：预测无偏但有噪声时，B 的期望**略大于 1**，典型值约 1.02–1.03 [I25]。RiskMetrics 用的是另一套写法：PIT（probtile）、相对超越比例 φ(z)，以及强调尾部的加权积分 d_p [I26]。

与方案的分工如下。CRPS（方案 0.1、0.3）衡量整个分布，但它把「太窄」和「太宽」混在一个数里；80% 覆盖率（0.4）只看一个分位；e-detector 和 PIT 的 e-value（D2）是序贯报警。偏差统计量是**带符号的尺度诊断**：B > 1 说明扇面太窄，B < 1 说明太宽。它的滚动曲线能直接画出「进入危机低估、危机过后高估」的形状，正是方案 0.3 担心的「损失差持续性」的来源。RM2006 的 d_p 与方案已有的左尾加权 CRPS（前表 [8]）是同一类东西，不必再加。

落地时有三点要注意。第一，只用周五锚点（h = 5、`week_end = 1`）的互不重叠预测；2016–2023 年约 410 周，完美预测的解析区间约为 1 ± 0.070，滚动 52 周约为 1 ± 0.196（本文自算）。QQQ 周收益是肥尾的，区间要用自助法或 t 分布模拟，不能直接用解析式。第二，「合格带」应以约 1.03 为中心，而不是 1 [I25]。第三，分别对 κ / ACI 校准**之前**和**之后**的扇面算 B，才能看出校准层到底修正了多少尺度偏差。

### 2.4 研究流程：方案已有骨架，缺的是试验计数口径和敏感性检查

方案已经覆盖了机构流程的主干：预先登记和完整的预分析计划（C2，前表 [107]），按已用试验次数 N 抬高门槛（C2，前表 [101]），保留集只开一次（前表 [106]），按钮流程不调参（铁律 6），之后用 e-process 换冠军（补表 [S73][S74]）。这对应 Research Affiliates 7 类协议中的研究动机、多重检验、交叉验证和模型动态四类 [I12]，以及 Man「测试前写下方法和预期」「记录每个试验」[I11]。

还缺四处，都能落到具体位置：

**N 的口径要更宽。** RA 协议要求交互项按全部组合计数（20 个变量两两交互是 190 个，不是 22 个），波动缩放、标准化、winsorize 这类数据变换的选择也算试验 [I12]。本项目的 `qqq mine` 在挖掘期测了 **453 个候选**（`results/mining_candidates.csv` 有 454 行，含表头，本文核对），`tune-gates`、`tune-arch`、`tune-dir` 各有自己的网格。方案 C2 写的 N 来源是「experiments.csv 与各调参脚本」，应明确把挖因子的候选数也算进去，并按「同族」分开计数：方向族和波动族分开，否则门槛会被方向族的大量失败试验拉得过高。

**冠军要过单参数敏感性检查。** Man 圆桌把参数热力图上「孤立的尖峰」列为危险信号 [I11]；Dimensional 的最优择时策略改一个参数超额就掉一半以上 [I14]。方案 C2 的冠军条件里有「领先幅度超过种子带」，但没有「邻近参数」检查。建议：对冠军在登记时固定的每个连续参数（K1 的 λ、K5 的 HAR/HExp 选择以外的半衰期、K3 的归一化方式等），各往两侧挪一档重跑；如果领先 K0 的幅度掉一半以上，就判为孤立尖峰，不采纳。这些重跑只作检查，不参与挑选，但要计入 N。

**t 门槛与 haircut。** Man 圆桌建议把 t 门槛从 2 提到 3；Harvey 的 haircut Sharpe 说明惩罚是非线性的，边缘结果罚得最重，「统一砍 50%」是严重错误 [I10][I11]。方案 C2 用的「超过 N 个无本事候选里最好者的期望值」在原理上更严格（前表 [101][102]）。t ≥ 3 只在 N 数不清时当作简单下限使用。

**按阶段报告拒绝率，并区分体制变化和过拟合。** Man 的做法是统计研究、评审、试交易各阶段的拒绝率；并用「多个策略同时变差是体制变化，只有一个变差是过拟合」来诊断 [I11]。前者可以加进 experiments.csv 的字段；后者可以用来解读方案 D2 的 e-detector 报警：如果 12 个 ETF、三个头同时报警，更像体制变化；只有 QQQ 的方向头报警，更像过拟合（推断）。

Numerai 的规范给评分卡提供了一条现成的检查：同一时点的一组样本只算**一个**数据点 [I67]。本项目改成日度样本后，同一周 5 行的目标互相重叠，有效样本数约等于周数，不是天数。代码核对的结果见开头：显著性检验已经只用周五行，但夏普和回撤是在重叠行上算的（第 5 节 D-3）。Numerai 对 20 天、60 天目标分别清除 8 个和 16 个 era [I67]，约为目标期限的 2 倍（推断：前提是 era 为周度）。本项目 `embargo_weeks: 1` 对 1 周目标刚好覆盖一个完整期限；方案 A 说「维持现状」，可以保留，但建议在 DECISIONS.md 写一句理由。

Robeco 用 1,056 种设计组合说明，目标定义和训练窗口这类「人的选择」能把同一套信号的 Sharpe 从 0.08 拉到 1.82 [I16]。这与前表 [105] 的「非标准误」是同一件事，再次说明方案 K2 换标签、C2 选早停规则这些设计选择都必须在登记时固定。

### 2.5 日历与结构事件：日程是确定的，效应没有证据

**纳斯达克 100 的日程完全确定。** 季度再平衡和 12 月年度重构都在 3/6/9/12 月第三个周五之后的第一个交易日开盘生效，所以指数基金在**第三个周五收盘**调仓；公告在生效日前第 6 个交易日收盘后发布；参考日是 2/5/8/11 月的最后一个交易日 [I29]。特别再平衡由两条阈值触发：单一公司超过 24%，或「权重超过 4.5% 的公司合计」超过 48%。2023 年那次的时间表是：参考日 7 月 3 日，7 月 14 日公告，7 月 24 日开盘前生效 [I30]。2026 年 2 月的咨询结论取消了季度内的临时股本调整、改为在定期再平衡时剔除排名 125 名以外的成分股，并修改了 Fast Entry。新方法 2026-05-01 生效，第一次产生成分或权重变动预计在 2026-06-22 的季度再平衡 [I31]。笔记本身没有在 Cboe / CME 的规则里核实「第三个周五同时是季度期权、期货交割日」这一点，实施前要查证。

**它落在扇面的哪一根 K 线上。** 方案的主评分是周五收盘后对下一整周的预测。如果下一周就含第三个周五，这一周最后一根 15 分钟线就是指数基金调仓的收盘。所以第三个周五的效应只会体现在**目标周的最后 1–2 根 K 线**上，而那里扇面本来就最宽。机制上，个股层面有同行评审证据：期权到期周个股收益偏高、隐含波动下降，下一周略差 [I39]。但对**指数实现波动**的影响，四份笔记都没有找到可核实的研究。

**做市商 gamma 的证据在日内，不在周度。** 净 gamma 为负的日子，最后 30 分钟会延续当天前面的走势，之后几天反转（补表 [S35]）；个股层面，期权对冲会通过与信息无关的渠道影响波动和大幅波动的概率 [I34]；有一篇工作论文把 gamma 失衡与闪崩联系起来 [I35]。Cboe 用自己的全量方向数据得出相反结论：0DTE 做市商的净 gamma 太小，不影响日内波动 [I37][I38]；但 Cboe 是 0DTE 的发行方，有利益冲突。补表 B.5 已经判断日内动量对周度边际分布没有用，机构材料不改变这个结论；它可能影响的是周最高价、最低价的路径形状，属于下一轮。

**波动目标资金流：机制清楚，规模说不清。** 规则手册的共同点是取长短窗口的较大者、滞后 1–3 天、设缓冲带和触发条件 [I43][I44][I46][I28]；BofA 已经有直接挂钩 NDX、盘中再平衡的版本 [I47]。官方机构给出的规模口径差别很大：ECB 说最多 2 万亿美元、但贡献难以量化 [I42]，IMF 2026 说动态波动策略约 6000 亿美元 [I74]。BIS 记录了 2018 年 2 月 5 日波动率 ETP 在尾盘的反馈循环 [I70]，以及 2024 年 8 月套息交易平仓放大波动 [I71]。后者直接支持模型已在用的 AUDJPY、JPY=X 特征。由此可以推出一个时间结构：周五收盘后的波动跳升，要到下周一、二才触发规则化的减仓（推断，没有验证）。这可以做成下周一、二的方差倍数，或「短窗口刚穿过长窗口」这类触发事件特征。但它和 HAR 的 RV 分量高度共线，增量很可能很小，所以放到下一轮。

**两条稳健性提醒。** 第一，VIX 用期权**报价**而不是成交价计算，2024-08-05 那种极端日，买卖价差扩大会把读数推高到超过预期波动的实际变化 [I72]。方案 K5 的 HAR-X 用对数尺度，已经压缩了单日跳升；但 `review.py` 应当单独标出「VIX 跳升远大于已实现波动」的日子，看 ACI 是否因此过度加宽。第二，IMF 指出，2020 年后熊市的平均跌幅更深，0DTE 占比两年内从约 40% 升到约 60% [I74]。这意味着 2013–2019 年的尾部频率可能低估了现在的风险，也支持方案 A3 的在线校准和 D2 的 e-detector。

### 2.6 免费新数据：Cboe CSV 和 OFR FSI 能拿到，但多数是回算的，或与 VIX 族共线

| 序列 | 免费历史起点（已核实） | 正式实时发布 | 与现有特征的关系 | 本轮处理 |
|---|---|---|---|---|
| VXN | Cboe CSV 2009-09-14 [I53]；FRED VXNCLS 2001-02-02（补表 [S5]） | 早已发布 | 方案 K5 已计划使用 | 保留 FRED 作主来源，用 Cboe CSV 交叉核对 |
| VIX9D、VVIX、SKEW | VIX9D 2011-01-04，VVIX 2006-03-06，SKEW 1990-01-02 [I53] | 早已发布 | 模型已经通过 Yahoo 在用 | 可以把数据源换成 Cboe 官方 CSV，并加异常值检查：官方 CSV 里 VVIX 在 2006-03-15 的值是 15.71，明显是坏值 [I53]；SKEW 的历史可能被重算（补表 [S13]） |
| COR1M / COR3M / COR6M / COR1Y | 2006-01-03 [I53] | COR3M 2021-07，其他期限 2022-07（检索摘要 [I51]） | 指数波动 ≈ 平均相关 × 平均个股波动，COR 是 VIX 里「相关性」那一部分 | 下一轮；2021 年以前是**回算**的 |
| DSPX、VIXEQ | 2014-06-19 [I53] | DSPX 2023-09-27（检索摘要 [I54]） | 和 COR 高度共线，只能二选一 | 下一轮；保留集之前的实时发布期只有约 3 个月 |
| VIX1D | 2022-05-13 [I53] | 2023-04-24（检索摘要 [I55]） | — | 不进训练，样本太短 |
| Cboe put/call | 2006-11-01 至 **2019-10-04**，2012 年口径变过一次 [I56] | — | — | 不用 |
| OFR FSI | 2000-01-03，日度 [I58] | 数据比发布日晚 2 个工作日 | 有波动率、融资等 5 个子类；与 VIX、NFCI 共线 | 下一轮，低优先 |
| CME CVOL | 只有二手报道，没找到股指品种 [I57] | 2020-11 | — | 不用 |

文献对这些指数的支持停在「收益」和「定价」上。相关性风险有定价（同行评审 [I65]）；从指数期权和个股期权联合提取的预期相关性，能在样本内和样本外预测未来 1 年以内的市场超额收益（工作论文 [I66]）。四份笔记都**没有**找到它们能预测下周指数已实现波动或尾部事件的核实证据。再加上回算历史的问题，这一组只适合下一轮作为 HAR-X 的一个候选，而且 COR1M 与 DSPX/VIXEQ 只能选一个。

### 2.7 不适用的部分及理由

**截面因子库**都不能做实时特征。French 数据库虽然有周度三因子，但到 2026-12-11 只更新到 10 月底，发布滞后超过一个月 [I75]；JKP 和 OSAP 是月度或日度的截面组合，同样依赖 CRSP 的定期更新 [I76][I77]；AQR 的 BAB、QMJ、HML 有日度数据，但每月更新一次 [I5]，TSMOM 因子是月度 [I6]。它们唯一的用处是事后归因：在 `review.py` 里看大误差周是否集中在动量崩溃或剧烈反转的周，不进模型，所以不涉及时点泄漏。

**Qlib Alpha158/360 和 101 Formulaic Alphas** 的核心操作是截面排序和行业中性化，对 QQQ 一个标的没有信息 [I68][I69]；101 alphas 的持有期只有 0.6–6.4 天，而且收益与波动强相关，也就是大量暴露在本项目已经直接建模的波动上 [I69]。Alpha158 里的时间序列算子（RSQR、IMAX/IMIN、CNTP、QTLU/QTLD 等）最多能当 `qqq mine` 的候选清单，查漏补缺；但每加一个候选都要计入 N。Qlib 的标签写成 `Ref($close, -2)`，说明业界惯例与铁律 1 一致：负向位移只出现在标签里 [I68]。

**风险模型商的风格因子**（Barra 的风格因子，FTSE 的动量、低波定义）是给个股打分用的；落到 QQQ 自己身上，就退化成「过去 12-1 个月收益」「5 年周波动」，项目里大概率已有同类特征 [I24][I32]。Barra 的特征因子调整是为组合优化服务的，与单指数无关 [I24]。

**体制分类与全天候框架**：Two Sigma 的作者明确说体制模型不做预测，体制切换快、持续性差 [I20]；Bridgewater 的 All Weather 明确不预测 [I22]；Invesco 用的是月度自有指标 [I23]；Winton 的公开材料没有参数 [I21]。

**期权持仓与衍生品数据**：GEX / NGE 的历史需要 OptionMetrics 这类付费数据，SqueezeMetrics 的免费历史无法确认 [I36]；Cboe 的 put/call 免费数据停在 2019 年 [I56]；CVOL 没有股指品种 [I57]。风险中性密度方案 C0 已经排除（补表 [S14][S15]），本轮没有新的机构材料改变这一点。

**估值择时**：1 个月 R² 为 0.00，按周只会更弱 [I4]。**规则手册里的杠杆上限、换手缓冲**是仓位管理规则，本项目不做仓位，用不上 [I28][I43]。**Numerai 的特征中性化**不宜当训练技巧，但可以作为一个可选诊断：把 P(涨) 对 VIX 水平、近期收益逐周中性化，看剩下的部分还有没有预测力，以检验「方向信号」是不是只是波动的影子 [I67]。

---

## 3. 建议按「证据 × 匹配度 ÷ 代价」排序

| # | 建议 | 改方案哪一处 | 证据强度与类型 | 代价 | 是否占 C1 名额 | 依据 |
|---|---|---|---|---|---|---|
| 1 | **评分卡改按周口径**：`strat_sharpe`、`bh_sharpe`、`*_maxdd` 只在 `week_end == 1` 的行上算；`n_weeks` 改名为行数，或直接改用 `n_wk`；新加的 path 指标（B5）一律在周五锚点上做检验；旧行的这几列在 DECISIONS.md 注明不可比 | B5；随 A5 登记「更正」 | **中**：开源文档（Numerai）+ 前表 [84]（重叠观测的推断）+ 本文代码核对 | 极低 | 不占（修错） | [I67]；前表 [84] |
| 2 | **NFCI 节假日滞后**：节假日周改为周四才算已知（按 `holidays.csv` 判断，或保守地把 `lag_days` 设为 6）。只影响节假日周周三的日度预测，不影响周五锚点 | 阶段 A 加一条（A2 的同类），并更正 DECISIONS.md 2026-12-11 NFCI 条的对齐说法；`configs/base.yaml`、`features/build.py` | **中**：机构文档（芝加哥联储发布规则） | 极低 | 不占（修错） | [I62] |
| 3 | **偏差统计量**：周五锚点上算 b_w = r_w/σ̂_w；报告全期 B、滚动 52 周 B 及 5%/95% 带、MRAD；用自助法或 t 分布模拟区间，合格带以约 1.03 为中心；在 κ/ACI 校准前后各算一次 | 0.4 辅助数字；B3、B5（加列 `bias_b, bias_b_pre, mrad52`）；D4 画滚动曲线 | **中**：机构文档（MSCI、Bloomberg），有解析区间和肥尾模拟 | 低 | 不占（度量） | [I24][I25] |
| 4 | **三个零拟合波动基线**：零均值 EWMA-20 天、RM2006（CRAN 默认参数）、max(20 日, 60 日)，乘 √h 换成周度；各自套上 M 的扇面零件，算偏差分和原始 CRPS，与 K0 同表报告 | B7②；C2 报告（不参与挑冠军） | **中偏强**：同行评审（Man，JPM 2018）+ 机构文档（RM2006、MSCI） | 低到中：RM2006 约几十行 numpy，无新依赖 | 不占（诊断） | [I7][I26][I27][I28]；[I12] |
| 5 | **试验计数口径**：N 计入 `qqq mine` 的 453 个候选和各 `tune-*` 的网格大小；按方向族、波动族分开计数；数据变换（半衰期、缩放、截尾）列为登记项；experiments.csv 加「阶段」与累计试验数字段 | C2「门槛要计入已经做过的试验次数」 | **中偏强**：同行评审（RA 协议）+ 机构文档（Man） | 低 | 不占（流程） | [I12][I10][I11]；前表 [101][102] |
| 6 | **冠军的单参数敏感性**：每个登记的连续参数各往两侧挪一档；领先 K0 的幅度掉一半以上，判为孤立尖峰，不采纳 | C2 冠军条件加第 4 条 | **中**：机构文档（Man 圆桌、Dimensional 实例） | 中：每个参数多跑 2 次 | 不占（流程；重跑计入 N） | [I11][I14] |
| 7 | **K5 登记前写清**：HAR / HExp 一律用零均值平方收益；预热期 ≥ 3 个最慢半衰期写进 `configs/`（HExp 质心 125 天 ≈ 半衰期 87 天，即约 261 个交易日，本文自算）；在 DECISIONS.md 引用 RM2006「各资产通用的长记忆参数」，作为中心化面板共用系数和 HExp 的旁证 | K5（定义细化） | **中**：同行评审（Man）+ 机构文档（RM2006）+ 补表 [S44] | 极低 | 不新增（K5 原名额） | [I7][I26]；补表 [S44] |
| 8 | **横截面 VRA 诊断**：用 12 个 ETF 的样本外预测算 B_t 和 λ_t（半衰期 42 天，对照 168 天），与 z 的时间序列放在一起画，看有没有「进入危机低估、危机过后高估」的模式。需要先确认 walk-forward 是否保存了另外 11 个 ETF 的 OOF 预测（推断） | B7 加一项诊断；下一轮再决定是否用它替换 z | **中偏弱**：机构文档（USE4）；资产高度相关，效果存疑（推断） | 低 | 不占（诊断） | [I24]；方案 A1 |
| 9 | **第三个周五收盘倍数（可选）**：每月第三个周五（3/6/9/12 月同时是 NDX 季调或重构）最后 1–2 根 15 分钟线乘一个方差倍数；规则在 `data/calendar.py` 里按 `configs/` 生成，特别再平衡记在 `configs/events/`；只用于有指数日程的目标资产，映射写在配置里 | B0② 事件日历（作为可选项进入整体对照）；B7④ 先报告第三个周五收盘段的方差份额 | **弱**：日程是机构文档；个股层面有同行评审 [I39]；指数实现波动的效应**没有证据**（推断） | 低 | 不占（共用零件，计入 N） | [I29][I30][I31][I39] |
| 10 | **数据源与清洗**：VIX9D、VVIX、SKEW 改从 Cboe 官方 CSV 取，与 Yahoo 交叉核对；VXN 保留 FRED，用 Cboe CSV 核对；加离群值检查 | `data/sources.py`；K5 的数据口径 | **中**：数据页（官方） | 低 | 不占（基础设施） | [I53][I49]；补表 [S5][S13] |
| 11 | **复盘增强**：标出「VIX 跳升远大于已实现波动」的日子；e-detector 报警时看是 12 个 ETF、三个头同时报警，还是只有一个头；趋势四状态作复盘分层；事后对照 French 的日度 Mom、ST_Rev | D1、D2、`review.py` | **中偏弱**：政策报告（BIS）+ 机构文档（Man）+ 同行评审（月度 [I13]） | 低 | 不占（复盘） | [I72][I70][I11][I13][I75] |
| 12 | 波动目标资金流的状态特征：合成敞口的周变化、「短窗口穿过长窗口」触发事件、周一/周二方差倍数 | 下一轮 | **弱**：规则手册给出机制，ECB / IMF 说规模无法量化；与 HAR 共线 | 中 | 下一轮 | [I43][I44][I46][I42][I74] |
| 13 | COR1M 或 DSPX/VIXEQ（二选一）进 HAR-X | 下一轮 | **弱**：同行评审只到定价 [I65]，收益预测是工作论文 [I66]；2021/2023 年以前是回算历史 | 中：新数据源 | 下一轮 | [I50][I53][I65][I66] |
| 14 | gamma 状态代理：用 5 分钟数据算过去 N 天尾盘 30 分钟收益与当天前段收益的滚动相关，用来调整扇面尾段的方差和自相关 | 下一轮（先做诊断） | **弱**：机制有同行评审，但证据在日内；Cboe 的反证有利益冲突；代理本身是推断 | 中 | 下一轮 | 补表 [S35]；[I34][I35][I37][I38] |
| 15 | OFR FSI 作为宏观组对照 | 下一轮，低优先 | **弱**：机构文档；与 VIX、NFCI 共线；修订政策没有核实 | 低 | 下一轮 | [I58] |

**不建议做**（理由见 2.1、2.7）：任何方向型日历或择时输入，包括时间序列动量、估值、月末窗口、再平衡压力、FOMC 前漂移；截面因子库作实时特征；Qlib / 101 alphas 整套引入；GEX、put/call、CVOL、VIX1D 进训练；体制分类当预测特征；把银行规则里的杠杆和换手规则搬进扇面。

---

## 4. 候选名额：机构材料不需要任何新名额

方案 C1 固定 6 个名额（K0–K5），登记后不增不减；改「怎么量」的、所有候选共用的、修错的都不占名额，但必须在登记前（影响 B6 的要在 B6 前）定稿。按这条规则，上表 15 条可以分成五类：

**修错，不占名额，进阶段 A 并随 A5 登记「更正」**：#1（评分卡改按周口径）、#2（NFCI 节假日滞后）。#1 只改报告口径，不改任何预测；#2 改特征，要重跑回测。两条都要在 B6 第一次测量之前完成。

**度量与流程，不占名额，进 B3/B5/B7/C2**：#3（偏差统计量）、#4（零拟合基线）、#5（试验计数口径）、#6（敏感性检查）、#8（VRA 诊断）、#11（复盘增强）。其中 #5 必须在「统计已用试验次数 N」（方案「顺序与检查点」第 4 步）之前定下口径，否则 N 会少算。#4 如果在 B6 上显示 K0 赢不了 EWMA-20 天扇面，**不能**因此临时加一个候选（名额已锁），只能照实登记，交给下一轮或 P5 影子模式处理。

**共用零件，不占名额，但计入 N**：#9（第三个周五收盘倍数）。按方案 B0 的规则，共用零件只比 O 扇面的原始 CRPS，整体采纳或整体放弃，不逐项挑。#9 证据最弱，放进整包会拖累其他有证据的零件，所以把它设为**可选项**：在 B0 登记前由用户决定是否放进整包（第 5 节 D-4）。

**候选定义的细化，不新增名额**：#7（K5 的零均值、预热期和 RM2006 旁证）、#10（K5 的数据口径）。它们只是把 K5 写得更准确，不改变 K5 是什么。

**下一轮**：#12（波动目标资金流）、#13（COR / DSPX）、#14（gamma 代理）、#15（OFR FSI），再加上「VRA 替换 z」（取决于 #8 的诊断）、「趋势状态 / 快趋势接大跌头」、「max(20, 60) 作大跌头的保守波动输入」。这些与补表已列的下一轮候选（财报跳空、rough HAR、精简 SHAR、在线 CRPS 组合、比特币波动、ADX 等）合并成一个候选池；下一轮登记时，仍然按「证据 × 代价」只挑能放进 6 个名额的那几个。

结论：33 家机构的公开材料里，**没有一项证据强到需要替换 K1–K5 中的任何一个**。方案目前的名额分配（K1 扇面结构、K2 波动标签与 QLIKE、K3 多任务权重、K4 分布头、K5 HAR 腿升级）保持不变。机构材料的主要贡献是让「现行分」和「冠军」的比较更可信：用基线说明神经网络到底赢了谁，用偏差统计量说明扇面是宽是窄，用更宽的 N 和敏感性检查说明冠军不是运气。

---

## 5. 七件事要由用户或 DECISIONS.md 拍板

**D-1 NFCI：修订偏差已登记接受，但两点新情况需要补登。** 芝加哥联储每周都会修订 NFCI 的历史值，来源包括新数据、数据修订和权重变化，幅度「通常很小」，月初较明显 [I62]。用户已在 DECISIONS.md（2026-12-11）登记接受这一偏差，约束是「若之后发现宏观特征对冠军贡献很大，再重新评估是否改用 ALFRED」。本轮发现两点。第一，**节假日周发布顺延到周四** [I62]，那一周周三收盘的日度预测会用到尚未发布的值。这不是修订问题，而是对齐错误，应按 #2 修正，同时更正该条登记里「`lag_days: 5` 的对齐正确」的说法。第二，挖因子测的 453 个方向候选里，**唯一**通过 BH 多重检验的 `mined_chg_NFCI_5`（t = −4.44），以及已入选 mined 组的 `mined_z_NFCI_60`，都建立在修订后的 NFCI 上。机构证据一致认为周度方向几乎不可预测（2.1 节），而全场最强的方向信号恰好来自一个会修订的序列，这本身就是警讯（推断）。建议把那条登记里「重新评估」的触发条件写得更具体：mined 组里任何 NFCI 派生因子启用前，或任何候选的 NFCI 特征组「去掉再重训」归因（方案 B7③）显著时，先用历史版本数据复核。ALFRED 能否覆盖 NFCI 的历史版本，本轮没有核实。OFR FSI 能不能当成不修订的替代品，也要等核实它的修订政策之后再说。

**D-2 Cboe 回算历史的使用口径。** COR3M 2021 年 7 月才正式发布，其他期限 2022 年 7 月（检索摘要 [I51]）；DSPX 2023 年 9 月 27 日（检索摘要 [I54]）。白皮书明确说更早的值是「backtested calculation」[I50]。按回算规则，计算本身不用未来数据，但方法是在见过整段历史之后才设计的。在保留集起点（2024-01-01）之前，COR1M 的实时发布期只有约 18 个月，DSPX/VIXEQ 只有约 3 个月。也就是说，下一轮如果在 2016–2023 年上挑选这些特征，挑选依据几乎全是回算值。启用前要在 DECISIONS.md 登记这一点，并规定只在 2022 年之后的实时发布期上单独报告一次。

**D-3 评分卡在重叠日度行上的数字。** 本文核对了 `validation/scorecard.py` 和 `targets.make_targets_daily`：`dir_pvalue`、`conf_pvalue` 已经只用周五行，这是对的；但 `strat_sharpe`、`bh_sharpe`（√52 年化）和 `strat_maxdd`、`bh_maxdd`（连乘）是在日度重叠行上算的，`n_weeks` 实际是行数。要决定的是：照 #1 修正，并在 DECISIONS.md 注明 P4.7 以后 experiments.csv 里这几列与之前不可比（CLAUDE.md 要求改评估口径时注明）。方案 B5 新增的 path 指标从一开始就只在锚点上做检验。

**D-4 第三个周五收盘倍数要不要进 B0 整包。** 证据只有日程（机构文档）和个股层面的期权到期周研究（2013 年）。放进去，整包可能因为它被拖累；不放，就要等下一轮。建议默认**不放**，先在 B7④ 报告第三个周五收盘段的方差份额，下一轮再用数据决定。请用户在 B0 登记前确认。

**D-5 纳斯达克 100 方法改版。** 2026-05-01 起的新方法把更多调整集中到季度再平衡日，第一次影响预计在 2026-06-22 [I31]。这次改版落在保留集和实盘期内，训练样本里没有同类日子。建议在 DECISIONS.md 记为制度性变化；D2 的 e-detector 如果在 2026 年 6、9、12 月的第三个周五附近报警，复盘时先考虑这个原因。

**D-6 试验计数的分族规则。** #5 要求把 453 个挖因子候选计入 N，并按方向族、波动族分开。需要用户确认分族的边界，比如 HAR-X 的输入选择算哪一族；这条规则要在统计 N 之前定下。

**D-7（低优先）embargo 的理由。** `embargo_weeks: 1` 对 1 周目标刚好覆盖一个完整期限；Numerai 的做法约为 2 倍期限 [I67]。方案 A 说「维持现状」，建议在 DECISIONS.md 补一句理由，不必改动。

---

## 结论

机构材料最有价值的地方，不是给了新因子，而是给了**参照系**。几十年来，系统化资管、风险模型商和银行指数台都在做同一件事：把波动估准、把风险预测的偏差量出来、把自己骗自己的机会堵住；而在周度股指方向上，他们公开承认没有办法 [I4][I15]。这让本项目的定位更清楚：扇面的分数主要来自波动，波动上真正要回答的问题，是「神经网络加 HAR 能不能赢过一条 20 天的 EWMA」。这个问题方案原来没有直接问，而回答它的代价只是几十行 numpy。

第二个变化来自代码核对。挖因子找到的最强方向信号，建立在一个每周都在修订的序列上。这不是机构文献直接告诉我们的，而是把机构的一致结论（方向不可预测）和本项目自己的数据放在一起才看出来的矛盾。在 B6 第一次测量之前，先把 NFCI 的口径、评分卡的周口径和试验计数的口径定下来，比任何新特征都更能决定「现行分」和之后的冠军比较是否可信。

---

## 参考文献

**系统化资管与量化基金**

[I1] Moskowitz, T. J., Ooi, Y. H., & Pedersen, L. H. (2012). Time Series Momentum. *Journal of Financial Economics*（卷期未核实）. AQR. 同行评审. https://www.aqr.com/Insights/Research/Journal-Article/Time-Series-Momentum ；https://w4.stern.nyu.edu/facdir/lpederse/papers/TimeSeriesMomentum.pdf

[I2] Hurst, B., Ooi, Y. H., & Pedersen, L. H. (2017). A Century of Evidence on Trend-Following Investing. *Journal of Portfolio Management*. AQR. 同行评审（仅核实 AQR 摘要页）. https://www.aqr.com/Insights/Research/Journal-Article/A-Century-of-Evidence-on-Trend-Following-Investing

[I3] Babu, A., Levine, A., Ooi, Y. H., Schroeder, S., & Stamelos, E. (2020). You Can't Always Trend When You Want. *Journal of Portfolio Management*. AQR. 同行评审（仅核实 AQR 摘要页）. https://www.aqr.com/Insights/Research/Journal-Article/You-Cant-Always-Trend-When-You-Want

[I4] Asness, C., Ilmanen, A., & Maloney, T. (2017). Market Timing: Sin a Little. *Journal of Investment Management*. AQR. 同行评审. https://www.aqr.com/-/media/AQR/Documents/Insights/White-Papers/Market-Timing-Sin-a-Little.pdf

[I5] AQR. Datasets（列表页，2026-12 访问）. 数据库. https://www.aqr.com/Insights/Datasets

[I6] AQR. Time Series Momentum: Factors, Monthly（页面日期 2026-05-29）. 数据库. https://www.aqr.com/Insights/Datasets/Time-Series-Momentum-Factors-Monthly

[I7] Harvey, C. R., Hoyle, E., Korgaonkar, R., Rattray, S., Sargaison, M., & Van Hemert, O. (2018). The Impact of Volatility Targeting. *Journal of Portfolio Management*, 45(1), 14–33. DOI 10.3905/jpm.2018.45.1.014. Man Group / Duke. 同行评审. https://people.duke.edu/~charvey/Research/Published_Papers/P135_The_impact_of.pdf ；https://www.man.com/maninstitute/the-impact-of-volatility-targeting

[I8] Man Group (2018-02-28). Volatility is Back: Better to Target Returns or Target Risk? Man Institute. 机构文档. https://www.man.com/maninstitute/volatility-is-back-better-to-target-returns-or-target-risk

[I9] Man AHL (2023-01-04). The Need for Speed in Trend-Following Strategies. Man Institute. 机构文档. https://www.man.com/maninstitute/need-for-speed-trend-following

[I10] Harvey, C. R. (2015-06-28). Backtesting. Man Institute. 机构文档. https://www.man.com/maninstitute/backtesting

[I11] Man AHL Academic Advisory Board (2015-05). Overfitting and Its Impact on the Investor（圆桌纪要）. Man Institute. 机构文档. https://www.man.com/maninstitute/overfitting-and-its-impact-on-the-investor

[I12] Arnott, R., Harvey, C. R., & Markowitz, H. (2019). A Backtesting Protocol in the Era of Machine Learning. *Journal of Financial Data Science*, 1(1), 64–74. DOI 10.3905/jfds.2019.1.064. Research Affiliates / Duke. 同行评审（RA 官网 403，读 Duke 托管全文）. https://people.duke.edu/~charvey/Research/Published_Papers/P138_A_backtesting_protocol.pdf

[I13] Goulding, C. L., Harvey, C. R., & Mazzoleni, M. G. (2023). Breaking Bad Trends. *Financial Analysts Journal*. DOI 10.1080/0015198X.2023.2270084. Research Affiliates（初稿）/ Duke. 同行评审. https://people.duke.edu/~charvey/Research/Published_Papers/P167_Breaking_bad_trends.pdf

[I14] Dai, W., & Dong, A. (2023-10-31). We Found 30 Timing Strategies that "Worked"—and 690 that Didn't. Dimensional Fund Advisors. 机构文档. https://www.dimensional.com/us-en/insights/we-found-30-timing-strategies-that-worked-and-690-that-didnt

[I15] Dong, A. (2026-11-24). Can Machine Learning Forecast Premium Performance in Equities?（总结 DFA 论文 Premium Timing Is Unreliable—Even with Machine Learning, 2026-08）. Dimensional Fund Advisors. 机构文档. https://www.dimensional.com/us-en/insights/can-machine-learning-forecast-premium-performance-in-equities

[I16] Hanauer, M. X. (2024-12-17). Better by design: Why human choices matter for return predictions via machine learning. Robeco. 机构文档. https://robeco.com/en-uk/insights/2024/12/better-by-design-why-human-choices-matter-for-return-predictions-via-machine-learning

[I17] Robeco. Our groundbreaking papers（页面，未注日期）. 机构文档. https://robeco.com/en-uk/about-us/key-strengths/quant/our-groundbreaking-papers

[I18] Duncombe, W., & Kay, J. (2018-10-09). Introducing the Two Sigma Factor Lens. Two Sigma. 机构文档. https://www.twosigma.com/articles/introducing-the-two-sigma-factor-lens/

[I19] Two Sigma (2022). Revisiting the Two Sigma Factor Lens. 机构文档. https://www.twosigma.com/articles/revisiting-the-two-sigma-factor-lens

[I20] Botte, A., & Bao, D. (2021-10-06). A Machine Learning Approach to Regime Modeling. Two Sigma. 机构文档. https://www.twosigma.com/articles/a-machine-learning-approach-to-regime-modeling

[I21] Winton (2022-03-01). What is trend following? 机构文档. https://www.winton.com/what-is-trend-following

[I22] Bridgewater Associates (2012). The All Weather Story. 机构文档. https://www.bridgewater.com/research-and-insights/the-all-weather-story

[I23] de Longis, A., & Haghbin, D.（约 2020）. Dynamic Multifactor Strategies: A Macro Regime Approach. Invesco Investment Solutions. 机构文档（年份为笔记估计）. https://www.invesco.com/content/dam/invesco/uk/en/pdf/wp-dynamic-multifactor-strategies-a-macro-regime-approach.pdf

**指数与风险模型商**

[I24] Menchero, J., Orr, D. J., & Wang, J. (2011-08). The Barra US Equity Model (USE4): Methodology Notes. MSCI. 机构文档（官网需客户权限；读 top1000funds 托管全文，表格经文本抽取后按列对齐读取）. https://www.top1000funds.com/wp-content/uploads/2011/09/USE4_Methodology_Notes_August_2011.pdf ；https://www.msci.com/www/research-paper/the-barra-us-equity-model-use4/014291992

[I25] Menchero, J. (2017-01). MAC2 slide deck（Boston QWAFAFEW 演讲）. Bloomberg. 机构文档（演讲材料）. https://boston.qwafafew.org/wp-content/uploads/sites/3/2017/01/MAC2-Slide-Deck-Jan-2017-Menchero.pdf

[I26] Zumbach, G. (2006-08 初版，2007-01 修订). A gentle introduction to the RM 2006 methodology. RiskMetrics Group（现属 MSCI）. 机构文档. https://www.msci.com/resources/research/technical_documentation/RM2006_introduction.pdf ；完整技术文档需注册：https://www.msci.com/research-and-insights/paper/rm2006-the-riskmetrics-2006-methodology

[I27] Trucios, C. (2020-11-08). RM2006: RiskMetrics 2006 Methodology, R package version 0.1.1. CRAN. 开源文档（非供应商；参数按函数签名顺序对应）. https://cran.r-project.org/web/packages/RM2006/RM2006.pdf

[I28] MSCI (2022-09). MSCI Risk Control Indexes Methodology. 机构文档. https://www.msci.com/eqb/methodology/meth_docs/MSCI_Risk_Control_Indexes_Methodology_Sept2022.pdf

[I29] Nasdaq (2026，2026-05-01 生效，PDF 元数据 2026-04-30). Nasdaq-100 Index Methodology. 机构文档. https://indexes.nasdaqomx.com/docs/methodology_NDX.pdf

[I30] Nasdaq (2023-07-07). The Nasdaq-100 Index Special Rebalance. 机构文档（公告）. https://indexes.nasdaqomx.com/docs/NDX_SpecialRebalance_2023.pdf

[I31] Nasdaq (2026，PDF 元数据 2026-03-30). Nasdaq-100 Index Consultation February 2026 – Summary of Responses and Conclusion. 机构文档. https://indexes.nasdaqomx.com/docs/Nasdaq-100_Index_Consultation_February_2026_Summary_of_Responses_and_Conclusion.pdf

[I32] FTSE Russell / LSEG (2026-07). FTSE Global Factor Index Series Ground Rules, v8.8. 机构文档. https://www.lseg.com/content/dam/ftse-russell/en_us/documents/ground-rules/ftse-global-factor-index-series-ground-rules.pdf

[I33] SimCorp. Axioma factor risk models（产品页，未注日期）. 机构文档（产品页）. https://www.simcorp.com/solutions/point-solutions/axioma-factor-risk-models

**卖方量化、衍生品研究与相关学术文献**

[I34] Ni, S. X., Pearson, N. D., Poteshman, A. M., & White, J. (2021). Does Option Trading Have a Pervasive Impact on Underlying Stock Prices? *Review of Financial Studies*, 34(4), 1952–1986. DOI 10.1093/rfs/hhaa082. 同行评审（仅核实摘要）. https://ideas.repec.org/a/oup/rfinst/v34y2021i4p1952-1986..html

[I35] Barbon, A., & Buraschi, A. (2021-03-19 修订). Gamma Fragility: Asset Pricing Implications of Delta-Hedging. 工作论文（仅核实摘要）. https://abarbon.com/papers/gamma-fragility

[I36] SqueezeMetrics (2016-03 初版，2017-12 修订). Gamma Exposure: Quantifying Hedging Pressure. 机构文档（数据商白皮书，第三方托管）. https://slopeofhope.com/wp-content/uploads/2020/11/GEX-white_paper.pdf

[I37] Xu, M. (2023-09-08). Volatility Insights: Much Ado About 0DTEs. Cboe Global Markets. 机构文档（发行方自评，利益冲突）. https://www.cboe.com/insights/posts/volatility-insights-evaluating-the-market-impact-of-spx-0-dte-options

[I38] Xu, M. (2025-05-02). 0DTEs Decoded: Positioning, Trends, and Market Impact. Cboe Global Markets. 机构文档（发行方自评，利益冲突）. https://www.cboe.com/insights/posts/0-dt-es-decoded-positioning-trends-and-market-impact

[I39] Stivers, C., & Sun, L. (2013). Returns and option activity over the option-expiration week for S&P 100 stocks. *Journal of Banking & Finance*, 37(11), 4226–4240. DOI 10.1016/j.jbankfin.2013.07.030. 同行评审（仅核实摘要）. https://ideas.repec.org/a/eee/jbfina/v37y2013i11p4226-4240.html

[I40] Etula, E., Rinne, K., Suominen, M., & Vaittinen, L. (2020). Dash for Cash: Monthly Market Impact of Institutional Liquidity Needs. *Review of Financial Studies*, 33(1), 75–111. DOI 10.1093/rfs/hhz054. 一作当时任职 Goldman, Sachs & Co. 同行评审. https://acris.aalto.fi/ws/portalfiles/portal/40965155/hhz054.pdf

[I41] Harvey, C. R., Mazzoleni, M. G., & Melone, A. (2025-03，2026-01 修订). The Unintended Consequences of Rebalancing. NBER Working Paper 33554. 工作论文（仅核实摘要）. https://www.nber.org/papers/w33554

[I42] Vassallo, L., Hermans, L., & Kostka, T. (2020-05). Volatility-targeting strategies and the market sell-off. ECB Financial Stability Review, Box. 政策报告. https://www.ecb.europa.eu/pub/financial-stability/fsr/focus/2020/html/ecb.fsrbox202005_02~f6616db9be.en.html

[I43] Barclays (2022-06-27). Barclays Trailblazer Sectors 5 Index, Underlying Supplement（SEC 424B2）. 机构文档（规则手册）. https://www.sec.gov/Archives/edgar/data/312070/000095010322011304/dp169384_424b2-underl.htm

[I44] Goldman Sachs (2022-02-04). GS Momentum Builder Multi-Asset 5S ER Index Methodology（Solactive 托管）. 机构文档（规则手册）. https://solactive.com/wp-content/uploads/2022/02/GS-Momentum-Builder-Multi-Asset-5S-ER-Index-Methodology.pdf

[I45] J.P. Morgan (2020-04-08). J.P. Morgan Mojave Index (JPUSMOJ5), Underlying Supplement No. 4-I（SEC 424B2）. 机构文档（规则手册；附录 A 未读）. https://www.sec.gov/Archives/edgar/data/19617/000095010320007219/dp124357_424b2-jpusmoj5.htm

[I46] Citi (2021-05-11). Citi Radar 4 Excess Return Index, Index Supplement IS-07-02（SEC 424B2）. 机构文档（规则手册）. https://www.sec.gov/Archives/edgar/data/831001/000095010321007031/dp150735_424b2-isis0702.htm

[I47] BofA / Merrill Lynch (2026-11). Nasdaq Fast Convergence Index, Powered by BofA (BOFANFCC) factsheet. 机构文档（产品资料）. https://gmi.ml.com/electronic_media/ESPG/docs/BOFANFCC/factsheet.pdf

[I48] Palomar, D. P. *Portfolio Optimization*，8.2 节「Seven Sins」（转述 Luo 等 2014，Deutsche Bank Markets Research，原 PDF 404）. 二手. https://portfoliooptimizationbook.com/book/8.2-seven-sins.html

**交易所、公共机构与开源因子库**

[I49] Cboe Global Markets. VIX Historical Data（页面）. 数据页. https://www.cboe.com/tradable_products/vix/vix_historical_data/

[I50] Cboe Global Markets (2021). Cboe Implied Correlation Index (COR3M) White Paper, v1.0.5. 机构文档. https://cdn.cboe.com/resources/indices/documents/Implied_Correlation-WhitePaper-v1.0.5.pdf

[I51] Cboe Global Markets (2021-07-01; 2022-07-18). COR3M 发布与隐含相关性指数扩展的新闻稿. 机构文档（仅检索摘要，原文未逐页打开）. https://ir.cboe.com/news/news-details/2021/Cboe-Announces-Launch-of-New-Cboe-3-Month-Implied-Correlation-Index-07-01-2021/default.aspx ；https://ir.cboe.com/news/news-details/2022/Cboe-Expands-Implied-Correlation-Index-Suite-Adds-Eight-Additional-Volatility-Related-Indices-07-18-2022/default.aspx

[I52] Cboe Global Markets. Implied Correlation Indices（页面）. 机构文档. https://cboe.com/us/indices/implied/

[I53] Cboe Global Markets. 日度历史 CSV（COR1M、COR3M、DSPX、VIXEQ、VXN、VIX1D、VVIX 等，2026-12-10 数据，起始日为本轮直接读取）. 数据页. https://cdn-api.cboe.com/api/global/us_indices/daily_prices/COR1M_History.csv ；…/COR3M_History.csv ；…/DSPX_History.csv ；…/VIXEQ_History.csv ；…/VXN_History.csv ；…/VIX1D_History.csv ；…/VVIX_History.csv

[I54] Cboe Global Markets & S&P Dow Jones Indices (2023). Cboe S&P 500 Dispersion Index 发布新闻稿与方法文档. 机构文档（仅检索摘要）. https://ir.cboe.com/news/news-details/2023/Cboe-Global-Markets-and-SP-Dow-Jones-Indices-to-Launch-the-Cboe-SP-500-Dispersion-Index-on-September-27/default.aspx ；https://cdn.cboe.com/resources/indices/documents/methodology-the-dispersion-index.pdf

[I55] Cboe Global Markets (2023). VIX1D 分析文章与方法文档. 机构文档（仅检索摘要；起始日由 CSV 独立核实）. https://www.cboe.com/insights/posts/how-the-vix-1-d-index-performance-compares-to-the-vix-index-and-other-volatility-indices-in-11-charts ；https://cdn.cboe.com/resources/indices/governance/Volatility_Index_Methodology_Cboe_1-Day_Volatility_Index.pdf

[I56] Cboe Global Markets. Put/call ratio CSV（totalpc、equitypc、indexpc，2006-11-01 至 2019-10-04）. 数据页. https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/totalpc.csv ；https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/indexpc.csv

[I57] Markets Media (2020-11-18). CME Launches Implied Volatility Indexes. 二手（cmegroup.com 超时，官方页面未打开）. https://www.marketsmedia.com/cme-launches-implied-volatility-indexes/

[I58] Office of Financial Research. OFR Financial Stress Index（页面与 fsi.csv，2000-01-03 至 2026-12-09）. 机构文档 / 数据页. https://www.financialresearch.gov/financial-stress-index/ ；https://www.financialresearch.gov/financial-stress-index/data/fsi.csv

[I59] Monin, P. J. (2017). The OFR Financial Stress Index. OFR Working Paper 17-04（后刊于 *Risks*, 2019）. 工作论文（仅检索摘要）. https://www.financialresearch.gov/working-papers/files/OFRwp-17-04_The-OFR-Financial-Stress-Index.pdf

[I60] Office of Financial Research (2023). Transition to Alternative Reference Rates in the OFR Financial Stress Index. OFR Working Paper 23-07. 工作论文（仅检索摘要）. https://www.financialresearch.gov/working-papers/files/OFRwp-23-07-transition-to-alternative-reference-rates-in-ofr-financial-stress-index.pdf

[I61] Federal Reserve Bank of Chicago. About the NFCI（页面）. 机构文档. https://www.chicagofed.org/research/data/nfci/about

[I62] Federal Reserve Bank of Chicago. NFCI Current Data（页面：发布时间、节假日顺延、每周修订）. 机构文档. https://www.chicagofed.org/research/data/nfci/current-data

[I63] Boyarchenko, N., Crump, R. K., Kovner, A., & Shachar, O. (2021-01，2024-09 修订). Corporate Bond Market Distress. Federal Reserve Bank of New York Staff Report 957. 工作论文. https://www.newyorkfed.org/research/staff_reports/sr957

[I64] Lucca, D. O., & Moench, E. (2018-11-26). The Pre-FOMC Announcement Drift: More Recent Evidence. *Liberty Street Economics*（NY Fed 博客）. 机构文档（官方博客）. https://libertystreeteconomics.newyorkfed.org/2018/11/the-pre-fomc-announcement-drift-more-recent-evidence.html

[I65] Driessen, J., Maenhout, P. J., & Vilkov, G. (2009). The Price of Correlation Risk: Evidence from Equity Options. *Journal of Finance*, 64(3), 1377–1406. 同行评审（仅检索摘要）. https://ideas.repec.org/a/bla/jfinan/v64y2009i3p1377-1406.html

[I66] Buss, A., Schönleber, L., & Vilkov, G. (2018-12-18). Expected Correlation and Future Market Returns. CEPR DP12760 / AEA 2019 会议论文. 工作论文（已读摘要页；未查到期刊发表记录）. https://topcat.aeaweb.org/conference/2019/preliminary/paper/H8b9eReG

[I67] Numerai. Numerai Tournament Docs: Data; Models（2026 在线版，数据 v6）. 开源文档. https://docs.numer.ai/numerai-tournament/data ；https://docs.numer.ai/numerai-tournament/models

[I68] Microsoft. Qlib documentation – Data Layer；`qlib/contrib/data/loader.py`（GitHub main）. 开源文档. https://qlib.readthedocs.io/en/latest/component/data.html ；https://raw.githubusercontent.com/microsoft/qlib/main/qlib/contrib/data/loader.py

[I69] Kakushadze, Z. (2016). 101 Formulaic Alphas. arXiv 1601.00991（v3，2016-03-18）；*Wilmott Magazine*, 2016(84), 72–80. WorldQuant. 行业杂志（非学术同行评审）. https://arxiv.org/abs/1601.00991

[I70] Bank for International Settlements (2018-03). The equity market turbulence of 5 February: the role of exchange-traded volatility products. *BIS Quarterly Review*, Box（同期主文 Volatility is back）. 政策报告. https://www.bis.org/publ/qtrpdf/r_qt1803t.htm ；https://www.bis.org/publ/qtrpdf/r_qt1803a.htm

[I71] Aquilina, M., Lombardi, M., Schrimpf, A., & Sushko, V. (2024-08-27). The market turbulence and carry trade unwind of August 2024. BIS Bulletin No 90. 政策报告. https://www.bis.org/publ/bisbull90.htm

[I72] Todorov, K., & Vilkov, G. (2024-10-29). Anatomy of the VIX spike in August 2024. BIS Bulletin No 95. 政策报告. https://www.bis.org/publ/bisbull95.htm

[I73] Antoshin, S., Cortes, F., Kerry, W., & Piontek, T. (2018-05-03). Volatility Strikes Back. IMF Blog. 政策报告（官方博客）. https://www.imf.org/en/blogs/articles/2018/05/03/volatility-strikes-back

[I74] International Monetary Fund (2026-04). *Global Financial Stability Report*, Chapter 1. 政策报告（约 11 万字符，读了前 10 万字符）. https://www.imf.org/-/media/files/publications/gfsr/2026/april/english/text.pdf.md

[I75] French, K. R. Kenneth R. French Data Library. Dartmouth Tuck School of Business. 开源数据库（三因子周度、动量与短期反转日度详情页已核实）. https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html ；https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_factors.html

[I76] Jensen, T. I., Kelly, B., & Pedersen, L. H. JKP Global Factor Data（配套论文见前表 [104]）. 开源数据库. https://jkpfactors.com/

[I77] Chen, A. Y., & Zimmermann, T. Open Source Asset Pricing（数据 2026-10-28 更新；配套论文 *Critical Finance Review*, 2022）. 开源数据库与代码（GPL-2.0）. https://www.openassetpricing.com/ ；https://github.com/OpenSourceAP/CrossSection

### 未能核实（未作为证据使用）

- **机构原文打不开**：BlackRock Systematic 的信号衰减与过拟合材料；Acadian 的 crowding 研究（404）；S&P DJI 的 Index Mathematics、Risk Control 2.0、VIX 期货指数方法（403），摘要里的「0.94/0.97 双 EWMA 取大」「最高杠杆 150%」「S&P/JPX 用简单移动平均」都未核实；Northfield 的短期模型（隐含波动调整）；Morgan Stanley ETF-MAP（摘要称 5% 目标、60 日回看）；SG Vol Target BRIC（摘要称 18% 目标、1 个月波动、200% 上限）；Axioma 模型手册（摘要称短期模型方差半衰期 60 天、相关性 125 天）；RiskMetrics 1996 技术文档（「0.94 对应日度、0.97 对应月度」的选择依据）；Nasdaq VOLQ 方法；J.P. Morgan《Big Data and AI Strategies》（2017）；Two Sigma 的 Venn 因子数据与 crowding 因子定义；Robeco「Active Quant unboxed」（2025）；Robeco Global Factor Premiums 的 DataverseNL 数据包。
- **只读到检索摘要或二手**：Ni 等（2021）正文中「gamma 与波动显著负相关」的表述；Goulding–Harvey–Mazzoleni「Momentum Turning Points」（JFE 2023）正文；AQR「Craftsmanship Alpha」；Dittmann 等关于回购时点的工作论文与 Alpha Architect 的回购静默期短文；BNY Mellon「When billions move」与彭博关于 NDX 再平衡的报道；2023 年是否为 NDX 第三次特别再平衡；野村、高盛关于 CTA 与波动控制资金流的数字；Dim–Eraker–Vilkov 的 0DTE 论文；IMF 2018 年 4 月 GFSR 原文；NY Fed CMDI 的频率与起始日；Bloomberg 幻灯片里的「Q-stats」定义；Man「Need for Speed」的具体回看长度；美国结算周期缩短的 SEC 原文与日期；OPEX 遇节假日的顺延规则。

**统计**：核实机构 33 家（另有 10 家机构未能核实）；参考文献共 77 条，其中 27 条发表或版本日期在 2022 年及以后；11 条为同行评审期刊论文，51 条为机构文档（白皮书、方法文档、规则手册、产品资料、数据页，其中 7 条为官方机构政策报告或博客），6 条为工作论文，6 条为开源文档或数据库，1 条为行业杂志，2 条为二手转述。
