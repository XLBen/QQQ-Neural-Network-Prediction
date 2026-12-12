# 补充文献把扇面改进重心移向路径与监控

本轮补充检索的主要结论是：**对 QQQ 周度 15 分钟扇面而言，便宜、证据扎实的改进大多不在「加新输入」，而在扇面本身的度量与结构**。具体有四类。第一，从 15 分钟收盘价模拟出来的路径会**系统性低估**触及概率和周最高/最低价，这是离散监测的已知偏差 [S56]，方案 0.4 的路径护栏和 D3 的触及概率表都受影响。第二，日内 U 型并不固定，它会随时间和波动水平变化 [S19][S20][S21]。第三，NFP 这类 8:30 ET 发布的数据、FOMC 发布会时段、周末跳空，在现行模板里都没有单独建模 [S28][S30]。第四，「8 周滚动偏差分 < 0」这条报警规则可以换成误报率有保证的序贯检测 [S77][S78]。

期权隐含信息方面，项目已经用了 VIX、VIX9D、VIX3M、VVIX，剩下唯一有直接纳指证据、又能免费取得的是 **VXN**（FRED 从 2001-02-02 起有日度数据 [S5]）。在纳斯达克 100 上，把隐含波动加进 HAR，1 日 QLIKE 相对 HAR 降到 0.865 [S2]。但现行 HAR 腿已经含 log VIX，VXN 还能带来多少边际收益，没有文献能回答。CBOE SKEW 和各类期权尾部指标到周度预测期基本失效 [S10]，SKEW 的历史还可能被整体重算 [S13]，所以不建议加入。

波动模型方面，最可信的两项升级是：**12 个 ETF 按资产中心化后共用系数的面板 HAR** [S44]，以及 2026 年预印本里的 rough HAR [S42]（只有这一篇）。HARQ、HAR-J 和半方差在 2026 年的两份新样本研究里都没有胜过 HAR [S42][S43]。神经网络与 HAR 的 50/50 等权也有新证据支持保持不变 [S43]。

监控方面，e-process 能让「每周看一眼再决定换不换冠军」不至于变成 p-hacking [S73][S74]。代价是功效很低：每年约 50 个周度得分时，只有优势很大的挑战者才能在一两年内过门槛（推断）。

对 C1 的 6 个预先登记名额，本轮的结论是：多数建议属于修错、度量或 M 与 O 共用的零件，**不需要占名额**，但必须在 B6 第一次测量之前落地。真正需要名额的只有「HAR 腿升级」这一项。建议用它替换 K5 中证据最弱的部分（比特币波动、ADX）。

**阅读说明。**
- **编号**：本文「主题 A–E」是本轮的五个研究主题，小节编号写作 A.1、B.2 等；方案里的段落一律写成「方案 A3」「方案 D2」「方案 0.4」，二者不要混淆。
- **引用**：[Sn] 指本文文末参考文献；「前表 [n]」指上一轮报告 `docs/LITERATURE-path-score.md` 的参考文献。
- **非文献内容**：标「推断」的是研究笔记或本文自己的推理，标「本项目自算」的是笔记里的算术，二者都不是文献结论。
- **h 的定义**：周五收盘后的预测覆盖下一整周，周五 h = 5，周一 h = 4，周四 h = 1。

**对研究笔记的项目事实更正（已对照代码）。**
- **大跌概率的来源**：主模型 `mlp_har` 的大跌概率来自神经网络头，HAR 只参与波动的对数平均（`models/har.py`）。笔记中「大跌概率由 HAR 对数波动经 logistic 映射」只适用于基线模型 `har`。所以 HAR 腿的改进只会通过扇面宽度影响左尾，**不会直接改变 p_crash**。这也是 D.5 建议做「左尾一致性诊断」的原因。
- **HAR 日分量的口径**：`own_har_1d` 已经是「隔夜跳空 + 开高低收估计的盘中波动」（Garman–Klass 型，`features/market.py`）。D.1 中「把极差估计量和隔夜方差加进 HAR」的建议，实际上已经实现，本轮文献只是确认了这一做法。
- **HAR 腿的现状**：特征为 `[own_har_1d, own_har_1w, own_har_1m, vix_log]`，用 Ridge 在对数尺度上回归（`configs/model.yaml`）。`multi_asset.enabled: true`，所以训练行包含 12 个 ETF（`pipeline._rows`），也就是说已经是共用系数的合并估计，但**没有按资产中心化**。

## 十七条建议按「证据 × 匹配度 ÷ 代价」排序

| # | 建议 | 改方案哪一处 | 证据强度 | 代价 | 依据 |
|---|---|---|---|---|---|
| 1 | 触及概率和扇面隐含的周最高/最低价，都加上「K 线内极值」修正：用布朗桥抽样，或用 BGK 平移 exp(0.5826·σ_bar)。实际值统一用 5 分钟高/低价定义，开盘跳空越过价位也算触及 | 方案 0.4 路径护栏、B3、D3 | **强（机制）·弱（实证）**：离散监测会漏掉越界，这一点有定理和数值证据；但没有找到股指触及概率校准的实证研究 | 代码几行，无新数据；**不占名额** | [S56]；推断 |
| 2 | 漂移报警从「8 周滚动 < 0」改为 CUSUM 式 e-detector：对象是逐周「M 减 B」的 CRPS 差（截断到有界区间），δ 和阈值预先登记。另对 PIT 单独跑校准 e-value。8 周曲线只用于展示 | 方案 D2、`review.py` | **中**：理论经同行评审，误报间隔（ARL）有非渐近保证；但没有金融周度数据上的实证；PITMonitor 是预印本，对局部漂移反应慢 | 约百行 numpy，无依赖；**不占名额** | [S77][S78][S79][S80]；反证 [S76] |
| 3 | 日内模板：首尾两根 K 线不参与 3 根滑动平均；按波动状态分高/低两档估计形状；平滑窗口、截尾分位数移入 configs | `fan/intraday.py: slot_shares`；方案 0.2 的共用零件；须在 B6 之前完成 | **中**：日内形状随时间、随波动水平变化，有 JASA、QE 的证据（S&P 期货，样本止于 2020）；首尾被平滑抹掉属于推断 | 极低；**不占名额**，但计入已用试验次数 N | [S19][S20][S21][S18] |
| 4 | 事件日历：NFP 等 8:30 ET 数据并入开盘跳空倍数；FOMC 窗口从 14:00–15:00 扩到 14:00–16:00 并拆成两段，同时检验当天上午是否偏低；隔夜占比拆成普通隔夜、周一（周末）、节后、事件早晨四类 | `gap_multiplier`、`fomc_multiplier`、`overnight_share`；`configs/events/nfp.csv` | **中偏弱**：双重差分的做法有 RES 2018 支撑；公告前方差不异常有 JFE 2022 支撑；8:30 尖峰来自读图（推断）；2022–2026 年没有 CPI/NFP 分钟级的同行评审研究 | 低：新增一个事件文件；**不占名额** | [S26][S28][S20][S30][S27] |
| 5 | HAR 腿加入 VXN（FRED VXNCLS）和 VIX9D，保持对数尺度回归，由斜率吸收方差溢价；任何地方都不直接拿 VIX² 当物理方差 | 新 K5（见「候选名额」）；方案 C0 加一行；`configs/base.yaml` 的 fred 段 | **中**：纳指 HAR-IV 的日度 QLIKE 比为 0.865；周度有 J. Empirical Finance 2024 的摘要级支持；但现行 HAR 已含 log VIX，边际收益未知 | 低：FRED 免费；VXN 只对 QQQ 有意义，按 `MAIN` 类特征处理；**占名额** | [S2][S1][S49][S7][S5] |
| 6 | HAR 腿改为：每个 ETF 先减去自身扩张窗口均值，再共用一组系数（中心化面板）；登记时在 HAR 三分量与 HExp（质心 1/5/25/125 天）之间二选一 | 与 #5 合为同一个候选 | **中**：RFS 2018 的样本外 R² 从 41.2% 升到 47.0%（HExp 为 51.0%），DM 显著；但只报告了 20 天预测期 | 低：无新数据；**与 #5 共用一个名额** | [S44][S42] |
| 7 | FHS 改为「整日标准化 15 分钟向量 + 隔夜跳空」的平稳块自助抽样，事件日只从历史事件日里分层抽样 | 方案 K1③ 的定义（登记前改写） | **中**：在小样本里，深度生成器没有胜过历史模拟或块自助；「分位尺度 + 重抽样」有 2025–2026 年的支持；但没有日内指数路径上的正面对比 | 中：要重写 `fan/simulate.py` 的噪声源；**不新增名额** | [S65][S64][S71][S61]；前表 [52] |
| 8 | 左尾一致性：每周报告 \|P_head − P_fan(−3%)\|；加左尾加权 CRPS 和 10% VaR/ES 的 FZ 分数；可靠性图把 12 个 ETF 合并来画 | 方案 0.4 辅助数字、B3、B7 | **强（评分理论）**：Annals of Statistics 2016、前表 [8]；一致性诊断本身是推断 | 低；**不占名额** | [S68][S69][S72]；前表 [8] |
| 9 | 换冠军和 P5 影子期都用 e-process / 置信序列做硬门槛：只用周五锚点的周度 CRPS 差，并先截断成有界值 | 方案 C2「之后」、P5 | **中**：Biometrika 2022、Operations Research 2024；但已发表的实证样本是几千到几万次，每年 50 个点时功效很低（推断） | 低；**不占名额** | [S73][S74][S75] |
| 10 | 路径联合 80% 包络：用「标准化上确界得分」的共形带，前端画成虚线；把「整周路径都在带内」的比例作为护栏 | 方案 0.4、D3、D5 | **中偏弱**：JTSA 2015 加一篇函数型预印本；CopulaCPTS 需要大量校准数据，是反证 | 低；**不占名额** | [S57][S60][S58]；反证 [S59] |
| 11 | 波动不确定性 s_res 随状态变化：用 OOF 对数波动残差对 log VIX、近期 RV 回归；同时检查对数→水平还原时是否用了常数方差 | 方案 B4；并入 K1 作为第④项 | **中偏弱**：奠基文献是 Econometric Reviews 2008，2022–2026 年只有间接证据 | 低；要防止与 ACI 重复加宽；**不新增名额** | [S50][S42][S43] |
| 12 | B7 加三项诊断：日内份额 2016–2019 对 2022–2026、隔夜占比的滚动值、扇面隐含周最高/最低价的 PIT | 方案 B7、D1 | **中**：0DTE 的证据互相矛盾，只能用自己的数据判断 | 低；**不占名额** | [S16][S17][S22] |
| 13 | 超大市值成分股财报次日开盘的跳空倍数 | 下一轮；先调研数据源 | **机制中、量级弱**：机制有 JFE 2025 支持；没有 NDX 的量级研究 | **高**：需要时点正确的财报日历和权重 | [S29] |
| 14 | rough HAR（对数 RV 加 MA(1)） | 下一轮候选 | **弱偏中**：只有一篇 2026 预印本，10 个 ETF 一致降低 QLIKE 约 3.6%；roughness 的解释有争议 | 中：Kalman MLE，可能需要新依赖 | [S42][S46]；争议 [S47] |
| 15 | 精简 SHAR（日度 RS⁻ 替换日度 RV） | 下一轮，或不做 | **弱**：新旧证据冲突 | 低，但 5 分钟数据从 2016 年才有 | [S39][S40]；反证 [S42][S43][S44] |
| 16 | 在线 CRPS learning 组合，作为 P5 的影子挑战者 | P5，不进 C1 | **弱（对本项目）**：理论强，但每年只有约 50 次更新 | 中；与路径一致性冲突 | [S84][S85][S82] |
| 17 | 每个 h 跑若干分位水平（10/25/75/90%）的 ACI，近似整个分布的在线再校准 | 方案 A3 的细化 | **中偏弱**：ACI 系列有理论保证；没有周度金融数据上的实证 | 低 | 前表 [27][31]；[S87][S86] |

**不建议做**（理由见各节）：加 SKEW 或 Bollerslev–Todorov 尾部指标；把风险中性密度直接当预测分布；把 VRP 当作周度方向输入；加 0DTE 虚拟变量；HARQ、HAR-J；调 MLP 与 HAR 的混合权重；日内动量均值项；深度生成器；Bonferroni 或 CopulaCPTS 的联合区间；把衰减步长 ACI 当主方案。

## 主题 A 期权隐含信息：VIX 家族之外只剩 VXN 值得一试

### A.1 VXN 与短期限隐含波动（HAR-IV）

**结论。** 在各指数上，把隐含波动加进 HAR 都是**单项收益最大**的扩展，纳斯达克 100 也一样。但几乎所有数值证据都是 1 日预测。本项目的 HAR 已经含 log VIX，加入 VXN 和 VIX9D 的边际收益只能靠回测确定。

**证据。** 奠基研究把已实现波动拆成连续和跳跃两部分。结果是：隐含波动的信息超出过去的连续与跳跃成分，对跳跃也有一定预测力 [S1]（仅核实摘要）。10 个指数的样本外研究给出了纳斯达克 100 的直接数字 [S2]：滚动窗口，样本外 2006-01-01 至 2019-06-27，1 步预测，相对 HAR 的 QLIKE 比如下。

| 扩展 | 纳斯达克 100（IV 用 VXN） |
|---|---|
| HAR-IV | **0.865** |
| HAR-O（加隔夜收益） | 0.910 |
| HAR-L（加杠杆项） | 0.931 |
| HAR-G（加「波动的波动」） | 1.007 |
| HAR-IVLO（IV + 杠杆 + 隔夜） | 0.7825 |

同一研究中 S&P 500 的 HAR-IV 为 0.809。「波动的波动」在纳指上不起作用 [S2]。推断：对项目而言，这说明 VVIX 进入 HAR 腿未必有用。

在周度预测期上，J. Empirical Finance 2024 对 10 个全球股指的研究发现：滞后收益、隐含波动、宏观、情绪等额外变量能改进日度和**周度**的样本外预测；但非线性 ML 没有普遍胜过线性模型 [S49]（仅核实摘要）。本轮期权笔记曾把这篇列为「未能核实」（ScienceDirect 返回 403），波动模型笔记随后打开了 IDEAS 摘要页，以后者为准。

短期限期权的信息不会被月度 IV 吸收：日、周、月三个期限的隐含方差组成的 HARIV，把月度 RV 回归的调整 R² 从 0.635 提高到 0.859 [S3]。这是 2017 年的会议草稿，作者未能核实，目标也是月度 RV。2026 年的预印本用从期权面反推的 rough Heston 即期波动，把 1 日 QLIKE 从 0.0428（HAR-RV）降到 0.0409（加 VIX）、再降到 0.0403 [S4]。但它需要付费的完整期权面，全文的样本期写法也前后不一致。

**适用性与局限。** 没有找到用 VIX9D 或 VXN 做 5 日 RV 预测、并经同行评审的 2022–2026 年论文。推断：1 日预测里约 13.5% 的改进，到周度会缩小；而且现行 HAR 已用 VIX，新增 VXN 的部分主要是「纳指相对大盘的风险溢价」log(VXN/VIX)。12 个 ETF 联合训练时，大部分 ETF 没有免费的隐含波动指数，所以 VXN 只能作为 `MAIN` 类特征（推断）。

**对方案的影响。** 方案 C0 加一行「VXN：进候选（只进 HAR 腿 / 波动头）」。`configs/base.yaml` 的 fred 段加 `VXNCLS`，`lag_days` 按 FRED 的公布时间设。数据页注明是 CBOE 版权数据，需要注明出处 [S5]。HAR 腿的特征扩为 log VIX、log VIX9D²，再加 QQQ 专属的 log(VXN/VIX)。这一项进入新 K5（见「候选名额」）。

### A.2 方差风险溢价：换算方式已经隐含在回归里

**结论。** VIX² 等于条件方差加方差溢价，直接拿来当物理方差会系统性偏高 [S7]。项目的 HAR 是在对数尺度上对 log VIX 做回归，斜率和截距已经吸收了溢价，不需要再另做换算。VRP 的收益预测力集中在**季度**期限 [S6]，对周度 p_up 预期接近零。

**证据。** VRP 定义为隐含方差减已实现方差。它对收益的预测力在「中等的季度期限」最强 [S6]。另一项研究把 VIX² 拆成条件方差与溢价两部分：溢价预测股票收益，条件方差预测经济活动 [S7]。VRP 的预测力有很大一部分来自其中对跳跃尾部风险的补偿 [S9]。2024 年用日内数据构造的尾部风险溢价，在控制已有指标后仍能预测股权溢价 [S8]。不过该文的预测期限未在出版社页面上核实。

**适用性与局限。** 没有找到 2022–2026 年研究「周度期限 VRP」的同行评审论文。

**对方案的影响。** 不把 VRP 作为方向输入，即不进 K1 的 p_up。如果要构造周度 VRP 特征，只能用训练集拟合的 HAR 预测或滞后 RV 去减，否则会泄漏（推断）。方案 O 扇面的「真实波动」继续用已实现量（方案 B2），**不要**用隐含波动替代。

### A.3 偏度与尾部指标：周度失效，SKEW 历史还在变

**结论。** 不建议把 CBOE SKEW 或 Bollerslev–Todorov 类尾部指标加进大跌头。最多作为一次预先登记的对照实验，而且要先对数据做快照。

**证据。** 一项 J. Econometrics 2024 研究比较了 15 个尾部指标（1996–2017）。总体最好的是期权隐含左尾指标 BT11Q，它能预测一周以内尾部事件的发生和规模。但**到周度和月度，各指标的表现都明显变弱**：日度最好的三个指标在周度都没有显著为正的系数，没有任何指标在一个以上的期限都能预测尾部事件。BT11Q 与 VIX 的相关系数为 0.89 [S10]。

1DTE 深度虚值看跌期权构造的左尾指标，只对**次日**极端下跌有超出 VIX 的预测力 [S11]（工作论文）。一篇 2026 年的个股层面预印本发现，5 日大跌分类的 AUC 在平静期为 0.706，在 2020–2022 年只有 0.561；波动率微笑斜率在 2023–2026 年变得不显著 [S12]。

数据层面，CBOE 在 2026-10-05 发布第二轮征求意见，拟修改 SKEW 的方法论。新方法需要的输入从 2013-01-22 才有，所以拟把重算后的历史起点设为 2013-01-22，**不保留 1990 年以来的旧历史** [S13]。

**适用性与局限。** BT 类指标需要深度虚值看跌期权报价，不是免费数据。征求意见的最终结果本轮没有查到。

**对方案的影响。** 方案 C0 加一行「SKEW / 尾部指标：不进候选」。理由有三：周度增量小 [S10]；与 VIX 高度共线 [S10]；历史可能被整体改写，与可复现性和铁律 4（预测存档不可修改）相冲突 [S13]。推断：VIX9D/VIX 倒挂和 VVIX 项目已经有，如果要影响左尾，可以让它们进入 K4 分布头的尺度，而不是新增数据源。

### A.4 风险中性密度当预测分布：免费数据下不可行，只借用「定标」思路

**结论。** 奠基研究的结果是：1 日期限历史密度更好，2 周和 4 周期限风险变换后的风险中性密度更好，**短期限下两者的混合优于任何单独一方** [S14]。1 周正好处在中间。但两种做法都需要历史期权链，本项目做不到。

**证据。** 除 [S14] 外，2025 年的一篇工作论文提出「以时间序列密度为先验，在期权矩约束下做信息投影」，样本外改进了**月度** S&P 500 收益的密度预测 [S15]。

**适用性与局限。** 没有找到在 1 周期限、用 CRPS 比较风险中性密度与 GARCH/FHS 密度的研究。

**对方案的影响。** 推断：项目里的「波动水平 × FHS 形状」本身就是「只用期权二阶矩定标、形状取自历史」的简化版。A.1 把 VXN/VIX9D 放进 HAR 腿之后，期权信息就通过宽度进入了扇面，不需要另做指数倾斜。**不建议**把风险中性分布当作主扇面：它的左尾因溢价而偏厚，在平静周会被 CRPS 罚分（推断）。

### A.5 0DTE：证据指向「略降波动」，且互相矛盾

**结论。** 不为 0DTE 时代单设模板或虚拟变量，只在 B7 里比较 2016–2019 与 2022–2026 两段的日内份额（建议 #12）。

**证据。** 一份 2026 年的合并稿利用 2022 年以前周二、周四是否有 0DTE 到期的外生变化做识别。结果是：有 0DTE 到期的日子，S&P 500 的 10 分钟 RV 平均低 61 个年化基点，约为样本均值 9.10% 的 7% [S16]。该文给出的时间点：SPXW 周二合约 2022-04-18 推出，周四合约 2022-05-11 推出；做市商对冲需求从 0.88% 升到 1.42% [S16]（工作论文）。早先的研讨会摘要也说，0DTE 的高 gamma 不会传导到之后的波动 [S17]。

**反证**：媒体转述的一项犹他大学研究称，0DTE 成交量每增加一个标准差，日波动约高 14%。原文未能打开，见「未能核实」。

**适用性与局限。** 文献研究的是 SPX，不是 NDX/QQQ。QQQ 每日到期期权何时推出，本轮没有核实。

**对方案的影响。** 推断：`slot_shares` 用 3 年滚动窗口，2026 年 12 月实盘时窗口已经完全落在 SPX 0DTE 时代之后，平均效应会被自然吸收。回测里 2022–2023 年的窗口跨越断点，量级约 7%，影响小于事件和波动状态的分档。

## 主题 B 日内形态与事件：模板有四处低成本漏洞

### B.1 U 型会变，而且随波动水平变

**结论。** U 型很稳健，但**不是常数**。高波动期收盘前的占比更大 [S19]；S&P 期货的日内曲线在 2010 年后发生了统计显著的移动 [S20]；2025 年的检验给出「均值非平稳」的强证据 [S21]。对模板最有用的三处改动是：只用近期窗口（现状已经如此）、按波动状态分档、首尾两根不做平滑。

**证据。**
- **奠基**：日内周期必须先显式建模，才能看清波动的聚集与持续 [S18]。
- **形状依赖波动水平**：非参数检验拒绝「形状恒定」，高波动期收盘前占比更大 [S19]。
- **形状随时间移动**：E-mini 30 秒数据，2005-11-30 至 2020-11-30，共 3,379 个交易日。检验在 1% 水平拒绝「2005–2010 与之后两段形状相同」，而 2010–2015 对 2015–2020 只在 10% 水平显著；样本后期，美股交易时段以外的波动作用更突出 [S20]。
- **在线检测**：已有方法可以在线检测日内平均曲线形状的变化 [S22]。
- **结构参照**：乘法分量模型把条件方差拆成「日度 × 日内周期 × 日内随机」三项；跨公司合并估计通常优于逐只估计 [S23]。
- **收盘竞价**：收盘集合竞价成交占比从 2010 年的 3.1% 升到 2018 年约 7.5% [S24]。

**适用性与局限。** 所有形状变化的证据都来自 S&P，且止于 2020 年；没有 QQQ 的研究。

**对方案的影响。** 以下均为推断，需要回测检验。
- **首尾不平滑**：现行 `slot_shares` 的 3 根居中滑动平均（`min_periods=1`）会把开盘第 1 根和第 2 根平均，**低估开盘 K 线的方差、高估第 2 根**，收盘端同理。改为首尾各一根不参与平滑。
- **两档形状**：以截至 cutoff 已知的波动状态分出高/低两档，按预测的周波动选档。
- **按 CLAUDE.md 去掉写死的常量**：0.995 截尾分位数和平滑窗口移入 `configs/`。
- **怎么评价模板**：模板是 M 与 O 共用的零件（方案 0.2），所以模板改进会同时改变 M 和 O，偏差分几乎不动，要看的是**原始 CRPS**。评价时最好在 O 扇面上做：O 用的是事后的真实波动，比较结果与波动预测的误差无关。
- **计入 N**：这类比较也是在 2016–2023 上做的试验，要计入方案 C2 的已用试验次数 N（前表 [101]）。

### B.2 宏观公告：NFP 与 CPI 同类，FOMC 窗口要拉长，公告前漂移已消失

**结论。** 8:30 ET 发布的数据（CPI、NFP 等）对 QQQ 常规时段而言体现在**开盘跳空**；FOMC（14:00 ET）的影响落在最后两小时。公告前方差并不异常偏高 [S28]。FOMC 前漂移在 2015 年后基本消失 [S27]。这正适合「只调宽度、不调中线」的扇面。

**证据。** 奠基研究发现美股在 FOMC 前有大幅平均超额收益，而其他宏观公告前没有 [S25]（工作论文，样本到 2011）。把样本延长到 2019-12 后，这个漂移在 2015 年后基本消失 [S27]。非农、ISM、GDP 公告前也有大的隔夜收益，但**没有异常方差** [S28]。方法上，「事件日与非公告日同一时刻的方差做双重差分」可以剔除日内周期 [S26]，这正是项目现行「同一时段方差中位数比」的做法。

**适用性与局限。** 没有找到 2022–2026 年量化 CPI 日美股分钟级方差足迹的同行评审论文。国债拍卖的影响没有找到可核实的研究。

**对方案的影响。** 以下均为推断。
- **NFP**：`gap_multiplier` 从只管 CPI 扩到 NFP，新增 `configs/events/nfp.csv`，与 CPI 一样从官方日历取。周五收盘预测下一周时，若下一周含 NFP（通常在月初的周五），它恰好落在**目标周最后一天的开盘**，直接影响周最高/最低价的 CRPS。
- **FOMC**：`fomc_multiplier` 的窗口从 14:00–15:00 扩到 14:00–16:00，拆成「14:00–14:30 声明」与「14:30–16:00 发布会」两个倍数。同时检验 FOMC 当天上午的倍数是否小于 1，以及 FOMC 次日开盘跳空是否偏大。
- **均值项**：`drift_profile` 里的 `fomc_pre` 收缩后应为零，保持现有收缩规则。这支持方案 K1 的「漂移锚定历史均值」（前表 [45][46]）。

### B.3 超大市值成分股财报：机制可信，但需要新数据源

**结论。** 对成分极集中的 Nasdaq-100，财报可能是现行模板里最大的、未建模的定期方差来源，但本轮没有找到量级证据。放到下一轮，先做数据源调研。

**证据。** JFE 2025 用 50 只 S&P 500 股票（2008-06-02 至 2020-12-31）研究了财报后的价格跳跃 [S29]：
- 财报几乎总会引发公告公司的价格跳跃，跳跃概率 90% 以上；无公告时，常规时段约 2.95%，盘后约 3.67%。
- 财报显著提高非公告公司和整个市场的共同跳跃概率。
- 控制「公告公司本身就是指数成分」之后，许多公司同时公布时，市场指数的跳跃概率仍然上升。

**适用性与局限。** 研究对象是 S&P 500，没有 NDX 的周方差研究。笔记里的示意算术是：权重 10%、财报次日跳空标准差 8% 的成分股，单凭其特质部分就给指数开盘跳空增加约 0.8% 的标准差。这只是推断，权重是假设值，未核实。

**对方案的影响。** 不进本轮。如果将来要做，必须按 CLAUDE.md「加一个数据源」的流程登记，而且只能用**公布前已知**的财报日期，否则违反铁律 1。

### B.4 隔夜与周末：方差要分开估计，均值保持为零

**结论。** 非交易时段每小时的方差远低于交易时段 [S30]，所以周末跳空不应按日历时间放大三倍，但也不应等同于普通隔夜，要单独估计。隔夜漂移在 2021–2025 年已基本消失 [S32]。

**证据。**
- 交易时段的波动远大于非交易时段，私有信息是主因 [S30]。
- 个股的隔夜与日内收益是两个持续、方向相反的过程 [S31]；这只说明二者应分开建模，对指数方差没有直接帮助。
- 欧洲开盘窗口（凌晨 2:00–3:00 ET）的收益，在 1998–2020 年约占 E-mini 5.9% 年化收益中的 3.7%；2021-01 至 2025-12 平均接近零，NQ 的模式相同 [S32]。这一来源是 NY Fed 博客，非同行评审。
- 另一篇预印本称，2000–2022 年隔夜收益平均每天比日内高约 2.75 个基点 [S33]。它与 [S32] 的口径不同、时间也有重叠，二者并不完全一致。

**对方案的影响。** 推断：`overnight_share` 现在是一个平均数，把周一（含周末）、节后、事件早晨和普通隔夜混在一起。建议拆成四类，每类用中位数比再做收缩。方案 B2 理想扇面的「真实波动」已经包含周末跳空，与前表 [21] 一致，不用改。隔夜均值保持收缩到零。

### B.5 日内动量：对周度边际分布无用

**结论。** 不加入中线。它只影响路径的联合结构，而按整日抽样的 FHS（建议 #7）会自动保留这部分结构。

**证据。** SPY 1993–2013 年，开盘半小时的收益能预测最后半小时 [S34]。60 多种期货（1974-12 至 2020-05）中，「当日其余时间」的收益能预测最后 30 分钟，期权做市商的负 gamma 是驱动之一 [S35]。16 个发达市场的多数也有这一现象 [S36]。**反证**：用隔夜收益做信号的日内动量策略**样本外失效** [S37]。0DTE 带来的正 gamma 反而预示高频反转 [S16]。

**对方案的影响。** 不改中线。推断：可以在自己的数据上算两段（2016–2019、2022–2026）「当日其余时间与最后 30 分钟」的相关系数；如果接近零，就不再研究这个问题。

### B.6 周内波动聚集：只关系到每日重估

**结论。** 周一的高波动能预测本周其余几天的波动**水平**；形状只在较弱程度上可预测 [S38][S19]。

**证据。** 日内波动冲击的短期部分在几小时内衰减，长期部分高度持续 [S38]（核实的是 NBER 工作论文版）。

**对方案的影响。** 不影响主评分，因为主评分只看周五锚点（方案 0.1）。对周一至周四的辅助预测，推断的做法是：剩余方差 = 周五预测的剩余方差 × 「已实现 / 预测」比值的部分传导，传导权重在每周重训时用 OOF 固定，这符合铁律 6、7。这超出本方案范围，记入下一轮。

## 主题 C 波动模型升级：面板化最稳，测量误差类扩展在新样本里失灵

### C.1 半方差与带符号跳跃：证据分化

**结论。** 奠基文献在 S&P 500 上的周度结果明确为正，但两篇 2026 年的新样本研究都发现增益消失。不占本轮名额。

**证据。**
- **正方**：只保留 RS⁻ 的精简 SHAR 相对 HAR，SPDR 周度的 DM 统计量为 4.29（1997–2008）；个股中显著偏向半方差模型的占 33.7%，偏向 RV 模型的只有 5.3% [S39]。数值取自 2011 年工作论文版。SPY（2002–2020，日度，样本内）的 RS⁻ 系数为 1.127，RS⁺ 为 −0.320，R² 从 0.594 升到 0.624 [S40]。S&P 500 周度的 SHAR 相对 HAR，QLIKE 比为 0.935（滚动）和 0.874（扩展）[S41]。
- **反证**：
  - 2010–2024 年 10 个 ETF（含 SPY、XLK），周度 HARS 平均 1.011（SPY 0.994，XLK 0.948）[S42]。
  - 50 个资产、h = 5 时，HAR-RS 比 HAR 差 12.7% [S43]。但这一劣势主要来自 2020 年 3 月以后；在那之前，增强版 HAR 反而最好 [S43]。
  - 月度预测期上，半方差没有样本外增益 [S44]。

**适用性与局限。** XLK 是与 QQQ 最接近的代理。5 分钟数据只从 2016 年开始。

**对方案的影响。** 不进 C1。推断：如果下一轮要试，先验应设在 0–3% 的 QLIKE 改进；而且由于主模型的大跌概率来自神经网络（见阅读说明），RS⁻ 不会直接改善 p_crash。

### C.2 HARQ：新样本里不优于 HAR

**结论。** 不占名额。

**证据。** 原文 S&P 500 周度 HARQ 的 QLIKE 比为 0.916（滚动）和 0.854（扩展）；HARQ-F 在滚动窗口下不稳定（1.253）[S41]。新样本的结果是：10 个 ETF 周度平均 1.022（SPY 0.990，XLK 0.946，XLE 1.181）[S42]；50 个资产 h = 5 时差 17.5% [S43]。作者把原因归于 RQ 本身由 5 分钟收益估计，在高波动期噪声放大 [S43]。HAR-J 同样不行：原文为 1.305 / 1.090 [S41]，新样本为 0.996 [S42] 和 +11.0% [S43]。

**对方案的影响。** 推断：HARQ 修正的是水平 RV 回归中的衰减偏误，项目在对数尺度上回归，可借用的空间更小。

### C.3 中心化面板 HAR 与 HExp：最便宜、证据最直接

**结论。** 先把每个资产的 RV 减去自身的长期均值，再让所有资产共用一组系数。这种做法在样本外稳定优于逐资产估计，而且样本内与样本外的排序完全相反 [S44]。

**证据。** 股指类、预测未来 20 天 RV 的样本外 R²（逐资产 / 同类共用 / 全部共用）[S44]：

| 模型 | 逐资产 | 同类共用 | 全部共用 |
|---|---|---|---|
| HAR | 41.2% | 45.8% | 47.0% |
| HExp | 48.3% | 50.7% | 51.0% |
| HExpGl | 51.6% | 53.8% | 53.3% |

DM 检验显示，共用系数的 HExp 显著优于逐资产版本。HAR 的阶梯形滞后权重会让预测突然跳变：预测日变化的方差，HAR 为 2.11e-4，HExp 为 1.37e-4；一阶自相关分别为 −0.21 和 −0.01 [S44]。10 个 ETF 的 rough HAR 系数在资产间很接近，也支持共用系数 [S42]。

**适用性与局限。** 只报告了 20 天预测期，周度未知。

**对方案的影响。** 项目已经用 12 个 ETF 共用系数训练 HAR，缺的是**按资产中心化**。推断的做法：每个 ETF 的对数 RV 减去其**扩张窗口**均值（不能用全样本统计量，铁律 1、2），共用 Ridge 系数，预测 QQQ 时加回 QQQ 自己的均值。HExp 预测更平滑，扇面逐日的变化也会更稳。这与前表 [86][87]「全局模型」的结论一致，把它们的证据从神经网络推广到了线性波动模型。这一项与 A.1 合为新 K5。

### C.4 直接与迭代；rough HAR

**结论。** 对 RV 模型，直接法略优于迭代法 [S45]，但迭代的对数模型也很强 [S43]，差别不大。rough HAR 是本轮找到的对「对数 HAR」最干净的增量证据，但只有一篇预印本，留到下一轮。

**证据。** 30 种资产、5–66 天预测期上，RV 模型用直接法更好 [S45]（仅核实摘要）。h = 5 时，迭代的 Log-HAR 是最强的计量基准，QLIKE 为 0.289，HAR 为 0.292 [S43]。

rough HAR（HAR 加 MA(1)，在对数 RV 上估计）用 SPY 和 9 个行业 ETF，2010–2024 年，500 天滚动窗口 [S42]。周度 QLIKE 相对 HAR：

| 模型 | 10 个 ETF 平均 | SPY | XLK |
|---|---|---|---|
| log-HAR | 0.838 | 0.881 | 0.834 |
| log-RHAR | **0.807** | 0.850 | 0.807 |

log-RHAR 在**每个 ETF、每个预测期**的 QLIKE 都低于 log-HAR；所有 ETF 的 MA 系数都为负（SPY 的 θ = −0.18）[S42]。fOU 模型已在同行评审期刊发表 [S46]。

**反证 / 解释争议**：即使真实波动是布朗型（H = 1/2），由高频数据算出的已实现波动也会表现得「粗糙」[S47]。推断：这不否定它的预测价值。负的 MA(1) 等于「给最新一天的 RV 打折」，与 HARQ 的直觉相同，但只多一个参数。

**对方案的影响。** 不进本轮。它需要 Kalman MLE，可能要新增依赖（需在 DECISIONS.md 论证），而且只有一篇未经同行评审的研究。

### C.5 HAR 与神经网络的组合权重：维持 50/50

**结论。** 新证据支持方案 K2③「HAR 保留，混合权重不上调」，也与前表 [55][58] 一致。

**证据。** h = 5 时，等权组合的损失比为 0.986，Bates–Granger 递推权重为 0.985；两个模型的误差相关系数 0.984，组合增益中 88% 来自「多样性项」 [S43]。权重需要估计时，组合预测的方差会增大 [S48]。

**对方案的影响。** 不调权重，不占名额。推断：如果将来要做组合，更值得在 HAR 腿内部做（例如 log-HAR 与 log-RHAR 等权）。

### C.6 波动的波动：s_res 不该是常数

**结论。** 对数 RV 模型的残差有波动聚集且非正态。让残差方差随时间变化，能同时改进拟合与预测 [S50]。所以扇面里「波动本身的不确定性」宽度应该随状态变化。

**证据。** 奠基研究见 [S50]。把对数预测还原为水平时，要用模型隐含的误差方差 exp(ŷ + ŝ²/2) [S42]：误差方差被低估，水平波动就被低估。2020 年 3 月以后各模型损失的离散度明显变大 [S43]。

**适用性与局限。** 没有找到 2022–2026 年评估「对数 RV 预测误差方差时变」对区间覆盖率影响的研究。

**对方案的影响。** 推断：方案 B4 的 s_res 现在是「之前整周残差的扩张窗口」，相当于常数。改为用 OOF 对数波动残差 e_t，拟合 log(e_t²) 对 log VIX、近期 log RV 的小回归。这只用样本外偏差，符合铁律 7。它只改宽度、不改点预测，并入 K1 作为第④项。另外要在方案 A 阶段检查：凡是把对数预测还原为水平的地方，是否用了常数 ŝ²。注意它与按 h 的 ACI（方案 A3）、FHS 都会在冲击后加宽扇面，存在重复加宽的风险，这与前表 [51] 的提醒一致。

## 主题 D 路径、高低点与左尾：先修「离散监测」偏差

### D.1 周高低点：分开校准站得住，但先修模拟器

**结论。** 在周到月的期限上，开高低收估计量与高频估计量的精度在统计上几乎没有差别 [S53]，「隔夜波动」是最一致的改进项 [S54]。这确认了项目 `own_har_1d`（Garman–Klass 型 + 隔夜跳空）的设计。没有找到 2022–2026 年直接预测周度指数高/低点**分布**并检验校准的同行评审论文。

**证据。**
- **奠基**：Parkinson 极差估计量 [S51]（只核实了书目）；CARR 极差模型 [S52]。
- **与高频估计量的比较**：18 个股指上，随着预测期延长到一个月，开高低收估计量与高频估计量的差别在统计上难以区分 [S53]。
- **哪些估计量有用**：G7 股市的 HAR 扩展中，没有单一估计量占优；隔夜波动最稳定，较简单的极差估计量好于复杂的 [S54]。
- **一致性处理**：2026 年的预印本提出一种无需训练的投影（KQSP），用于修正开高低收分位数预测的两类不一致：分位数交叉，以及「低点高于开收盘价」 [S55]（仅核实摘要）。

**对方案的影响。** 推断：扇面隐含的周最高/最低价，与模拟器里 K 线内部的极值是同一个对象，所以**先修 D.2 的离散监测偏差**，再看最高价和最低价各自的 PIT（建议 #12）。如果修完仍然系统性偏窄，再考虑单独的最高/最低价分位数头加共形校准，并用 KQSP 式投影保证 L ≤ C ≤ H。现阶段不加新的模型头。

### D.2 触及概率：用 K 线收盘价算会系统性偏低

**结论。** 这是本轮发现的、最直接影响方案正确性的一处。方案 0.4 的「触及概率 Brier」和「最高价/最低价/振幅的 CRPS」，以及 D3 的触及概率表，如果从 15 分钟收盘价路径计算，都会**低估越界**。

**证据。** 离散监测的障碍期权，可以用连续监测公式加一个障碍平移 exp(βσ√Δt)、β ≈ 0.5826 来精确定价，这有理论和数值证据支持（对数正态设定）[S56]。本轮**没有找到**任何在股指数据上检验触及概率校准的同行评审研究。

**适用性与局限。** [S56] 解决的是定价问题。用到模拟器上是反方向的应用，属于推断。跳空（CPI、FOMC、财报、周末）会破坏布朗运动下「触及概率 = 2 × 终点越界概率」的关系。

**对方案的影响。** 以下均为推断。
- **两种修法，任选其一**：（a）对每根模拟 K 线，按起点、终点和该 K 线的方差，用布朗桥抽取 K 线内的最高/最低价；布朗运动下，价位 K 高于两个端点时，P(K 线内最高价 > K) = exp(−2(K−x₀)(K−x₁)/(σ²Δt))。（b）判断触及时，把价位向现价方向平移 exp(−0.5826·σ_bar)。
- **一处改动修两个问题**：同一处改动也修正了扇面隐含周最高/最低价偏窄的问题。
- **实际值的定义**：评分端的实际值也要统一：「触及」= 常规时段 5 分钟最高价 ≥ K（或最低价 ≤ K），开盘跳空越过 K 也算；「周最高价」同样用 5 分钟最高价，不用 15 分钟收盘价。两端口径一致，评分才正当。
- **零成本自检**：同一波动下，比较蒙特卡洛的触及概率与反射公式 2·P(终点越界)。
- **归属**：属于修错，放在方案 A 阶段或 B3，不占名额。

### D.3 路径联合区间：用一个上确界得分的共形带

**结论。** 逐点 80% 区间只保证边际覆盖；要让「整周路径都在带内」的概率达到 80%，带子必须更宽。约 410 个可评分周、130 根 K 线的条件下，现实可行的是**标准化上确界得分的共形带**。

**证据。**
- **bootstrap 联合预测区域**：可以构造包含整条未来路径的区域，并有一致性保证；k-FWE 版本允许少数点落在外面 [S57]。一篇硕士论文的复现显示，区域宽度随预测期增长、随预测器变强而收窄 [S58]（预印本）。
- **Bonferroni 式修正**：CF-RNN（前表 [32]）把各步当作独立，长预测期下区域过宽 [S59]。
- **CopulaCPTS**：比 Bonferroni 窄。**反证**：它要把校准集一分为二，假设多条可交换的独立轨迹；在 100 个校准样本下，三次 COVID 试验中有一次覆盖失效 [S59]。
- **函数型共形带**：把每周的路径当作一条曲线，给出闭式的同时预测带 [S60]（预印本，只核实了摘要）。

**适用性与局限。** 没有找到在日内股价路径上评估路径联合区间的研究。周度路径通过波动状态互相依赖，不是可交换的独立轨迹。

**对方案的影响。** 推断：对每个 OOF 周 w，计算 s_w = max_t |log(P_{w,t}/P_{w,0}) − m_{w,t}| / σ̂_{w,t}，其中 m 和 σ̂ 是扇面每根 K 线的中位数和尺度。取第 ⌈(1−α)(n+1)⌉ 小的 s_w 作为 λ，路径带就是 m_t ± λσ̂_t。σ̂_t 已经包含 U 型和 √t 增长，所以路径带保留扇面的形状。上下单侧版本分别对应「整周不越过此线」，与触及概率一致。

前端（方案 D3）把它画成细虚线，标注「80% 的周整条路径都在线内」。方案 0.4 加一个「整周路径在带内」的覆盖率护栏。本项目自算：覆盖率的标准误在 570 周时约 1.7 个百分点，在 410 周时约 2.0 个百分点。Bonferroni 和 CopulaCPTS 不采用。

### D.4 路径生成：块自助抽样站得住，深度生成器不值得

**结论。** 在小样本金融数据上，没有证据表明深度生成器胜过历史模拟或块自助抽样。这支持方案 K1③ 的 FHS（与前表 [50][51][52] 一致），也支持复杂度预算中「暂不引入扩散模型」的规定。

**证据。**
- **比较综述**：比较 CGAN、CWGAN、扩散模型、Signature-WGAN 等，表现最好的是历史模拟、GARCH 和 CWGAN [S64]（预印本；数据是收益率曲线和模拟数据，不是股票）。
- **市场生成器对块自助**：433 只 S&P 500 股票上，复现多空均值回复策略的夏普比率时，市场生成器**不如** 63 日块自助。例如 5 日回看期：样本内 0.75，块自助中位数 0.70，生成器中位数 0.08 [S65]。
- **生成更多数据没有帮助**：生成远多于原样本的合成数据，不会让估计更接近真值，估计仍然偏向原来的小样本 [S65]（预印本）。
- **其他方法**：Quant GANs 能复现常见的统计特征，但评价的不是预测校准 [S62]；小数据下的 VAE 市场模拟器没有给出数值结果 [S63]；整日 5 分钟累计收益曲线可以用函数型筛自助来预测 [S66]。
- **块自助的统计基础**：平稳自助抽样 [S61]（只核实了书目）。

**适用性与局限。** 没有找到「块自助对深度生成器」在日内指数路径上的正面对比。**反证**：一篇 2022 年的 GAN 重抽样论文据称在 AR(1) 模拟中覆盖率优于块自助，但未能核实，见文末。

**对方案的影响。** 推断：把 K1③ 的「历史日残差块自助」细化为「整日 15 分钟标准化向量」的块自助。
1. **标准化**：z = r / (σ_day × u(bar))，隔夜跳空作为第 0 根。
2. **抽样**：平稳块自助，平均块长约一周。
3. **还原**：按下周的预测波动还原；FOMC、CPI 日只从历史同类事件日里抽（分层自助）。
4. **漂移**：最后再加。

这样日内自相关、收盘竞价回归、日内动量（B.5）都能自动保留。按 [S65] 的提醒，几千条蒙特卡洛路径只是为了估计分位数，并不增加信息。这是在登记前改写 K1 的定义，不新增名额。

### D.5 左尾与大跌概率：评分要正当，三处来源要一致

**结论。** 关键在**一致性**：大跌头、扇面最后一根 K 线的下分位数、蒙特卡洛路径，三者必须给出同一个 P(R < −3%)。否则至少有一个没校准好。主模型的大跌概率来自神经网络，扇面的左尾来自「波动 × 噪声」（见阅读说明），所以这种不一致在本项目中是真实存在的风险。

**证据。**
- **评分理论**：VaR 与 ES 可以**联合**正当评分（FZ 分数类），虽然 ES 单独不行 [S68]。ES 应当用 DM 式比较回测来评价，而不只做覆盖检验 [S69]（行业刊物）。阈值加权 CRPS 是一种核分数，有基于样本的简单写法，并能推广到多变量 [S72]（预印本）。这与前表 [8] 一致。
- **建模方法**：CAViaR 直接建模条件分位数 [S67]。「分位尺度 + 重抽样标准化残差」的结构在 2025–2026 年得到支持：[S71] 在主要股指上常常胜过 GARCH，前表 [52] 是多步历史模拟。
- **组合**：一个小而多样的预测池，加上简单的截尾平均或按表现加权，胜过大池子 [S70]（预印本，数据未核实）。

**适用性与局限。** 没有找到用 Brier 和可靠性图评估「周度指数固定阈值大跌概率」的研究。

**对方案的影响。** 推断。
- **一致性诊断**：方案 B7 每周报告 |P_head − P_fan(−3%)|，持续偏离就说明某个部件没校准好。
- **评分**：方案 0.4 的辅助数字加左尾加权 CRPS（权重放在 20% 分位以下，或放在 −2% 以下）。
- **VaR/ES 的分位水平**：用 10% 而不是 5%。本项目自算：570 周里 5% 只有约 28 次越界，不足以比较模型。
- **可靠性图**：12 个 ETF 按各自波动标准化后合并来画。
- **K4 分布头（可选，登记前决定）**：尺度可以拆成上下两个（中位数到 10% 分位、到 90% 分位的距离），对应 [S71] 的思路。尾部观测很少，有过拟合风险，不建议在本轮加。

## 主题 E 实盘监控与在线组合：有原则的门槛，代价是功效

### E.1 随时有效的序贯比较：适合当换冠军的硬门槛

**结论。** e-process 和置信序列允许「每周看一眼、随时停下」，同时控制第一类错误。代价是功效比固定样本检验低，主要定理还要求得分有界。它适合当硬门槛，不适合用来快速决策。

**证据。**
- **Henzi–Ziegel（Biometrika 2022）**：为两个预测的得分差构造 e-value，有限样本下有效，允许可选停止；但**只适用于二元事件**，原假设是「每个时点都占优」这一强假设 [S73]。作者说明代价是功效更低。模拟显示，若在中途多次停下来看，名义 0.05 的 t 检验拒绝率会涨到约 0.12 [S73]。
- **Choe–Ramdas（Operations Research 2024）**：用置信序列估计得分差随时间的变化，检验「平均而言更好」这一弱原假设。主要定理要求得分有界，并在附录处理了 lag-h 的情形 [S74]。
- **序贯模型置信集**：为多个挑战者的情形提供了序贯版本 [S75]（预印本）。

**反证据：样本量。** 已发表实证的规模都远大于本项目：MLB 比较用了 25,165 场比赛，约到 t ≥ 10,000 时置信序列才离开 0 [S74]；降水预测每站 2256–3617 个样本 [S73]。笔记的粗算（推断）是：要达到 e-value = 20，大约需要 6/d² 周，其中 d 是平均得分差除以标准差。d = 0.5 时约 24 周，d = 0.3 时约 67 周，d = 0.2 时约 150 周，d = 0.1 时约 600 周。

**对方案的影响。** 推断。
- **只用锚点周**：只用周五锚点（h = 5）的周度 CRPS 差，各周互不重叠，相当于 lag = 1，避开 lag-h 构造的功效损失。这正是方案 0.1「主评分只看锚点」带来的好处。
- **先截断**：CRPS 差先按历史 OOF 分位数截断到有界区间。也可以改用「本周挑战者是否赢」的 0/1 指标，它天然有界，对厚尾也稳健。
- **门槛与展示**：方案 C2「之后：新的保留集就是登记日之后的实盘记录」，正好用 e-process 累积证据，e ≥ 20 才换冠军；前端同时画出置信序列。
- **意外的好处**：大多数挑战者永远过不了门槛，这本身就防止了「看几周就换模型」。上一轮已经指出，约 150 周的保留集只能确认大的差异（前表 [106]），e-process 并不改变这一点，只是让继续累积证据合法。

### E.2 漂移检测：8 周滚动规则没有误报率保证

**结论。** 有原则的替代是：对逐周「模型相对无脑扇面的得分差」运行 CUSUM 式 e-detector，用平均运行长度（ARL，平均多久误报一次）来设阈值 [S77]；再对 PIT 序列运行随时有效的校准检验 [S78]，把「整体变差」和「校准漂移」分开。

**证据。**
- **e-detector**：把从各个时刻起算的 e-process 加总，对 ARL 给出非渐近的界；它不假设独立同分布，例子是检测有界变量均值的变化 [S77]。
- **校准 e-value**：为 PIT 均匀性构造 e-value，可以连续监控，功效与固定样本方法相当 [S78]。
- **2026 年的两篇预印本**：PITMonitor 在无限长的监控期内控制误报，但**在局部漂移下检测延迟明显更长**，基准只是合成数据 [S79]。通胀概率预测上的序贯校准检验能显示何时出现失准，在结构断点期间最有信息量 [S80]。
- **经典方法**：Giacomini–Rossi 的波动检验 [S76]；据后续文献转述，它在窗口很短时有尺寸扭曲，原文未打开。
- **金融领域的提醒**：检测器应当和与它配合的学习系统一起评估 [S81]（预印本）。

**对方案的影响。** 推断。把方案 D2 改为：令 X_t = 本周 CRPS_M − CRPS_B（截断）。原假设是「均值 ≤ −δ」，即模型至少比无脑扇面好 δ，δ 取自回测 OOF、预先登记。用 CUSUM 式 e-detector 每周更新，阈值取 100 时，模型正常的情况下平均约 100 周才误报一次（以 [S77] 的下界为准）。

报警后按「ACI / z 吸收 → 提前用固定超参数重训（铁律 6）→ 进入研究流程」三级处理，对应 E.5。B.1 的模板形状变点检测 [S22] 可以作为第三个监控项。阈值登记前，先在 walk-forward 回测上模拟一遍：看历史上会在什么时候报警，报警后提前重训是否真的提高了得分 [S81]，结果写入 experiments.csv。

### E.3 在线 CRPS 组合：只作 P5 的影子挑战者

**结论。** Bernstein 在线聚合（BOA）及其按分位点的版本「CRPS learning」，可以让不同模型分别负责分布的中心和尾部 [S84][S82]。但它的保证是长期遗憾界。每年 50 次更新时，权重学得慢、噪声大；按分位组合还会破坏扇面路径的时序一致性（推断）。

**证据。**
- **BOA**：达到最优快速率 [S82]。
- **CRPS learning**：用 P 样条平滑权重，在线 BOA 有最优收敛性质，应用于 EUA 价格 [S84]；多变量版本应用于 24 维日前电价，相对均匀组合显著改进 [S85]。
- **集合预报的在线 CRPS 学习**：[S83] 只核实了书目。

**对方案的影响。** 不进 C1。可以作为 P5 的一个预先登记的影子挑战者，同样按 E.1 的 e-process 门槛决定能否上位。推断：如果引入，顺序定为「组合 → z → ACI」，避免三层在线修正用同一批延迟残差互相抵消或过冲。

### E.4 在线再校准：A3 的选择站得住

**结论。** 方案 A3 已经在 DtACI 和 AgACI 之间二选一（前表 [27][28]），本轮没有发现需要推翻的证据。

**证据。** 衰减步长的在线共形，在分布稳定时每个时点的覆盖都接近目标 [S87]（预印本），但漂移时反应越来越慢，与金融数据的非平稳性有冲突（推断）。在任意序列下保证整个分布校准的框架 [S88] 是预印本，实验在能源系统上，实现复杂。分位再校准 [S86] 只在数据足够时有保证。

**对方案的影响。** 推断：在每个 h 内，对 10/25/75/90% 几个分位水平各跑一个 ACI，可以近似整个分布的在线再校准，并且与前表 [25]「上下尾分开跟踪」一致。[S88] 留到 E.2 的 PIT 监控显示逐分位方法不够用时再考虑。

### E.5 治理：引用 SR 26-2，「挑战者」不是监管要求

**结论**（非学术，监管指引）。美联储 SR 11-7 已于 2026-04-17 被美联储、OCC、FDIC 联合发布的 SR 26-2 取代 [S89]。新指引强调：
- 持续监控；
- 结果分析与回测，持续超出阈值时「调整、重新校准或重新开发」；
- 有效质疑。

指引**没有使用「challenger model」一词**，也没有要求持续运行挑战者 [S89]。

**对方案的影响。** 文档中引用 SR 26-2，不再引用 SR 11-7。推断：「有效质疑」在个人项目里可以落实为：换冠军的规则在 DECISIONS.md 中**事先**登记，影子期结束后才看结果，事后不改规则。这与方案 C2 的做法一致。

## 候选名额：只有 HAR 腿升级需要占位

方案 C1 固定 6 个名额（K0–K5），登记后不增不减。本轮的 17 条建议按是否需要名额分成三类。

**第一类：修错与度量，不占名额，应放进方案 A/B。** 包括 #1（K 线内极值修正与实际值口径）、#2（e-detector 漂移报警）、#8（左尾一致性与 twCRPS/FZ）、#9（e-process 门槛）、#10（路径联合包络）、#12（B7 诊断）、#17（逐分位 ACI）。它们改变的是「怎么量」，对所有候选一视同仁。其中 #1 会改变路径护栏的数值，必须在 B6 第一次测量之前完成，否则「现行分」要重测。

**第二类：M 与 O 共用的扇面零件，不占名额，但必须在 B6 之前一次性定稿。** 包括 #3（模板首尾与两档形状）和 #4（NFP、FOMC 窗口、隔夜拆分）。按方案 0.2，O 与 M 共用模板，所以这些改动对偏差分的影响很小（推断）；它们的价值体现在原始 CRPS，以及周最高/最低价的 CRPS 上。处理方式（推断）：
- 在 B6 之前做一次**预先登记的模板对照**：只比较 O 扇面上的原始 CRPS，因为它与波动预测无关。
- 要么整体采纳，要么整体放弃，不逐项挑选。
- 这次对照计入已用试验次数 N（前表 [101]）。

**第三类：候选定义的细化，不新增名额，但要在登记前写进原候选。** #7（整日 15 分钟向量的块自助）改写 K1③；#11（随状态变化的 s_res）作为 K1④。代价是 K1 如果胜出，就分不清是哪一项起的作用。不过方案本来就是逐级累加的设计（K2 = K1 + …），这一点可以接受。

**需要名额的只有一项：HAR 腿升级（#5 + #6）**，即「VXN、VIX9D 进 HAR + 12 个 ETF 中心化共用系数」。它改变的是波动预测本身，不能当作共用零件。建议**改写 K5**，而不是挤掉其他候选：

| | 现行 K5（方案 C1） | 建议的新 K5 |
|---|---|---|
| 内容 | K3 + 比特币波动、异常成交额、ADX，只接入波动 / 大跌头 | K3 + **HAR 腿升级**：log VIX9D、QQQ 专属的 log(VXN/VIX)、异常成交额作为 HAR-X 项；12 个 ETF 按扩张窗口均值中心化后共用系数（HAR 三分量与 HExp 在登记时二选一） |
| 证据 | 比特币只有同期联动、方向会反转（前表 [96][97]）；成交量证据来自中国市场（前表 [99]）；ADX 约 1% 且只在低不确定期（前表 [88][89]） | VXN：纳指 HAR-IV 日度 0.865 [S2]，周度有摘要级支持 [S49]；面板：RFS 样本外 R² 41.2→47.0 [S44] |
| 代价 | 新数据源（比特币价格对齐） | 只加一个 FRED 序列；HAR 腿代码小改 |

理由有三：
1. HAR 腿升级的证据明显强于比特币波动和 ADX。
2. 上一轮报告本来就把成交额限定为「HAR 的异常成交额项」（前表 [99]），与新 K5 同属 HAR 腿，可以合并。
3. 比特币波动和 ADX 移到下一轮，方案 C0 的对应两行改为「下一轮」。

替换的代价是本轮不检验比特币和 ADX。如果用户更看重这两项，另一个选择是把 HAR 腿升级并入 K2③（「HAR 保留」改为「HAR 保留并升级」），但这样 K2 同时改了神经网络的标签、损失和 HAR 腿，混在一起更难归因，不推荐。

还有两点注意（推断）：
- VXN 只对 QQQ 有意义。在共用系数的 HAR 里，需要一列「本资产自己的隐含波动」：QQQ 用 VXN，其余资产暂用 VIX。这个映射要写在 `configs/` 里，代码中不能写 `"QQQ"`（CLAUDE.md 代码约定）。
- 新 K5 依然是累加设计（K3 + …），所以它与 K4（分布头）没有比较关系，只与 K3 比，这与现行方案的结构相同。

**下一轮候选池**（本轮不登记）：财报跳空倍数（#13，先调研数据源）、rough HAR（#14）、精简 SHAR（#15）、在线 CRPS 组合（#16，作为 P5 影子挑战者）、比特币波动、ADX、单独的最高/最低价分位数头、K4 的上下双尺度、整分布在线再校准 [S88]。

## 结论

上一轮文献把方案的进步来源定在「波动猜得准不准」。本轮补充表明，在这之前还有一层更基础的问题：**扇面把波动分配到路径上的方式本身有偏**。离散监测导致触及概率和周高低点偏窄；模板平滑抹掉了开盘和收盘的尖峰；NFP 和周末跳空没有被单独建模；大跌头与扇面左尾各说各话。由于 M 与 O 共用模板和噪声，这些问题对偏差分本身的影响可能有限（推断），却直接决定方案 0.4 路径护栏和 D3 触及概率表的可信度，而这恰恰是用户在前端最先看到的数字。所以本轮最重要的结论是：**在 B6 第一次测量之前，先把共用零件和路径度量修好**，否则现行分与之后的冠军比较都建立在有偏的护栏上。

第二个变化是证据的时间结构。2026 年的两篇新样本研究（[S42][S43]）系统性地推翻了 2015–2016 年「测量误差类 HAR 扩展」的周度增益，同时给出了等权组合与 rough HAR 的新支持。e-process 一类工具则把「实盘多久才能下结论」从直觉变成了算术：每年 50 个点、效应量 0.2 时大约需要 3 年（推断）。两者合起来说明：这个项目真正稀缺的不是候选，而是**能区分候选的独立周数**。名额应当留给证据最强、成本最低的 HAR 腿升级，其余改进要么作为一次性定稿的基础设施，要么交给登记日之后的实盘记录用 e-process 慢慢裁决。

## 参考文献

**主题 A 期权隐含信息**

[S1] Busch, T., Christensen, B. J., & Nielsen, M. (2011). The role of implied volatility in forecasting future realized volatility and jumps in foreign exchange, stock, and bond markets. *Journal of Econometrics*, 160(1), 48–57. https://econpapers.repec.org/article/eeeeconom/v_3a160_3ay_3a2011_3ai_3a1_3ap_3a48-57.htm （仅核实摘要）

[S2] Kambouroudis, D. S., McMillan, D. G., & Tsakou, K. (2021). Forecasting realized volatility: The role of implied volatility, leverage effect, overnight returns, and volatility of realized volatility. *Journal of Futures Markets*, 41(10), 1618–1639. DOI 10.1002/fut.22241. https://www.stir.ac.uk/research/hub/file/1738768

[S3] The Information Content of Short-Term Options（作者未能核实）. AEA 2018 年会论文草稿，2017-09-07（工作论文）. http://www.aeaweb.org/conference/2018/preliminary/paper/eiKFaF6T

[S4] Fan, Z., Wang, M. M., & Ye, Y. (2026). On options-driven realized volatility forecasting: Information gains via rough volatility model. 预印本，arXiv 2604.02743. https://arxiv.org/abs/2604.02743

[S5] Federal Reserve Bank of St. Louis. CBOE NASDAQ 100 Volatility Index (VXNCLS)，FRED 数据页（数据文档，非论文）. https://fred.stlouisfed.org/series/VXNCLS

[S6] Bollerslev, T., Tauchen, G., & Zhou, H. (2009). Expected Stock Returns and Variance Risk Premia. *Review of Financial Studies*, 22(11), 4463–4492. DOI 10.1093/rfs/hhp008. https://econpapers.repec.org/article/ouprfinst/v_3a22_3ay_3a2009_3ai_3a11_3ap_3a4463-4492.htm （仅核实摘要）

[S7] Bekaert, G., & Hoerova, M. (2014). The VIX, the variance premium and stock market volatility. *Journal of Econometrics*, 183(2), 181–192. DOI 10.1016/j.jeconom.2014.05.008. https://econpapers.repec.org/article/eeeeconom/v_3a183_3ay_3a2014_3ai_3a2_3ap_3a181-192.htm （仅核实摘要）

[S8] Almeida, C., Ardison, K., Freire, G., Garcia, R., & Orłowski, P. (2024). High-Frequency Tail Risk Premium and Stock Return Predictability. *Journal of Financial and Quantitative Analysis*, 59(8), 3633–3670. DOI 10.1017/S0022109023001199. https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/highfrequency-tail-risk-premium-and-stock-return-predictability/EB298DC2E22D7106D69C606A8EA46F7E （仅核实摘要）

[S9] Bollerslev, T., Todorov, V., & Xu, L. (2015). Tail risk premia and return predictability. *Journal of Financial Economics*, 118(1), 113–134. DOI 10.1016/j.jfineco.2015.02.010. https://econpapers.repec.org/article/eeejfinec/v_3a118_3ay_3a2015_3ai_3a1_3ap_3a113-134.htm （仅核实摘要）

[S10] Dierkes, M., Hollstein, F., Prokopczuk, M., & Würsig, C. M. (2024). Measuring Tail Risk. *Journal of Econometrics*, 241(2), 105769. DOI 10.1016/j.jeconom.2024.105769. https://publikationen.sulb.uni-saarland.de/handle/20.500.11880/37897?locale=en ；SSRN 版全文 https://www.finance.uni-hannover.de/fileadmin/finance/Download_Files/SSRN-id3789005.pdf （数字取自 SSRN 版）

[S11] DeSimone, G. (2025). Tomorrow's Crash Risk: Evidence from 1DTE Options. 工作论文（发表状态不明）. https://optionmetrics.com/research/g-desimone-tomorrows-crash-risk-evidence-from-1dte-options/ （仅核实摘要页）

[S12] Li, B., & Wang, M. (2026). Option-Implied Signals and Crash Risk: Predictability and Machine-Learning Evidence from U.S. Equity Options. 预印本，arXiv 2608.26115. https://arxiv.org/abs/2608.26115 （仅核实摘要）

[S13] Cboe Global Markets (2026). Consultation Regarding Proposed Changes to the Cboe SKEW Index, Part 2（编号 C2026100502，2026-10-05；交易所文件，非论文）. https://cdn.cboe.com/resources/release_notes/2026/Consultation-Regarding-Proposed-Changes-to-the-Cboe-SKEW-Index-Part-2.pdf

[S14] Shackleton, M., Taylor, S. J., & Yu, P. (2010). A multi-horizon comparison of density forecasts for the S&P 500 using index returns and option prices. *Journal of Banking & Finance*, 34(11), 2678–2693. https://econpapers.repec.org/RePEc:eee:jbfina:v:34:y:2010:i:11:p:2678-2693 ；https://eprints.lancs.ac.uk/id/eprint/45542 （仅核实摘要）

[S15] Arvanitis, S., McGee, R., & Post, T. (2025). Updating Density Estimates using Conditional Information Projection: Stock Index Returns and Stochastic Dominance Relations. Keio University 研讨会工作论文，2025-11-11（工作论文）. https://ies.keio.ac.jp/upload/20251111econo_Stelios-Arvanitis_WP.pdf

[S16] Adams, G., Dim, C., Eraker, B., Fontaine, J.-S., Ornthanalai, C., & Vilkov, G. (2026-07-15 草稿). Do S&P 500 Options Increase Market Volatility? Evidence from 0DTEs. 工作论文（合并 SSRN 4692190 与 4881008）. https://www.jean-sebastienfontaine.com/papers/0dte-options-volatility.pdf ；二手摘要 https://quantpedia.com/do-sp500-0dtes-options-increase-market-volatility/

[S17] Dim, C., Eraker, B., & Vilkov, G. (2024). 0DTEs: Trading, gamma risk and volatility propagation. 预印本，SSRN 4692190. https://www.maths.ox.ac.uk/node/67396 （SSRN 403；仅核实牛津研讨会摘要）

**主题 B 日内形态与事件**

[S18] Andersen, T. G., & Bollerslev, T. (1997). Intraday periodicity and volatility persistence in financial markets. *Journal of Empirical Finance*, 4(2–3), 115–158. DOI 10.1016/S0927-5398(97)00004-2. https://www.kellogg.northwestern.edu/academics-research/research/detail/1997/intraday-periodicity-and-volatility-persistence-in-financial-markets/ （仅核实摘要）

[S19] Andersen, T. G., Thyrsgaard, M., & Todorov, V. (2019). Time-varying periodicity in intraday volatility. *Journal of the American Statistical Association*, 114(528), 1695–1707. DOI 10.1080/01621459.2018.1512864. https://econpapers.repec.org/RePEc:taf:jnlasa:v:114:y:2019:i:528:p:1695-1707 （仅核实摘要）

[S20] Andersen, T. G., Su, T., Todorov, V., & Zhang, Z. (2024). Intraday periodic volatility curves. *Journal of the American Statistical Association*, 119(546), 1181–1191. DOI 10.1080/01621459.2023.2177546. https://ideas.repec.org/a/taf/jnlasa/v119y2024i546p1181-1191.html ；工作论文全文 https://www.kellogg.northwestern.edu/faculty/todorov/htm/papers/cal.pdf （内容取自 2023 年工作论文版）

[S21] Andersen, T. G., Tan, Y., Todorov, V., & Zhang, Z. (2025). Testing mean stationarity of intraday volatility curves. *Quantitative Economics*, 16(3), 1059–1091. DOI 10.3982/QE2644. https://www.econometricsociety.org/publications/quantitative-economics/2025/07/01/Testing-Mean-Stationarity-of-Intraday-Volatility-Curves （仅核实摘要）

[S22] Andersen, T. G., Tan, Y., Todorov, V., & Zhang, Z. (2025). On-line detection of changes in the shape of intraday volatility curves. *Journal of Econometrics*, article 106089. https://www.kellogg.northwestern.edu/academics-research/research/detail/2025/on-line-detection-of-changes-in-the-shape-of/ （仅核实摘要；DOI 未给出）

[S23] Engle, R. F., & Sokalska, M. E. (2012). Forecasting intraday volatility in the US equity market. Multiplicative component GARCH. *Journal of Financial Econometrics*, 10(1), 54–83. DOI 10.1093/jjfinec/nbr005. https://ideas.repec.org/a/oup/jfinec/v10yi1p54-83.html （仅核实摘要）

[S24] Bogousslavsky, V., & Muravyev, D. (2023). Who trades at the close? Implications for price discovery and liquidity. *Journal of Financial Markets*, 66, 100852. DOI 10.1016/j.finmar.2023.100852. https://ideas.repec.org/a/eee/finmar/v66y2023ics1386418123000502.html （仅核实摘要）

[S25] Lucca, D. O., & Moench, E. (2011，2013 修订). The pre-FOMC announcement drift. *Federal Reserve Bank of New York Staff Reports* No. 512（工作论文）. https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr512.pdf

[S26] Bollerslev, T., Li, J., & Xue, Y. (2018). Volume, volatility, and public news announcements. *Review of Economic Studies*, 85(4), 2005–2041. DOI 10.1093/restud/rdy003. https://public.econ.duke.edu/~boller/Published_Papers/restud_18.pdf

[S27] Kurov, A., Wolfe, M. H., & Gilbert, T. (2021). The disappearing pre-FOMC announcement drift. *Finance Research Letters*, 40, 101781. DOI 10.1016/j.frl.2020.101781. https://ideas.repec.org/a/eee/finlet/v40y2021ics1544612320315956.html （仅核实摘要）

[S28] Hu, G. X., Pan, J., Wang, J., & Zhu, H. (2022). Premium for heightened uncertainty: Explaining pre-announcement market returns. *Journal of Financial Economics*, 145(3), 909–936. DOI 10.1016/j.jfineco.2021.09.015. https://econpapers.repec.org/RePEc:eee:jfinec:v:145:y:2022:i:3:p:909-936 （仅核实摘要）

[S29] Christensen, K., Timmermann, A., & Veliyev, B. (2025). Warp speed price moves: Jumps after earnings announcements. *Journal of Financial Economics*, 167（页码与 DOI 未核实）；arXiv 2601.08962. https://arxiv.org/abs/2601.08962 ；https://ideas.repec.org/p/arx/papers/2601.08962.html

[S30] French, K. R., & Roll, R. (1986). Stock return variances: The arrival of information and the reaction of traders. *Journal of Financial Economics*, 17(1), 5–26. DOI 10.1016/0304-405X(86)90004-8. https://authors.library.caltech.edu/95112 （仅核实摘要）

[S31] Lou, D., Polk, C., & Skouras, S. (2019). A tug of war: Overnight versus intraday expected returns. *Journal of Financial Economics*, 134(1), 192–213. DOI 10.1016/j.jfineco.2019.03.011. https://econpapers.repec.org/RePEc:eee:jfinec:v:134:y:2019:i:1:p:192-213 （仅核实摘要）

[S32] Boyarchenko, N., Larsen, L. C., & Whelan, P. (2026-07-01). The disappearing overnight drift. *Liberty Street Economics*（NY Fed 博客，非同行评审）. https://libertystreeteconomics.newyorkfed.org/2026/07/the-disappearing-overnight-drift/ （原论文 The overnight drift, *Review of Financial Studies* 36(9), 3502–3547, 2023，书目来自检索，二手）

[S33] Glasserman, P., Krstovski, K., Laliberte, P., & Mamaysky, H. (2025). Does overnight news explain overnight returns? 预印本，arXiv 2507.04481. https://arxiv.org/html/2507.04481v1

[S34] Gao, L., Han, Y., Li, S. Z., & Zhou, G. (2018). Market intraday momentum. *Journal of Financial Economics*, 129(2), 394–414. DOI 10.1016/j.jfineco.2018.05.009. https://econpapers.repec.org/RePEc:eee:jfinec:v:129:y:2018:i:2:p:394-414 （仅核实摘要）

[S35] Baltussen, G., Da, Z., Lammers, S., & Martens, M. (2021). Hedging demand and market intraday momentum. *Journal of Financial Economics*, 142, 377–403. DOI 10.1016/j.jfineco.2021.04.029. https://www3.nd.edu/~zda/intramom.pdf

[S36] Li, Z., Sakkas, A., & Urquhart, A. (2022). Intraday time series momentum: Global evidence and links to market characteristics. *Journal of Financial Markets*, 57, 100619. DOI 10.1016/j.finmar.2021.100619. https://ideas.repec.org/a/eee/finmar/v57y2022ics138641812100001x.html （仅核实摘要）

[S37] Rosa, C. (2022). Understanding intraday momentum strategies. *Journal of Futures Markets*, 42(12), 2218–2234. DOI 10.1002/fut.22375. https://ideas.repec.org/a/wly/jfutmk/v42y2022i12p2218-2234.html （仅核实摘要）

[S38] Andersen, T. G., & Bollerslev, T. (1997). Heterogeneous information arrivals and return volatility dynamics: Uncovering the long-run in high frequency returns. *Journal of Finance*, 52(3), 975–1005（刊物信息来自检索）；NBER Working Paper 5752（1996）. https://www.nber.org/papers/w5752.pdf （核实的是 NBER 工作论文版）

**主题 C 波动模型**

[S39] Patton, A. J., & Sheppard, K. (2015). Good volatility, bad volatility: Signed jumps and the persistence of volatility. *Review of Economics and Statistics*, 97(3), 683–697. DOI 10.1162/REST_a_00503. https://econpapers.repec.org/RePEc:tpr:restat:v:97:y:2015:i:2:p:683-697 ；工作论文 https://public.econ.duke.edu/~ap172/Patton_Sheppard_Realized_Semivariance_7oct11.pdf （数字取自 2011 年工作论文版）

[S40] Bollerslev, T. (2022). Realized Semi(co)variation: Signs That All Volatilities are Not Created Equal. *Journal of Financial Econometrics*, 20(2), 219–252. DOI 10.1093/jjfinec/nbab025. https://public.econ.duke.edu/~boller/Papers/Semi_JFEC_2022.pdf

[S41] Bollerslev, T., Patton, A. J., & Quaedvlieg, R. (2016). Exploiting the errors: A simple approach for improved volatility forecasting. *Journal of Econometrics*, 192(1), 1–18. DOI 10.1016/j.jeconom.2015.10.007. https://cris.maastrichtuniversity.nl/ws/files/12579554/1600566.pdf （作者接受稿）

[S42] Bennedsen, M., Christensen, K., Christensen, P. K., Yu, J., & Zhang, C. (2026). The "Rough" HAR Model. 预印本，arXiv 2609.21587（v2 2026-11-18）. https://arxiv.org/abs/2609.21587

[S43] Brini, A. (2026). Forecasting Realized Volatility with Time Series Foundation Models: A Comparison with Econometric Benchmarks. 预印本，arXiv 2607.05291（v2 2026-11）. https://arxiv.org/html/2607.05291

[S44] Bollerslev, T., Hood, B., Huss, J., & Pedersen, L. H. (2018). Risk Everywhere: Modeling and Managing Volatility. *Review of Financial Studies*, 31(7), 2729–2773. DOI 10.1093/rfs/hhy041. https://pure.au.dk/ws/files/154593513/Bollerslev_2018_Risk_everywhere_VOR.pdf

[S45] Ghysels, E., Plazzi, A., Valkanov, R., Rubia, A., & Dossani, A. (2019). Direct Versus Iterated Multiperiod Volatility Forecasts. *Annual Review of Financial Economics*, 11, 173–195. DOI 10.1146/annurev-financial-110217-022808. https://econpapers.repec.org/RePEc:anr:refeco:v:11:y:2019:p:173-195 （仅核实摘要）

[S46] Wang, X., Xiao, W., & Yu, J. (2023). Modeling and forecasting realized volatility with the fractional Ornstein–Uhlenbeck process. *Journal of Econometrics*, 232(2), 389–415. DOI 10.1016/j.jeconom.2021.08.001. https://ideas.repec.org/a/eee/econom/v232y2023i2p389-415.html （仅核实摘要）

[S47] Cont, R., & Das, P. (2022，v3 2023). Rough volatility: fact or artefact? 预印本，arXiv 2203.13820. https://arxiv.org/abs/2203.13820

[S48] Claeskens, G., Magnus, J. R., Vasnev, A. L., & Wang, W. (2016). The forecast combination puzzle: A simple theoretical explanation. *International Journal of Forecasting*, 32(3), 754–762. DOI 10.1016/j.ijforecast.2015.12.005. https://econpapers.repec.org/RePEc:eee:intfor:v:32:y:2016:i:3:p:754-762 （仅核实摘要）

[S49] Branco, R. R., Rubesam, A., & Zevallos, M. (2024). Forecasting realized volatility: Does anything beat linear models? *Journal of Empirical Finance*, 78, 101524. DOI 10.1016/j.jempfin.2024.101524. https://ideas.repec.org/a/eee/empfin/v78y2024ics0927539824000598.html （仅核实摘要）

[S50] Corsi, F., Mittnik, S., Pigorsch, C., & Pigorsch, U. (2008). The Volatility of Realized Volatility. *Econometric Reviews*, 27(1–3), 46–78. DOI 10.1080/07474930701853616. https://econpapers.repec.org/RePEc:taf:emetrv:v:27:y:2008:i:1-3:p:46-78 （仅核实摘要）

**主题 D 路径、高低点与左尾**

[S51] Parkinson, M. (1980). The Extreme Value Method for Estimating the Variance of the Rate of Return. *Journal of Business*, 53(1), 61–65. DOI 10.1086/296071. https://ideas.repec.org/a/ucp/jnlbus/v53y1980i1p61-65.html （仅核实书目）

[S52] Chou, R. Y.-T. (2005). Forecasting Financial Volatilities with Extreme Values: The Conditional Autoregressive Range (CARR) Model. *Journal of Money, Credit and Banking*, 37(3), 561–582. https://econpapers.repec.org/RePEc:mcb:jmoncb:v:37:y:2005:i:3:p:561-82 （仅核实摘要）

[S53] Lyócsa, Š., Molnár, P., & Výrost, T. (2021). Stock market volatility forecasting: Do we need high-frequency data? *International Journal of Forecasting*, 37(3), 1092–1110. DOI 10.1016/j.ijforecast.2020.12.001. https://econpapers.repec.org/RePEc:eee:intfor:v:37:y:2021:i:3:p:1092-1110 （仅核实摘要）

[S54] Korkusuz, B., Kambouroudis, D., & McMillan, D. G. (2023). Do extreme range estimators improve realized volatility forecasts? Evidence from G7 Stock Markets. *Finance Research Letters*, 55(B). DOI 10.1016/j.frl.2023.103992. https://ideas.repec.org/a/eee/finlet/v55y2023ipbs1544612323003641.html （仅核实摘要）

[S55] Yu, R., Tao, Y., Chen, Y., Wang, W., & Bunn, D. W. (2026). Crossing-Free Probabilistic K-Line Forecasts Without Retraining. 预印本，arXiv 2607.26792. https://arxiv.org/abs/2607.26792 （仅核实摘要）

[S56] Broadie, M., Glasserman, P., & Kou, S. (1997). A Continuity Correction for Discrete Barrier Options. *Mathematical Finance*, 7(4), 325–349. DOI 10.1111/1467-9965.00035. https://ideas.repec.org/a/bla/mathfi/v7y1997i4p325-349.html （仅核实摘要）

[S57] Wolf, M., & Wunderli, D. (2015). Bootstrap Joint Prediction Regions. *Journal of Time Series Analysis*, 36, 352–376. DOI 10.1111/jtsa.12099. https://uzh.ch/cmsssl/econ/dam/jcr:ffffffff-935a-b0d6-0000-00004279c92d/jtsa_2015.pdf ；https://econpapers.repec.org/RePEc:zur:econwp:064

[S58] English, E. (2024). Joint Prediction Regions for time-series models. 预印本（硕士论文），arXiv 2405.12234. https://arxiv.org/abs/2405.12234

[S59] Sun, S., & Yu, R. (2024). Copula Conformal Prediction for Multi-step Time Series Forecasting. ICLR 2024. arXiv 2212.03281. https://arxiv.org/html/2212.03281v4

[S60] Diquigiovanni, J., Fontana, M., & Vantini, S. (2021，2024/2026 修订). Distribution-Free Prediction Bands for Multivariate Functional Time Series: an Application to the Italian Gas Market. 预印本，arXiv 2107.00527. https://arxiv.org/abs/2107.00527 （仅核实摘要）

[S61] Politis, D. N., & Romano, J. P. (1994). The Stationary Bootstrap. *Journal of the American Statistical Association*, 89(428), 1303–1313. DOI 10.1080/01621459.1994.10476870. https://gnosis.library.ucy.ac.cy/handle/7/57533 （仅核实书目；内容为二手）

[S62] Wiese, M., Knobloch, R., Korn, R., & Kretschmer, P. (2020). Quant GANs: Deep Generation of Financial Time Series. *Quantitative Finance*, 20(9), 1419–1440. DOI 10.1080/14697688.2020.1730426. https://arxiv.org/abs/1907.06673 （仅核实摘要）

[S63] Bühler, H., Horvath, B., Lyons, T., Perez Arribas, I., & Wood, B. (2020). A Data-driven Market Simulator for Small Data Environments. 预印本，arXiv 2006.14498. https://arxiv.org/abs/2006.14498 （仅核实摘要）

[S64] Ericson, L., Zhu, X., Han, X., Fu, R., Li, S., Guo, S., & Hu, P. (2024). Deep Generative Modeling for Financial Time Series with Application in VaR: A Comparative Review. 预印本，arXiv 2401.10370. https://arxiv.org/abs/2401.10370 （仅核实摘要）

[S65] Cetingoz, A. R., & Lehalle, C.-A. (2025，v6 2026). Synthetic Data for Portfolios: A Throw of the Dice Will Never Abolish Chance. 预印本，arXiv 2501.03993. https://arxiv.org/html/2501.03993v6

[S66] Shang, H. L., & Ji, K. (2023). Forecasting intraday financial time series with sieve bootstrapping and dynamic updating. 预印本，arXiv 2305.16531. https://arxiv.org/abs/2305.16531 （仅核实摘要）

[S67] Engle, R. F., & Manganelli, S. (2004). CAViaR: Conditional Autoregressive Value at Risk by Regression Quantiles. *Journal of Business & Economic Statistics*, 22, 367–381. https://ideas.repec.org/a/bes/jnlbes/v22y2004p367-381.html （仅核实摘要）

[S68] Fissler, T., & Ziegel, J. F. (2016). Higher order elicitability and Osband's principle. *Annals of Statistics*, 44(4), 1680–1707. DOI 10.1214/16-AOS1439. https://arxiv.org/abs/1503.08123 （仅核实摘要）

[S69] Fissler, T., Ziegel, J. F., & Gneiting, T. (2016). Expected Shortfall is jointly elicitable with Value at Risk — Implications for backtesting. *Risk*, January 2016, 58–61（行业刊物）. https://arxiv.org/abs/1507.00244 （仅核实摘要）

[S70] Taylor, J. W., & Wang, C. (2025，2026 修订). Combining a Large Pool of Forecasts of Value-at-Risk and Expected Shortfall. 预印本，arXiv 2508.16919. https://arxiv.org/abs/2508.16919 （仅核实摘要）

[S71] Liu, X., & Luger, R. (2026). Quantile-based modeling of scale dynamics in financial returns for Value-at-Risk and Expected Shortfall forecasting. arXiv 2603.02357；页面列出 IJF DOI 10.1016/j.ijforecast.2025.12.002，发表状态未在页面注明（统计时按未经同行评审计）. https://arxiv.org/abs/2603.02357 （仅核实摘要）

[S72] Allen, S., Ginsbourger, D., & Ziegel, J. (2022). Evaluating forecasts for high-impact events using transformed kernel scores. 预印本，arXiv 2202.12732. https://arxiv.org/abs/2202.12732 （仅核实摘要）

**主题 E 监控与在线组合**

[S73] Henzi, A., & Ziegel, J. F. (2022). Valid sequential inference on probability forecast performance. *Biometrika*, 109(3), 647–663. DOI 10.1093/biomet/asab047. https://arxiv.org/abs/2103.08402 ；全文 https://ar5iv.labs.arxiv.org/html/2103.08402

[S74] Choe, Y. J., & Ramdas, A. (2024). Comparing sequential forecasters. *Operations Research*, 72(4), 1368–1387. DOI 10.1287/opre.2021.0792. https://arxiv.org/html/2110.00115v6

[S75] Arnold, S., Gavrilopoulos, G., Schulz, B., & Ziegel, J. (2024–2026). Sequential model confidence sets. 预印本，arXiv 2404.18678（v4 2026-01-22）. https://arxiv.org/abs/2404.18678 （仅核实摘要）

[S76] Giacomini, R., & Rossi, B. (2010). Forecast comparisons in unstable environments. *Journal of Applied Econometrics*, 25(4), 595–620. DOI 10.1002/jae.1177. https://econpapers.repec.org/RePEc:jae:japmet:v:25:y:2010:i:4:p:595-620 （仅核实摘要；「短窗口尺寸扭曲」为二手转述）

[S77] Shin, J., Ramdas, A., & Rinaldo, A. (2024). E-detectors: a nonparametric framework for sequential change detection. *The New England Journal of Statistics in Data Science*, 2(2), 229–260. DOI 10.51387/23-NEJSDS51. https://arxiv.org/abs/2203.03532 （仅核实摘要）

[S78] Arnold, S., Henzi, A., & Ziegel, J. F. (2023). Sequentially valid tests for forecast calibration. *Annals of Applied Statistics*, 17(3), 1909–1935. DOI 10.1214/22-AOAS1697. https://arxiv.org/abs/2109.11761 （仅核实摘要）

[S79] Farran, T. (2026). When your model stops working: anytime-valid calibration monitoring. 预印本，arXiv 2603.13156. https://arxiv.org/abs/2603.13156 （仅核实摘要）

[S80] Grob, A., Daniele, M., & Ziegel, J. (2026). Sequentially valid inference for probabilistic inflation forecasts. 预印本，arXiv 2608.23064. https://arxiv.org/abs/2608.23064 （仅核实摘要）

[S81] Neri, F. (2021). Domain specific concept drift detectors for predicting financial time series. 预印本，arXiv 2103.14079. https://arxiv.org/abs/2103.14079 （仅核实摘要）

[S82] Wintenberger, O. (2017). Optimal learning with Bernstein online aggregation. *Machine Learning*, 106(1), 119–141. DOI 10.1007/s10994-016-5592-6. https://arxiv.org/abs/1404.1356 （仅核实摘要）

[S83] Thorey, J., Mallet, V., & Baudin, P. (2017). Online learning with the continuous ranked probability score for ensemble forecasting. *Quarterly Journal of the Royal Meteorological Society*. DOI 10.1002/qj.2940. https://core.ac.uk/download/217865659.pdf （仅核实书目与检索摘录；全文页拒绝访问）

[S84] Berrisch, J., & Ziel, F. (2023). CRPS learning. *Journal of Econometrics*. DOI 10.1016/j.jeconom.2021.11.008. https://arxiv.org/abs/2102.00968 （仅核实摘要；卷期未核实）

[S85] Berrisch, J., & Ziel, F. (2024). Multivariate probabilistic CRPS learning with an application to day-ahead electricity prices. *International Journal of Forecasting*, 40(4), 1568–1586. DOI 10.1016/j.ijforecast.2024.01.005. https://econpapers.repec.org/RePEc:eee:intfor:v:40:y:2024:i:4:p:1568-1586 （仅核实摘要）

[S86] Kuleshov, V., Fenner, N., & Ermon, S. (2018). Accurate uncertainties for deep learning using calibrated regression. ICML 2018. https://arxiv.org/abs/1807.00263 （仅核实摘要）

[S87] Angelopoulos, A. N., Barber, R. F., & Bates, S. (2024). Online conformal prediction with decaying step sizes. 预印本，arXiv 2402.01139. https://arxiv.org/abs/2402.01139 （仅核实摘要）

[S88] Marx, C., Kuleshov, V., & Ermon, S. (2024–2025). Calibrated probabilistic forecasts for arbitrary sequences. 预印本，arXiv 2409.19157. https://arxiv.org/abs/2409.19157 （仅核实摘要）

[S89] Board of Governors of the Federal Reserve System, OCC, & FDIC (2026-04-17). SR 26-2: Revised Guidance on Model Risk Management（监管指引，非学术）. https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm ；正文 https://www.federalreserve.gov/frrs/guidance/supervisory-guidance-on-model-risk-management.htm

### 未能核实（未作为证据使用）

以下文献只见于检索片段或媒体转述，或者页面无法打开，正文没有把它们当作证据：

- **0DTE**：Brogaard, Han & Won 的 0DTE 研究（只有 FA Magazine 的媒体转述：日波动约高 14%）；Cboe「Much Ado About 0DTEs」(2023)；普林斯顿 2026 本科论文；Božović (2025)；Pearce (2025)；QQQ/NDX 每日到期期权的推出日期。
- **期权与 VRP**：Cederburg, Johnson & O'Doherty (2023)；Lin (2023, *Applied Economics Letters*)；Bevilacqua & Tunaru (2021) 及 2020 年的 SKEW 论文；Crisóstomo & Couso (2018)；arXiv 2012.09041；Almeida 等 (2024)「1 日期限预测力强」的说法；CBOE SKEW 征求意见的最终结果。
- **日内与事件**：Savor & Wilson (2016)；Hansen & Lunde (2005)；French & Roll (1986) 的周末方差比具体数值；Gao 等 (2018) 约 1.2% 的样本外 R²；Zarattini 等关于 SPY 日内动量的工作论文；Lucca & Moench 的 *Journal of Finance* 2015 版；Hu 等 (2022) 公告后方差倍数的具体数值。
- **波动模型**：Risstad & Holand (2024, *DSFE*，只读到检索摘要)；Buccheri & Corsi 的 SHARK/HARK；Tsionas 等的 SHARP-SV；悉尼大学「HAR 内部的组合谜题」(403)；Gatheral, Jaisson & Rosenbaum (2018)；Garman–Klass (1980) 与 Rogers–Satchell (1991) 原文。
- **路径与左尾**：nikolai-alexander.com 关于触及概率的网页分析；arXiv 2105.15008；Howison & Steinberg、Dia & Lamberton 对连续性修正的扩展；*Neural Networks* 2022 的 GAN 重抽样论文；*Cogent Economics & Finance* 2016 的 VIX/GARCH 大跌 logit 研究；一个用 HAR + 分位数回归预测周高低点的 GitHub 项目（非学术来源）；KQSP 的算法细节与数据。
- **监控**：Page (1954) 的 CUSUM 与 Page–Hinkley；SR 11-7 原页面 (404)；SR 26-2 附件 PDF（无法解析）；arXiv 2404.18678 是否支持 CRPS；Thorey 等 (2017) 的改进幅度；Richter & Smetanina 对波动检验尺寸扭曲的原文。

**统计**：参考文献共 89 条，其中 47 条发表于 2022 年及以后；33 条未经同行评审，包括 23 篇 arXiv/SSRN 预印本（[S71] 按未定计入）、5 篇工作论文，以及 5 份数据、交易所、博客、行业刊物或监管文档。
