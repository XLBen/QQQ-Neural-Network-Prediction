# Transformer 只配给扇面当实盘影子

**直接回答：对主模型没有帮助，对方案有三处小帮助。** 能核实的量化机构、券商金工和学术研究里，**没有一项**在「单一指数、周度期限、几百个独立样本」的条件下证明 Transformer 或深度序列模型胜过调好的 HAR 或小 MLP。凡是 Transformer 赢的地方，都靠每期几千只股票的截面广度、百万行级的数据、日内期限，或者一个设定偏弱的基线 [T6][T9][T2][T25]。时间序列基础模型（TSFM）是唯一与本项目对口的深度路线：周度期限上 TTM 与 log-HAR 等权组合的 QLIKE 比为 0.986，改进约 1.4%（补表 [S43]）。但它们的预训练语料大多没有公布截止日，2013–2023 年的回测成绩不能作为证据 [T12][T17]（补表 [S43]）。幻方公开的只有两样：一是「2016 年开始用深度学习生成仓位、2017 年底策略全面 AI 化」，二是萤火算力集群。交易模型的结构、标签、周期和样本外成绩一概没有公开 [T26][T21]，所以方案里任何设计决定都不能引用幻方。可借鉴的东西有三类，对应方案三处：一批反证，为 C0「不加深网络」、K2③「50/50 不上调」、B7①②（种子带、神经网络对线性）提供旁证；一个可选的 P5 波动影子挑战者，即零样本 TTM 与 HAR 等权组合，只在检查点发布之后的实盘周上计分；四个不需要 Transformer 的下一轮小点子，证据都偏弱。

> **阅读说明。** 本文由三份研究笔记综合而成（西方量化与银行 AI 实验室、国内量化私募与券商金工、学术 Transformer 与 TSFM），检索日期 2026-12-11。新引用编号为 [T1]–[T42]，见文末，按来源类型分组。沿用的旧编号：「前表 [n]」指 [LITERATURE-path-score.md](LITERATURE-path-score.md)，「补表 [Sn]」指 [LITERATURE-path-score-2.md](LITERATURE-path-score-2.md)，「机构表 [In]」指 [INSTITUTIONS-path-score.md](INSTITUTIONS-path-score.md)。正文中的方案位置（C1 K0–K5、C2、B7、下一轮、P5）都指 [PLAN-path-score.md](PLAN-path-score.md)。标「推断」的是笔记或本文自己的推理，不是文献结论；标「本项目假设」的数值没有文献依据，由本项目自定。

---

## 一、幻方公开了「用了」和「算力」，没有公开模型

**能核实的只有机构官方自述，内容是里程碑，不是方法。** 幻方公司历程页写道：**2016-10-21 第一个由深度学习模型生成的股票仓位上线**，在此之前策略以线性模型和传统机器学习为主、在 CPU 上运行；**到 2017 年底几乎所有量化策略都改用 AI 模型计算**，页面称之为「策略全面AI化」。萤火一号投入近二亿元，卡数在同一页面上前后写成 500 张和 1100 张，自相矛盾；萤火二号投资十亿元，页面报告当年集群平均利用率 96% 以上、约 135 万个任务、5674 万 GPU 小时。历程页没有提到 DeepSeek [T26]。官网首页只说自己是「使用 AI 进行投资的对冲基金」，其余篇幅介绍萤火二号的软件栈：hfai.nn 算子库（称 LSTM 算子最高快 6 倍、Attention 快 30%）、hfreduce 通信和 3FS 文件系统。首页**没有披露任何模型、特征、标签、预测周期或业绩** [T27]。技术博客第 1 页（共 9 页，其余未逐页核对）全是 FlashAttention、LLaMA-2、HAI-LLM 一类大模型与算力文章，没有一篇讲市场预测 [T28]。

**萤火（Fire-Flyer）和 DeepSeek 是通用 AI 工作，与市场预测无关。** SC'24 接收的 Fire-Flyer AI-HPC 论文有 52 位作者，含梁文锋。论文描述萤火二号的 **10,000 张 PCIe A100**，称其接近 DGX-A100 的性能，成本减半、能耗降低 40%，并介绍 HFReduce、无拥塞网络和 HaiScale/3FS/HAI-Platform 软件栈。全文只讨论深度学习和大模型训练负载，**完全不涉及金融或交易** [T21]。关于 DeepSeek，笔记里唯一可核实的信息来自 Fortune 的转述：它于 2023 年成立，目标是通用人工智能 [T41]。本轮没有找到任何把 DeepSeek 模型用于市场预测的公开材料。

**媒体报道只说「幻方用 AI」，没有技术细节。** Fortune 称幻方「用人工智能预测市场趋势、辅助投资决策」，并引用《金融时报》说梁文锋 2021 年开始买入数千张 Nvidia GPU；幻方和 DeepSeek 都没有回应采访 [T41]。中国证券报报道，幻方在 2021-12-28 就业绩回撤创历史最大一事向投资者致歉。文中把原因归于「千亿规模」和当年 9 月、11 月的风格切换，但这是业内人士的说法，不是幻方自己的归因 [T42]。路透社关于幻方规模、2023 年转向 AI 模型开发、引发同业 AI 军备竞赛的报道，原文和转载页都打不开，本文不采用其中任何数字。

**推断与结论。** 首页专门优化 LSTM 和 Attention 算子，这暗示这两类结构在幻方内部负载里重要，但只是间接线索。万卡集群和「千亿规模」说明它面对的数据量与算力（推测为全 A 股截面加高频数据）比本项目大好几个数量级。「幻方用 Transformer 做指数择时或预测」这类说法，目前全部属于**传闻**。九坤的情况类似：唯一可查的公开技术资料是它赞助的 2022 年 Kaggle 竞赛，那是约 3,773 个匿名资产的截面收益预测 [T40]，冠军方案是 LightGBM + TabNet [T33][T38]。笔记没有找到明汯、灵均、衍复、锐天署名的 Transformer 预测论文；除九坤外这几家没有逐一专门检索，所以只能说「未发现」，不能说「不存在」。

## 二、二十七项研究：Transformer 赢的地方都不像本项目

下面两张表按研究对象分开。「任务」一栏只用三类：**截面选股**（每期给几千只股票排序，看 IC）、**仓位**（直接输出持仓，优化 Sharpe）、**波动预测**（预测已实现波动或 VaR，看 QLIKE、MSE 或分位数损失）。本项目属于第三类，样本是约 570 个独立周（2013–2023）加 12 个高度相关的 ETF，只用 CPU，网络为 1–2 层。

### 2.1 量化机构、银行 AI 实验室、券商金工与竞赛

| 机构或作者 | 研究（类型） | 数据与样本规模 | 任务 | 结果对比简单基线 | 对本项目可用性 |
|---|---|---|---|---|---|
| Oxford-Man（Wood, Zohren, Roberts 等） | Momentum Transformer（预印本）[T6] | 50 个连续期货，日度，1990–2020，扩展窗口 | 仓位 | 相对 LSTM（DMN）的 Sharpe 在 1995–2020 提高约 50%，在 2015–2020 提高 109%，加变点检测再提高 17%；没有和非深度基线比；作者承认它对超参数更敏感、重跑方差更大 | 不可用。只借「变点分数作特征」的思路 |
| Oxford-Man（Lim, Zohren, Roberts） | Deep Momentum Networks（同行评审，JFDS 2019）[T1] | 88 个连续期货，日度 | 仓位 | 不计成本时 Sharpe 是传统方法的两倍以上；成本在 2–3 个基点以内仍然领先 | 不可用（交易信号，不是分布预测） |
| Oxford 工程系（Saly-Kaufmann, Wood 等） | 深度金融时序大规模基准（预印本，2026）[T7] | 期货和外汇，日度，2010–2025，五个资产类别 | 仓位 | VLSTM 的 Sharpe 2.39，LPatchTST 2.32，TFT 2.20；**iTransformer 0.35、PatchTST 0.86、Mamba2 0.62，不如线性 AR1x 的 0.83**；没有做波动预测 | 方法论旁证：赢家靠门控、变量选择和循环结构，不靠注意力 |
| Oxford 统计系、Turing 研究所（Zhang, Cucuringu 等） | 机器学习与日内共性预测波动（同行评审，JFEC 2024；即前表 [57]，本轮读了全文）[T2] | S&P 500 中 93 只股票，1 分钟数据，2011–2021；约 23 万个股票-日（推断） | 波动预测 | 10、30、65 分钟期限上 LSTM/MLP 全面领先（10 分钟 QLIKE：LSTM 0.376，HAR-D 0.484）；**1 日期限上 OLS 0.178、HAR-D 0.180、MLP 0.180、LSTM 0.182**，作者归因于数据不足 | 部分可用，且是反证。可借「市场整体 RV」与「日内分段 RV」两个点子 |
| Google Cloud AI 与 Oxford | Temporal Fusion Transformer（预印本；期刊版未核实）[T8] | Oxford-Man 库约 31 个股指的日度 RV，约 10 万个样本，预测 5 日 | 波动预测 | P50 损失 TFT 0.039，其他深度模型 0.042–0.050；**基线里没有 HAR、GARCH 或线性回归** | 部分可用（期限与对象对口），但不能证明胜过 HAR |
| AQR / Kelly 等 | AI 资产定价模型（工作论文，NBER 2025/2026）[T9] | JKP 月度美股，1963–2022，132 个特征 | 截面选股 | 样本外 SDF 的 Sharpe：线性无注意力 3.6，非线性 Transformer 4.6；参数从约 10 万增到约 100 万时 Sharpe 从 3.8 升到 4.6，「斜率尚未变平」 | 不可用：注意力作用在**跨股票**维度 |
| Microsoft Research Asia | Qlib CSI300 基准（开源文档）[T25] | CSI300，20 个随机种子 | 截面选股 | Alpha158 上的 IC：**Transformer 0.0264，倒数第一**；LightGBM 0.0448，MLP 0.0376。Alpha360 上：Transformer 0.0114、信息比率 −0.34，GRU 0.0493。页面自称调参资源「非常有限」 | 旁证：原版 Transformer 输给 GBM、MLP、GRU |
| Kaggle Optiver（2021） | 第一名方案（竞赛资料，二手）[T33][T34] | 个股盘口，10 分钟窗口 | 波动预测 | LightGBM + 1D-CNN + MLP 融合，**没有 Transformer**；关键在于用 t-SNE 恢复被打乱的 time_id 顺序，再借用近邻窗口的特征 | 不可用。它是「时间结构泄漏」的反面教材 |
| Kaggle Jane Street（2021；2024–25） | 2021 年第一名；2024–25 年第二名的第三方重建（竞赛资料，二手）[T33][T35][T36][T37] | 生产级匿名数据，百万行级 | 截面或多资产收益 | 2021 年冠军为 MLP + 有监督自编码器，配 purged 时序交叉验证；2024–25 年第二名的重建版用跨资产注意力 + 因果 GRU + 每日在线更新，在线 R² 约 0.0208，冻结模型约 0.0143 | 唯一可迁移的是「在线更新 + 多种子」，本项目已在做 |
| Kaggle G-Research | 前列方案（竞赛资料，二手）[T33] | 加密资产，高频 | 收益 | 第 2、3 名是 LightGBM，Transformer 编码器只排第 7 | 不可用 |
| 九坤（Kaggle Ubiquant，2022） | 前列方案（竞赛资料，二手）[T33][T38][T40] | 约 3,773 个资产 × 300 个匿名特征 | 截面选股 | 第 1 名 LightGBM + TabNet，第 2 名纯 LightGBM；**第 3 名是 6 层 Transformer，在同一天约 3,500 个资产之间做注意力** | 不可用（本项目没有截面） |
| 幻方 | 历程页、首页、Fire-Flyer 论文（机构官方 / 预印本）[T26][T27][T21] | 未披露 | 未披露 | 未披露 | 不可用 |
| 华泰金工 | 人工智能系列之九：RNN/LSTM/GRU（券商研报，2017）[T29] | 全 A，月频，2011–2017，7 段滚动 | 截面选股 | 样本外 AUC 0.541–0.558；**原文结论是月频数据量小，神经网络综合表现不如 XGBoost** | 结论可用：小样本下神经网络不占优 |
| 广发金工 | Transformer 量价选股（券商研报，2023，转载）[T30] | 中证 500、沪深 300、全 A，月频，训练 2000–2019 | 截面选股 | 中证 500 上 IC 0.034、RankIC 0.027，多空年化 18.51% | 不可用 |
| 华泰金工 | 人工智能 89：高频量价选股（券商研报，2025，转载）[T31] | 全 A，分钟线、tick，2017–2025，周度调仓，**不计成本** | 截面选股 | 三模型集成的周度 RankIC 11.64%；**逐日收益序列标签不如 10 日总收益标签**（只给了图） | 不可用；关于标签的那一点是 `n_path` 的弱旁证 |
| 中邮证券 | LSTM-GHMM 择时（券商研报，2026）[T32] | 多个指数，2021 年起；90 天 × 25 维特征 | 指数择时（状态识别） | LSTM 只做降维，状态由 GHMM 判断；作者承认在 2021 年和 2026 年适应性差，并**事后加了一条干预规则**；没有看到严格的基线比较 | 不可用：方案已决定不把体制分类当预测特征 |
| 上海交大、阿里巴巴（非量化机构） | MASTER（同行评审，AAAI 2024）[T3] | CSI300/800 日频，2008–2022 | 截面选股 | CSI300 上 IC 0.064，最佳基线 0.054；**CSI800 上 ICIR 0.40，低于 Transformer 基线的 0.43** | 部分可用：用市场状态给特征加门控，与本项目的输入闸门相近 |

### 2.2 学术界：Transformer 与 TSFM 用于波动和收益

| 机构或作者 | 研究（类型） | 数据与样本规模 | 任务 | 结果对比简单基线 | 对本项目可用性 |
|---|---|---|---|---|---|
| Brini（2026） | TSFM 预测已实现波动（预印本；即补表 [S43]） | 50 个资产，h = 5 | 波动预测 | **TTM 对 log-HAR 的 QLIKE 比为 0.989，等权组合 0.986**，其他 TSFM 没有改善 | 最对口；支撑 P5 的「HAR + TTM 等权」 |
| Goel, Pasricha, Magris, Kanniainen（2025） | TimesFM 2.0 预测 RV（预印本）[T10] | 21 个股指，日度，2000–2021，每个指数 3,691–5,737 个观测；预测 1 天 | 波动预测 | 零样本 TimesFM（上下文 512）的 QLIKE 为 0.19253，HAR 0.20083，好约 4%；**HAR 只重估了 3 次**；最优模型在同一份样本外结果上挑出；没有检查语料重叠 | 部分可用；幅度可能被弱基线放大 |
| Goel, Pasricha, Kanniainen | TimesFM 预测 VaR（预印本）[T11] | S&P 100 日收益，2005–2023，样本外 2,268 次 | VaR 分位数 | 零样本分位数头「未经校准」（仓库原话）；微调后与 GAS 打平，在 5% 和 10% 水平上**打不过历史滚动分位数** | TSFM 的分位数不能直接用 |
| Rahimikia, Ni, Wang（2025） | 重访金融 TSFM（预印本）[T12] | 94 国个股，约 20 亿观测；美国样本外约 1,800 万 | 收益（截面） | **零样本 R²：Chronos-large −1.37%，TimesFM −2.80%**；按年从头预训练才有收益，但 CatBoost 的拟合仍更好；耗费约 5 万 GPU 小时 | 否定「零样本 TSFM 预测 P(up)」 |
| Noguer i Alonso, Pereira Franklin（2026） | 金融收益 TSFM（预印本）[T13] | 5 只股票，评估期 2024-08 至 2026-02，期限 20 天 | 收益 | TSFM 赢下 10 个任务中的 8 个，但**相对随机游走的技能分只有 10⁻³ 量级**；只有 2 处显著；局部训练的 iTransformer 赢了 META 的两个任务 | 同上；方向头不引入 TSFM |
| Bulut（2026） | 历史冲突与 TSFM 收益预测（预印本）[T14] | 模拟数据，每个过程 1,024 次重复；56 个真实资产 | 收益 | 结构变化时信号消失；输入长度从 256 缩到 64 时 MAE 上升 1.77–4.58 bp，**两种长度都打不过零预测** | 上下文长度必须预先登记 |
| Souto, Moradi（2024） | 「Transformer 能改变金融预测吗」（同行评审，CFRI）[T5] | 80 只股票的 RV | 波动预测 | 摘要称 Informer、Autoformer、PatchTST「表现突出」，在历史有限和高波动期尤其如此，TFT 表现差；**与 HAR 的数值对比在付费墙后** | 反证之一，幅度无法核实 |
| Zeng 等（2022） | DLinear（预印本）[T15] | 9 个长期预测数据集 | 通用预测 | 一层线性模型在**所有情形**都胜过当时的 Transformer | 方法论：先打过极简基线 |
| Qiu 等（2024） | TFB 公平基准（同行评审，PVLDB）[T4] | 10 个领域，8,068 条单变量序列 | 通用预测 | 指出以往评估「对传统方法有偏」、流程不一致 | 方法论旁证 |
| Audrino, Chassot（2024） | HARd to Beat（预印本；即前表 [55]） | 1,445 只股票 | 波动预测 | 每天滚动重估的 WLS HAR 的 MSE 为 0.432，NN 为 0.559 | 基线怎么估，能决定谁赢 |

## 三、四个错位让机构成绩搬不过来

**第一个错位是截面广度。** 所有「Transformer 明显胜出」的机构结果，注意力都作用在**同一时刻的不同资产之间**，而不是一条序列的过去时刻之间。Kelly 等的 AI 定价模型让一只股票的权重取决于其他股票的特征 [T9]。Ubiquant 第 3 名在同一天约 3,500 个资产之间做注意力 [T33]。Jane Street 第二名的重建版也是同一时间戳上的跨资产注意力 [T37]。MASTER 的增益同样来自跨股票注意力 [T3]。券商 Transformer 选股的周度 RankIC 在 3%–11% 之间 [T30][T31]，单期很低，靠几千只股票的广度累积成高信息比率（推断，依据是主动管理基本定律）。本项目每周只有一个目标资产，12 个 ETF 同日冲击高度相关，没有这种广度可吃。

**第二个错位是样本量，而且这是最硬的一条。** Zhang 等合并了 93 只股票、约 23 万个股票-日（推断），在 1 日期限上 MLP 和 LSTM 仍打不过 OLS 和 HAR，作者直接归因于「数据少」[T2]。华泰 2017 年在月频选股上得出同样结论，后来靠转向分钟和 tick 数据把样本放大几个数量级，Transformer 才开始占优 [T29][T31]。Qlib 用 20 个种子取平均，原版 Transformer 在 CSI300 上仍排在末尾 [T25]。TFT 的作者特意选波动数据集来检验「在更小、更嘈杂的数据上是否过拟合」，而那个数据集也有约 10 万个样本 [T8]。本项目约 570 个独立周，比这些场景小 2–4 个数量级（推断）。前表 [65] 早已显示，即使在大型个股面板上，表现也在 3 层以内见顶。

**第三个错位是期限。** 同一篇论文里，神经网络在 10–65 分钟期限上大幅领先 HAR，到 1 日期限就落后 [T2]。期限越长，可用的独立样本越少，目标也越平滑，HAR 的「日、周、月」结构正好覆盖周度目标（推断）。收益方向则更糟：现成 TSFM 零样本基本等于随机游走，甚至更差 [T12][T13][T14]。这与机构表 [I4][I15]「周度方向没有证据」的结论一致。

**第四个错位是任务和基线。** Momentum Transformer、Deep Momentum Networks 和 Oxford 2026 基准都直接优化 Sharpe、输出仓位 [T6][T1][T7]，Kaggle 优化的是截面 R² 或相关系数，它们都不产出校准过的分布，而本项目评的是扇面的 CRPS。基线同样关键：TFT 没有和 HAR 比 [T8]；Goel 等的 HAR 只重估了 3 次 [T10]；Audrino 和 Chassot 证明，HAR 改为每天滚动重估就足以把排名翻过来（前表 [55]）。

### 反证要正面对待

| 反证 | 说了什么 | 为什么不推翻结论 |
|---|---|---|
| Souto & Moradi 2024 [T5] | 同行评审；PatchTST 等在 RV 上「表现突出」，**在历史有限时尤其如此** | 这是唯一直接支持「小样本下 Transformer 有用」的同行评审证据，但样本是日度个股，相对 HAR 的幅度在付费墙后，无法核实 |
| Goel 等 2025 [T10] | 零样本 TimesFM 的 QLIKE 比 HAR 好约 4%，DM/GW 检验 p < 0.10 | 1 日期限；HAR 只重估 3 次；最优版本事后挑出；没有排查预训练重叠 |
| Brini 2026（补表 [S43]） | h = 5 时 TTM 与 log-HAR 组合的 QLIKE 比为 0.986 | 方向对，幅度约 1.4%；两者误差相关 0.984，增益的 88% 来自多样性项（补表 [S43]）。这是影子挑战者的依据，不是换主模型的依据 |
| Christensen 等 2023（前表 [49]） | 水平值上 NN 的 MSE 比 HAR 低约 11.5% | 换到对数空间后各模型「几乎相同」，而本项目用对数波动 |
| Zhang 等 2024 [T2] | 日内期限上 LSTM 明显胜过 HAR | 同一篇论文里，1 日期限就反过来了 |
| Rahimikia 等 2025 [T12] | 在金融数据上按年从头预训练的 Chronos-small，年化 36.84%、Sharpe 5.42 | 截面个股、约 5 万 GPU 小时，CatBoost 的拟合仍更好，远超 CPU 预算 |
| Kelly 等 AIPM [T9]；前表 [66] | 复杂度越高越好，「斜率尚未变平」 | 截面定价问题，并且受到前表 [67] Nagel 的质疑 |
| Noguer i Alonso 2026 [T13] | 局部训练的 iTransformer 在个别资产上胜过 TSFM | 技能分只有 10⁻³ 量级 |

整体判断：反证是真实存在的，但每一条要么样本大得多，要么期限短得多，要么基线偏弱。唯一同时对口「周度期限加强基线」的 Brini，给出的改进只有约 1%。

## 四、预训练污染让 2013–2023 年的回测不能当证据

**问题在于语料截止日不透明，而不在于模型准不准。** Rahimikia 等明确指出，公开发布的 TSFM 的预训练语料可能与测试期重叠，所以他们改为按年、只用截至当时的数据从头预训练 [T12]。Brini 同样指出「大多数模型没有公布确切的预训练数据截止日」，Moirai 2.0、Moirai-MoE、Sundial 的金融数据集也没有公开（补表 [S43]）。模型卡的情况是：TimesFM 2.5 只给出 Wikimedia（2023-11）和 Google Trends（2022 年底）的截止日，GiftEvalPretrain 没有给 [T24]；Chronos-Bolt 既没有截止日，也没有说明是否含金融数据 [T23]；**TTM r2 的预训练数据是电力、天气、交通等，金融相关只有一个 Bitcoin 数据集，没有股票和汇率**，但同样没有截止日 [T22]。Chronos 原论文自己也报告，模型在训练语料**之内**的数据集上显著领先，在新数据集上零样本只是「相当，偶尔更好」[T16]，可见「见过没见过」会影响成绩。用 TimesFM 做 RV 预测的 Goel 等没有检查语料与评估期是否重叠 [T10]。

**2026 年的两项实证说明，污染的影响方向不定，所以不能拿「污染大概无害」来豁免。** Chen 等为每个金融 TSFM 准备了按年独立训练的版本，与「越过预测起点训练」的版本比较：美国环境下 **20 个组合中有 18 个 MSE 反而更高**，确定性等价收益的中位数差为 −1.77 个百分点。作者的结论是：时间暴露属于信息集违规，但它本身不是成绩被夸大的证据 [T17]。Yang 等在非金融的雨量数据上逐值核对 Chronos 的语料，发现语料内的站点反而**更难**预测，污染带来的差距上界约为交叉熵的 5.2%–5.7% [T18]。语言模型方面，LAP 检测显示前瞻倾向在训练截止日之前明显大于零、之后接近零 [T19]；ChronoBERT 估计新闻预测里的前瞻偏差「适度」，但依赖模型和应用 [T20]。Kaggle Optiver 冠军靠恢复被打乱的时间顺序获益，则是竞赛里「时间结构泄漏」的现成例子 [T33]。

**对本项目的含义。** QQQ 2013–2023 的价格几乎肯定以某种形式存在于公开网络数据中，而模型卡无法排除它进入了语料（推断）。按铁律 1 的精神，**任何 TSFM 在 2013–2023 回测期内的成绩，都不能作为挑选或替换的依据**。2024 年以后的保留集也不行：一方面它可能同样在语料里，另一方面铁律 3 只允许打开一次，那一次已经留给 C2 比较冠军与 K0。唯一干净的评估窗口是「检查点发布日」与「DECISIONS.md 登记日」中较晚者之后的实盘周。还有一个结构性后果：零样本 TSFM 的参数量（48M 级）远超 CLAUDE.md「1–2 层、几十个神经元」的预算，而「加大容量要有回测证据」这条路对它走不通，所以它**只能靠实盘证据晋级**，晋级本身还要另行登记 DECISIONS.md（推断）。

## 五、对方案的具体建议

### 5.1 本轮不做的事

| 不做 | 方案位置 | 理由 |
|---|---|---|
| 不把任何 Transformer、TFT、PatchTST、iTransformer 或 TSFM 加进候选 | C1（K0–K5 登记后不增不减）；C0「按深度分组、加深网络」一行 | 第三节的四个错位；Oxford 2026 基准中纯注意力模型不如线性模型 [T7]；Qlib 中 Transformer 垫底 [T25] |
| 不把零样本 TSFM 当作 B7⑤ 的第四条「零拟合基线」 | B7⑤ | 它在 2016–2023 上的数字受污染（第四节），和 EWMA、RiskMetrics 不同，不能作为参照 |
| 不在 570 周上微调 TSFM，不用 TSFM 给 P(up) 或 P(<−3%) | K1–K4 | 零样本收益预测约等于随机游走 [T12][T13]；分位数头未经校准，也打不过历史分位数 [T11]；−3% 落在默认 10%–90% 分位网格之外（推断） |
| 不为「看一眼」而在 2013–2023 或保留集上跑 TSFM 回测 | C2 的试验次数 N；铁律 3、5 | 跑了就要记入 experiments.csv 并计入波动族的 N，而且得到的数字因为污染没有用 |
| 不改 K2③ 的 50/50，不扩大网络容量 | K2③、CLAUDE.md 复杂度预算 | 在 1 日期限上 OLS/HAR 已不输神经网络 [T2]；新证据支持等权（补表 [S43]）；Moirai-MoE 这类专家混合结构本来就在「暂不引入」名单里 |
| 不引入以 Sharpe 为损失的仓位网络（Momentum Transformer、DMN 一类） | 0 节「方向不作为改进目标」 | 任务不同，输出的不是分布 [T6][T1] |
| 不在任何决定里引用「幻方或 DeepSeek 用 AI」 | DECISIONS.md | 只有「用了」，没有方法，也没有样本外成绩（第一节） |

另有几处现行设计**得到旁证、无需改动**。B7① 种子带：Momentum Transformer 作者承认重跑之间方差大，并取 5 次平均 [T6]。B7② 每个头都和线性模型比：依据是 Zhang 等的结果 [T2] 和 DLinear [T15]。`mlp_gated` 的输入闸门：Oxford 2026 基准的赢家靠的正是变量选择和门控 [T7]。`n_path` 单独计分、不牵动主目标：华泰 AI89 的标签对照是弱旁证 [T31]。每周重训加 vmap 多种子：Jane Street 重建版里「在线更新 + 17 个种子」的提升是旁证 [T37]。A2 的揭晓时间测试：Optiver 时间结构泄漏是反面例子 [T33]。

### 5.2 可选的 P5 影子挑战者：「HAR ⊕ 零样本 TSFM」

这个挑战者**可选、优先级低**。按方案 C2 的算术，效应量 0.2 时约需 150 周；Brini 那种约 1.4% 的 QLIKE 改进对应的效应量多半远低于 0.2（推断），所以影子期很可能「长期无结论」。做它的价值在于：用几乎为零的训练成本，给 P5 放一个与神经网络腿**结构上不同**的对照，并按 DECISIONS.md 2026-12 的安排，与「逐周微调」挑战者一起跑。

| 项目 | 规定 |
|---|---|
| 模型 | 首选 **IBM Granite TTM r2，零样本**：805k 参数，纯 CPU 可跑，Apache-2.0，只输出点预测；预训练语料里没有股票和汇率 [T22]；Brini 的 TSFM 中只有它对 log-HAR 有改进（补表 [S43]）。备选 **Chronos-Bolt small（48M）**，它能输出分位数，但分位数在这里用不上 [T23]。**两者在登记时二选一**，不事后挑选；如果两个都跑，按补表 [S75] 用序贯模型置信集处理多个挑战者 |
| 输出范围 | **只给下周 log-RV 的点预测**。方向、大跌概率和扇面分位数都沿用冠军，不用 TSFM 的分位数 [T11] |
| 输入 | QQQ 自己的 log-RV 序列，口径与 K2① 标签和 B2 一致（5 分钟 RV + 隔夜/周末跳空）。序列频率（日度或周度）和上下文长度在登记时固定，之后不改 [T14] |
| 组合 | 与冠军的 HAR 腿（每周用固定超参数重估）在对数尺度上**等权 0.5/0.5**。这样挑战者与冠军 `mlp_har` 的唯一差别是「TSFM 腿」对「神经网络腿」。还原为水平值时沿用冠军的 Jensen 修正口径 exp(ŷ + ŝ²/2)（补表 [S42]）。如果 K5 升级了 HAR 腿，就用登记时冠军的那条 HAR 腿 |
| 扇面 | 只替换波动水平，日内模板、κ/ACI 状态、z、尾部形状全部沿用冠军（推断：这样比较的只是「波动猜得准不准」，与 O 扇面的设计思路相同） |
| 计分起点 | 检查点发布日与 DECISIONS.md 登记日中**较晚者之后**的第一个周五锚点。**不做历史回测，不碰保留集** |
| 冻结 | 检查点版本号（哈希）、推理库版本、上下文长度、输入变换、组合权重全部写进 `configs/` 和 DECISIONS.md；任何一项改动都算一个新挑战者，计分从零开始 |
| 存档 | 每天在冠军预测写入的同时，把挑战者的预测写进 `results/live/<预测日>/` 下的一个新文件，不改 `prediction.json`、`fan.json`（铁律 4）；复盘结果写进 `review.json`。推理失败不能阻塞冠军的预测（推断） |
| 评分与晋级 | 沿用 C2：周五锚点逐周原始 CRPS 差先截断成有界值，再跑 e-process，越过 1/α（α = 0.05 时为 20）才进入替换流程（补表 [S73][S74]）。逐周 QLIKE 差只作诊断。晋级时还要在 DECISIONS.md 论证它超出复杂度预算的理由 |
| 放弃规则（预先登记；阈值为本项目假设） | 满足任一条即停止并登记：① 满 156 个周五锚点仍未过门槛（与方案「效应量 0.2 约需 3 年」一致）；② 得分差的置信序列（补表 [S74]）整体落在「挑战者更差」一侧；③ 检查点下架，或同一输入无法复现同一输出 |
| 新依赖 | 在 DECISIONS.md 记一条：理由（只跑影子、零样本、CPU 推理）；替代方案（不做 TSFM；rough HAR 补表 [S42]；在线 CRPS 组合补表 [S84]）；风险（语料不透明、功效低）。代码放在 `models/` 下，不新增顶层模块 |

### 5.3 下一轮的低成本点子：都不需要 Transformer

| 点子 | 放在哪里 | 证据强度 | 依据与局限 |
|---|---|---|---|
| **日内分段 RV 进 HAR**（Zhang 等的 Intraday2Daily：用更细的日内分段 RV 代替或补充日度 RV 滞后） | 下一轮 HAR-X 候选，属于波动族，计入 N | **中偏弱**：同行评审，但证据来自个股、10 分钟到 1 日的期限；周度没有检验过 | [T2]；Optiver 冠军的关键特征也是短窗口 RV [T33]（二手）。本项目只有 QQQ 有 5 分钟数据，且从 2016 年开始，所以只能作为目标资产自身特征，2016 年前缺失；与现有 `rv5` 组和 K5 部分重叠，登记前要说清楚增量在哪里 |
| **市场整体 RV**（Zhang 等的 Augmented：把市场 RV 加进每个资产的预测） | 下一轮 HAR-X 项，计入 N | **弱到中**：1 日期限上最优的几个模型都是 Augmented 版本 [T2]，但笔记里没有「加与不加」的单独幅度 | 推断：可以用 12 个 ETF 日度 RV 的横截面平均（2008 年起，日线 OHLC 就够），作为全市场共用的特征；与 K5② 的中心化面板互补 |
| **变点分数特征** | 下一轮，只接波动头和大跌头，不接方向头 | **弱**：唯一的证据是 Momentum Transformer 加入变点检测后 Sharpe 提高 17%，属于仓位任务的预印本 [T6] | 必须是只用过去数据的在线统计量，会被防泄漏测试自动覆盖；与 B7④ 的模板形状变点检测（补表 [S22]）、D2 的 e-detector 属于同一类工具，可以共用实现（推断） |
| **由状态调节的输入闸门**（闸门开度随 log VIX、近期 RV 这类连续状态变量变化） | 下一轮结构候选，计入 N；保持 1–2 层 | **弱**：MASTER 的增益主要来自跨股票注意力，而且 CSI800 上的 ICIR 低于基线 [T3]；Oxford 基准只说明门控和变量选择整体有效 [T7] | 状态只能用连续变量，不能用离散的体制标签：方案已决定「体制分类当预测特征」不做，所以中邮的 LSTM + GHMM 不采用 [T32] |

## 结论

这轮调研最有用的发现，不是「Transformer 不行」，而是搞清楚了**它在哪里行、为什么行**：注意力的收益来自资产之间的截面信息共享，来自日内的海量样本，或者来自偏弱的基线。这三样本项目都没有，也不该人为制造。时间序列基础模型给出的「约 1% 改进」，同样碰上本项目真正稀缺的资源，即能区分候选的独立周数，还另外带来一个其他模型没有的问题：它的历史成绩在结构上就不可审计。所以它最合理的位置是一个冻结、只在实盘计分、预先写好放弃规则的影子挑战者，而不是候选名额。

对量化机构的观察也改变了方案的叙事。幻方、九坤和券商金工公开的东西，要么只证明「用了」，要么是截面选股问题，对周度单指数的分布预测几乎没有可迁移的方法。真正可迁移的，反而是这些机构结果里的工程纪律：多种子平均、在线更新、先打过线性基线、提防时间结构泄漏。本项目的方案已经全部具备这些。下一轮如果要从这批文献里拿东西，应该拿 HAR 的输入（日内分段 RV、市场 RV），而不是网络结构。

---

## 参考文献

### 同行评审

[T1] Lim, B., Zohren, S., & Roberts, S. (2019). Enhancing Time Series Momentum Strategies Using Deep Neural Networks. *The Journal of Financial Data Science*, Fall 2019. https://arxiv.org/abs/1904.04912

[T2] Zhang, C., Zhang, Y., Cucuringu, M., & Qian, Z. (2024). Volatility Forecasting with Machine Learning and Intraday Commonality. *Journal of Financial Econometrics*, 22(2), 492–530. https://arxiv.org/pdf/2202.08962 ；https://ideas.repec.org/a/oup/jfinec/v22y2024i2p492-530..html （即前表 [57]；本轮读了 arXiv 全文）

[T3] Li, T., Liu, Z., Shen, Y., et al. (2024). MASTER: Market-Guided Stock Transformer for Stock Price Forecasting. AAAI 2024. https://arxiv.org/abs/2312.15235 ；https://arxiv.org/html/2312.15235v1 （单位为上海交通大学、阿里巴巴，非量化机构）

[T4] Qiu, X., et al. (2024). TFB: Towards Comprehensive and Fair Benchmarking of Time Series Forecasting Methods. PVLDB 2024. https://arxiv.org/abs/2403.20150 （只读了摘要页）

[T5] Souto, H. G., & Moradi, A. (2024). Can transformers transform financial forecasting? *China Finance Review International*（ahead of print）. DOI 10.1108/CFRI-01-2024-0032. https://www.emerald.com/cfri/article/doi/10.1108/CFRI-01-2024-0032/1249263/Can-transformers-transform-financial-forecasting （全文付费，只读了摘要）

### 预印本与工作论文

[T6] Wood, K., Giegerich, S., Roberts, S., & Zohren, S. (2021/2022). Trading with the Momentum Transformer: An Intelligent and Interpretable Architecture. arXiv 2112.08534. https://arxiv.org/abs/2112.08534 ；https://arxiv.org/pdf/2112.08534

[T7] Saly-Kaufmann, A., Wood, K., Calliess, J.-P., & Zohren, S. (2026). Deep Learning for Financial Time Series: A Large-Scale Benchmark of Risk-Adjusted Performance. arXiv 2603.01820. https://arxiv.org/html/2603.01820v1

[T8] Lim, B., Arık, S. Ö., Loeff, N., & Pfister, T. (2019/2020). Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting. arXiv 1912.09363 v3. https://arxiv.org/pdf/1912.09363 （常见说法是发表于 IJF 2021，期刊卷期未核实）

[T9] Kelly, B. T., Kuznetsov, B., Malamud, S., & Xu, T. A. (2025，2026-06 修订). Artificial Intelligence Asset Pricing Models. NBER Working Paper 33351（工作论文）. https://www.nber.org/papers/w33351 ；https://www.nber.org/system/files/working_papers/w33351/w33351.pdf

[T10] Goel, A., Pasricha, P., Magris, M., & Kanniainen, J. (2025). Foundation Time-Series AI Model for Realized Volatility Forecasting. arXiv 2505.11163. https://arxiv.org/abs/2505.11163 ；https://arxiv.org/html/2505.11163v1

[T11] Goel, A., Pasricha, P., & Kanniainen, J. (2024/2025). Time-Series Foundation Model for Value-at-Risk Forecasting. arXiv 2410.11773 v6. https://arxiv.org/html/2410.11773v6

[T12] Rahimikia, E., Ni, H., & Wang, W. (2025). Re(Visiting) Time Series Foundation Models in Finance. arXiv 2511.18578. https://arxiv.org/html/2511.18578v1

[T13] Noguer i Alonso, M., & Pereira Franklin, H. (2026). Pretrained Time-Series Foundation Models for Financial Return Forecasting. arXiv 2606.27100. https://arxiv.org/html/2606.27100

[T14] Bulut (2026). Conflicting History in Foundation Model Return Forecasts. arXiv 2610.25822. https://arxiv.org/abs/2610.25822

[T15] Zeng, A., Chen, M., Zhang, L., & Xu, Q. (2022). Are Transformers Effective for Time Series Forecasting? arXiv 2205.13504. https://arxiv.org/abs/2205.13504 （常见说法是 AAAI 2023，页面上未核实）

[T16] Ansari, A. F., et al. (2024). Chronos: Learning the Language of Time Series. arXiv 2403.07815. https://arxiv.org/abs/2403.07815

[T17] Chen, Chen, Chen, Huang, & Zhang (2026). Does Training on Future Data Pay? Look-Ahead Bias in Forecasting with Pretrained Models. arXiv 2609.20554. https://arxiv.org/abs/2609.20554

[T18] Yang, Sehgal, & Bayati (2026). How much does pretraining contamination help time series foundation models? arXiv 2611.35071. https://arxiv.org/abs/2611.35071

[T19] Gao, Jiang, & Yan (2025/2026). Detecting Lookahead Bias in LLM Forecasts. arXiv 2512.23847. https://arxiv.org/abs/2512.23847

[T20] He, Lv, Manela, & Wu (2025). Chronologically Consistent Large Language Models. arXiv 2502.21206. https://arxiv.org/pdf/2502.21206 ；AEA 2026 会议条目 https://www.aeaweb.org/conference/2026/program/paper/BrRDGQHe

[T21] An, W., et al.（52 位作者，含梁文锋）(2024). Fire-Flyer AI-HPC: A Cost-Effective Software-Hardware Co-Design for Deep Learning. arXiv 2408.14158（已被 SC'24 接收）. https://arxiv.org/abs/2408.14158

### 机构官方、模型卡与开源文档

[T22] IBM. Granite TimeSeries TTM r2 模型卡. Hugging Face. https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2

[T23] Amazon. Chronos-Bolt 模型卡. Hugging Face. https://huggingface.co/amazon/chronos-bolt-base

[T24] Google. TimesFM 2.5（200M，PyTorch）模型卡. Hugging Face. https://huggingface.co/google/timesfm-2.5-200m-pytorch

[T25] Microsoft. Qlib benchmarks README. https://raw.githubusercontent.com/microsoft/qlib/main/examples/benchmarks/README.md

[T26] 幻方量化. 公司历程（访问于 2026-12）. https://www.high-flyer.cn/history

[T27] 幻方量化. 官网首页. https://www.high-flyer.cn/

[T28] 幻方量化. 技术博客（第 1/9 页）. https://www.high-flyer.cn/blog/

### 券商研报

[T29] 华泰证券（林晓明、陈烨）(2017-11-24). 人工智能选股之循环神经网络模型——华泰人工智能系列之九. https://qiniu-images.datayes.com/huatai9.pdf （核对了第 1 页）

[T30] 广发证券 (2023-04-06). Transformer 架构下的量价选股策略：ChatGPT 核心算法应用于量化投资（BigQuant 转载，非券商官网）. https://bigquant.com/square/paper/06f9211b-171e-4e9e-bc50-0f9888131dbe

[T31] 华泰证券金工 (2025-03). 人工智能 89：多角度改进高频量价选股模型（新浪财经转载）. https://finance.sina.com.cn/roll/2025-03-25/doc-ineqwwwh2275742.shtml

[T32] 中邮证券（黄子崟）(2026-07-09). 市场脉搏(2)：基于 LSTM-GHMM 混合方案的量化择时与动态仓位管理. https://pdf.dfcfw.com/pdf/H3_AP202607091826846688_1.pdf （核对了第 1 页）

### 竞赛资料（二手）

[T33] zizouhe. Kaggle 金融竞赛方案阅读笔记（Optiver、Jane Street、G-Research、Ubiquant）. https://zizouhe.github.io/reading-notes/notes/kaggle-fin.html

[T34] chrisrichardmiles. Optiver 第 91 名复盘. https://chrisrichardmiles.github.io/chrisrichardmiles/projects/optiver/index_optiver.html

[T35] BulletTech. Kaggle Jane Street 经验. https://bullettech.github.io/BulletTech/Main_Course/Machine_Learning/2022-01-30-Kaggle-exp-s2

[T36] anilkeshwani. Jane Street Real-Time Market Data Forecasting 竞赛页剪藏. https://anilkeshwani.github.io/garden/Clippings/Jane-Street-Real-Time-Market-Data-Forecasting--Kaggle

[T37] cweill. jane-street-causal-forecasting（Jane Street 2024–25 第二名方案的第三方重建，仓库自称不是作者代码，也不是经过验证的复现）. https://github.com/cweill/jane-street-causal-forecasting

[T38] ML Contests. Tabular data competitions 汇总. https://mlcontests.com/tabular-data/

[T39] Kaggle. Ubiquant Market Prediction「[1st Place Solution] - Our Betting Strategy」（只拿到标题，正文未读取）. https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/k-i-y-1st-place-solution-our-betting-strategy

[T40] user-jiyichen. Ubiquant-Market-Prediction-Competition（参赛者 README）. https://github.com/user-jiyichen/Ubiquant-Market-Prediction-Competition

### 媒体二手

[T41] Ma, J. (2025-01-27). 关于 DeepSeek 创始人梁文锋与幻方量化交易的报道（标题未逐字记录）. *Fortune*. https://fortune.com/2025/01/27/deepseek-founder-liang-wenfeng-hedge-fund-manager-high-flyer-quant-trading/

[T42] 中国证券报 (2022-01-04). 幻方量化业绩回撤致歉相关报道. https://cs.com.cn/tzjj/smjj/202201/t20220104_6232480.html （页面有乱码，回撤数值无法确认）

### 沿用的旧编号

前表 [49] Christensen, Siggaard & Veliyev 2023；[55] Audrino & Chassot 2024；[57] Zhang 等 2024（本文 [T2]）；[65] Gu, Kelly & Xiu 2020；[66] Kelly, Malamud & Zhou 2024；[67] Nagel 2025。补表 [S22] Andersen 等 2025（日内波动曲线形状的在线变点检测）；[S42] Bennedsen 等 2026（rough HAR）；[S43] Brini 2026；[S73] Henzi & Ziegel 2022；[S74] Choe & Ramdas 2024；[S75] Arnold 等（序贯模型置信集）；[S84] Berrisch & Ziel 2023（CRPS learning）。机构表 [I4] AQR 2017；[I15] Dimensional 2026。

### 未能核实（未作为证据使用）

- Kaggle Ubiquant 第一名「MLP 候选因 CV 不稳定被弃用」：只见于搜索摘要，正文未读取 [T39]。
- Kaggle Jane Street 2024–25 第一名、Optiver Trading at the Close（2023）第一名的方案：Kaggle 页面需要 JS 渲染，二手来源也不可靠。
- nyanp 的 Optiver 方案「近邻特征用到了未来窗口」：只见于搜索摘要。
- 路透社关于幻方规模、2023 年转向 AI、「DeepSeek 之后同业纷纷走 AI 路线」的报道：原文和转载页均为 403 或人机验证。
- 幻方 2021-12 致投资者说明的原文和具体回撤数值；萤火一号卡数（500 还是 1100）。
- 华泰《人工智能 93》（2025-08，中证 1000 增强年化超额约 19.92%）：只见于搜索摘要。
- TFT 期刊版卷期与 DOI；TFT 文中的实体数（正文 31、参数表 41）。
- Souto & Moradi 2024 中 Transformer 对 HAR 的具体数值和样本期。
- 「Chronos 语料截至 2017」「金融占比最多 0.09%、Sundial 1.02%」两条说法：搜索摘要中出现，打开原文后没有找到，已丢弃。
- TTM、Chronos-Bolt、TimesFM 各检查点的预训练截止日，以及 CPU 推理时延的第三方实测。
- Momentum Transformer 逐行的 Sharpe 数值（PDF 表格抽取后列错位）；MASTER 的回看窗口与预测期的确切值。
- Sarkar & Vafa（2024，NBER）的前瞻偏差论文；ACM 综述「Time-Series Foundation Models in Finance」；J.P. Morgan AI Research 的 arXiv 2507.07296（只看过摘要）。
- 未发现公开论文（不等于不存在）：Two Sigma、G-Research、Citadel、Goldman Sachs、Man AHL 自家署名的金融时序 Transformer 研究；明汯、灵均、衍复、锐天的 Transformer 预测研究；国泰君安、中信、东方证券、招商的相关金工报告没有打开到原文。

---

统计：综合 3 份研究笔记；新引用 [T1]–[T42] 共 42 条（同行评审 5、预印本与工作论文 16、机构官方与模型卡 7、券商研报 4、竞赛资料二手 8、媒体二手 2）；沿用前表 6 条、补表 7 条、机构表 2 条；正文两张研究对照表共 27 行；「未能核实或未发现」13 项。
