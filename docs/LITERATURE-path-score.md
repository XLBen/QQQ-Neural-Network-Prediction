# 文献逐条检验 QQQ 15 分钟偏差分方案

`docs/PLAN-path-score.md` 的主骨架大多有文献支撑。下面这些设计都能找到奠基性文献或 2022–2026 年文献的直接支持：只评周五锚点预测，用分位数 CRPS 打分，按「和的比」算 0–100 偏差分，校准按剩余天数 h 拆开，隐变量 z 按揭晓时间递推，漂移锚定历史均值，噪声改为过滤历史模拟（FHS），波动头改用 QLIKE，网络保持 1–2 层，候选固定且保留集只打开一次。

需要修改的有七处：
1. 显著性检验要从 HAC 版 DM 换成 fixed-b / fixed-m 小样本版本，并先检查损失差的持续性。
2. 周高低点这类路径结构要用 CRPS 正式打分，不能只看是否命中。
3. 「超过 100 只有两种来源」这句话不成立，理想扇面 O 也不是硬上限。
4. 按 h 拆开的 ACI 宜改用自动调步长（DtACI / AgACI）。
5. p_up 进入漂移公式前要先做样本外重校准。
6. K2 应同时把波动标签换成「5 分钟 RV + 隔夜跳空」。
7. 新输入方面，航运和做空比例作为周度方向输入基本被文献否定；加密与成交额只适合作为波动 / 大跌头的输入。

反证要正面对待，共五条：
- 神经网络胜过 HAR 的证据是混合的，Audrino & Chassot 和 Kilic 都给出相反结果。
- 「复杂度美德」受到 Nagel 质疑。
- 能量分数对相关结构不敏感的共识，Ziel & Berk 有不同意见。
- 5 分钟 RV 在部分个股上已被 Bowers & Heaton 的抗噪估计量超过。
- 金融「复制危机」有 Jensen–Kelly–Pedersen 的反驳。

总的来看，文献预期本项目的进步主要来自波动而不是方向，幅度偏小。这与方案「现实预期 50–60」吻合，但目标 70 分找不到文献依据。

**阅读说明。** 每条结论分三档：「支持」「需修改」「否定」。证据编号 [n] 对应文末参考文献。标「推断」的是研究笔记或本报告自己的推理，标「本项目自算」的是笔记里的模拟或算术，二者都不是文献结论。

**项目事实更正。** 本项目周五收盘后的预测覆盖下一整周，所以**周五 = h=5**，周一 = h=4，周四 = h=1。80% 名义区间的实测覆盖率是：周五（h=5）锚点预测 **74%**，周一（h=4）**84%**。研究笔记里「周一是 h=5」的写法有误，下文已一律按本项目定义改正。

**编号说明。** 「分布与波动」主题沿用提问中的 K1 / K2 / K3 记法。PLAN 现稿的 K3 其实是「新指标组」，K4 / K5 是分组子网，「CRPS 训练的分布头」并不在现有 6 个候选里（见 3.5）。

## 逐条裁决一览

| 方案条目 | 结论 | 主要依据 | 要改的位置 |
|---|---|---|---|
| 0.1 逐点 CRPS 平均作主评分 | 需修改 | [1][2][3]；反证 [5] | 0.4 护栏：周高低点、区间改成 CRPS 评分，再加按交易日分桶的 CRPS |
| 0.5 21 分位数近似 CRPS | 支持（附条件） | [7][9][10] | `test_pathscore.py` 的容差；外侧分位数单列 |
| 0.3 「和的比」偏差分 | 支持（附条件） | [12][13] | 改写「超过 100 只有两种来源」；跨时期比较要加注 |
| 0.3 DM（HAC） | 需修改 | [15][16][17] | 改用 fixed-b / fixed-m，并先查持续性 |
| B2 理想扇面用 5 分钟 RV + 跳空 | 支持（附条件） | [19][21]；反证 [20] | 预先登记合成方式，另做稳健性检验 |
| A3 校准按 h 拆开 | 支持 | [25][27][28] | 每个 h 一个 ACI 状态，自动调步长 |
| A1 / A2 揭晓时间 | 支持 | [33][44][25] | 加 `reveal_date` 字段；回测与实盘用同一个队列 |
| 标签平滑与 p_up 用法 | 需修改 | [38][39][40][41] | K1 加入样本外重校准，并截断极端值 |
| K1 漂移锚定 | 支持 | [45][46][47] | 收缩系数要预先固定，或在训练窗内估计 |
| K1 FHS 噪声 | 支持（需修改） | [50][51][52] | 用同一个波动预测去标准化；用评分而不是破位次数来评价 |
| K2 QLIKE | 支持 | [13][54][55] | 预先固定各头的损失权重 |
| K2 5 分钟 RV 标签 / HAR 混合 | 支持（需修改） | [56][49][57]；反证 [55][58] | 把标签换成 RV + 跳空；HAR 权重不上调 |
| 分布头（提问中的 K3） | 原则上支持，本轮不加 | [59][60][63][64] | 下一轮候选；若本轮加入，须替换一个现有候选 |
| K4 / K5 分组子网 | 中性 | [65]；争议 [66][67][68] | 保持 ≤2 层，按组做归因 |
| 多任务独立塔 | 需修改 | [71][72][73][74] | 先调损失权重，独立塔只做诊断 |
| 种子方差 | 支持集成，报告需修改 | [75][76][78] | 冠军必须领先超过种子带 |
| 归因 / 闸门 | 需修改 | [80][81][83] | 按特征组做「去掉再重训」 |
| 早停 | 需修改（无直接证据） | [84][85] | 预先登记停止规则 |
| 12 ETF 合并训练 | 支持（附条件） | [86][87][57] | 只在 QQQ 上评分，按周聚类 |
| C0 技术指标 | 支持现做法（需修改） | [88][89] | 参数固定，同时在波动 / 大跌头上评价 |
| C0 做空比例 | 作周度方向输入：否定 | [92][93][94][95] | 移出候选，或只作慢变量 |
| C0 加密 | 需修改 | [96][97] | 只用 BTC 波动，并分段报告 |
| C0 航运 | 否定 | [98] | 移出候选 |
| 成交额 | 需修改 | [88][99] | 只作波动的 HAR-X 项 |
| C 阶段流程 | 支持（需修改） | [100][101][104][106][107] | 统计已做过的试验次数 N；写完整的预分析计划 |

## 主题 1 评分与检验：CRPS 骨架站得住，路径结构与检验要补强

### 1.1 逐点 CRPS 求和能否代表整条路径

**结论：需修改。**

**证据。**
- 对多个地点或多个时点的 CRPS 取平均仍是严格恰当的评分，但它分别评价每个边际分布，**看不出边际之间的相依结构错误** [2]。
- 能量分数（energy score）对相关结构的识别能力有限，维度一高辨别力还会下降。变差图分数（variogram score）专门针对相关结构，但对所有分量同幅度的偏差视而不见 [1][2]。
- 有一项实测把同一批错误分别交给几种评分去识别（下列数字是功效，1.0 表示总能识别）：
  - 相关结构被破坏时，能量分数和变差图分数的功效是 1.0，CRPS 只有 0.05；
  - 整体平移 0.05 时，CRPS 是 1.0，能量分数只有 0.19，变差图分数只有 0.05；
  - 在现实的样本量下，大多数评分识别不出相关结构错误 [3]。
- 在金融数据上做的模拟里，p = 0.5 的变差图分数整体最好 [4]。
- Pic 等人建议同时用几种互补的评分，并把单变量评分用在多变量结果的变换上，例如最大值或求和 [2]。
- **反证**：Ziel & Berk（预印本）发现能量分数识别各类错误（包括相关结构错误）的能力相当不错，与上面的结论相左 [5]。
- 综述把能量分数归为严格恰当，把变差图分数归为恰当但不严格 [6]。

**适用性与局限。** 这些证据来自天气和机器学习基准，维度和样本量与「约 130 个点 × 约 410 周」不同。推断：130 个点都是同一个 S0 出发的累计收益，相依性极强。两条扇面只要边际分布相同，不论路径动态是独立增量还是日内回复，逐点 CRPS 完全一样。

**对方案的影响。**
- 0.1 的主评分保持不变。
- 0.4 的「下周最高价、最低价是否落在 80% 范围」改成**用模拟路径算周最高价、最低价、振幅的 CRPS**。这是 [2] 说的「变换」路线：仍然恰当，算起来便宜，也好解释。
- 触及概率的 Brier 分数本身就是恰当评分，保留。
- 推断：0.1 的逐点平均会让方差最大的周四、周五点主导总分（Bolin & Wallin 的结论，经 [2] 转引，属二手）。建议在 B5 加「按交易日分桶的 CRPS」。
- 能量分数和变差图分数需要联合样本。`fan.json` 不存路径，所以这两项只能在回测的蒙特卡洛路径上算，只作研究指标。
- 按 [3] 的建议，B6 之前用本项目自己的维度和样本量做一次功效模拟。

### 1.2 用 21 个分位数近似 CRPS 是否够准

**结论：支持（附条件）。**

**证据。**
- 把分位数（pinball）损失对所有概率水平积分，正好等于 CRPS [7]。所以对一组水平取平均是合法的近似。
- [7] 还主张按水平分开画评分，区分尾部和中心。
- 采用 23 个分位数时，加权区间分数与 CRPS 只在极端上尾略有差别 [9]。
- 只用 9 个水平的估计量系统性偏高约 11–12%，增加样本也消不掉，而且在两模型分数接近时排错了一对的名次 [10]（预印本）。
- 有限集合会让经验 CRPS 产生偏差 [11]。
- 分位数加权的 CRPS 可以在保持恰当的前提下突出尾部 [8]。
- **本项目自算**（高斯预报配高斯结果，20,000 次抽样）：

| 分位数网格 | 相对精确 CRPS 的偏差 |
|---|---|
| 21 个水平，取 k/22 | 约 +4.3%（预报标准差为真值的 0.7–1.5 倍时都在 +4.2% 到 +4.4%） |
| 0.025–0.975 等距 21 个 | +0.4% 到 +0.5% |
| 0.05–0.95 的 19 个 | +4.6% 到 +4.8% |
| 99 个水平 | 约 +1.0% |

**适用性与局限。** 自算只覆盖高斯情形，**没有测试方案的实际网格**（0.01, 0.05, …, 0.95, 0.99，梯形权重），也没有测试肥尾和偏态。推断：偏差近似一个固定倍数，所以在「同网格的比值」里大体能抵消。但 M 带波动不确定性 s_res（尾部更厚），O 没有，二者的截断误差并不完全相同。

**对方案的影响。**
- 0.5「B、M、O 用同一网格」是正确做法，保留。
- `test_pathscore.py` 的「与正态解析解一致」**要设一个反映网格偏差的容差**（或者改测比值是否稳定），并用方案的实际网格实测一次偏差。
- 在成绩单里单独列出 τ = 0.01 / 0.99 的 pinball 损失，看大跌周的尾部是否偏薄。
- 不要拿分位数 CRPS 去和解析 CRPS 直接比 [10]。

### 1.3 以「无脑扇面—理想扇面」归一化的 0–100 技能分

**结论：支持（附条件）。**

**证据。**
- 技能分的一般形式是 (S_fcst − S_ref)/(S_opt − S_ref)，允许用「最优预报」作锚点 [12]。
- 但技能分一般**不是恰当评分**。只有 Brier 技能分在独立预报数趋于无穷时渐近恰当（Murphy 1973，经 [12] 转引）。
- 在不同的情形集合之间比较分数，会把内在可预测性和预报质量混在一起 [12]。
- 波动代理有噪声。除非损失函数属于特定的稳健类，否则代理噪声会扭曲排序 [13]。
- 没有找到以「知道已实现波动的理想预报」为上锚的已发表先例，这是本项目自创的构造。

**适用性与局限。** 推断：
- 在**同一组周**上比较各候选时，分母 Σ(B−O) 对所有候选相同，所以按偏差分排名等价于按 Σ CRPS_M 排名，「不恰当」的问题不影响 C2 选冠军。前提是各候选的评分周完全一致，缺 K 线的剔除规则也要一致。
- 但把挑选期分数和保留集分数相比，或者拿它去和 70 比，就会混入两个时期可预测性的差异 [12]。

**对方案的影响。**
- 0.3 用「和的比」是对的。
- 0.3「超过 100 只有两种来源」**要改写**。推断：还有两种来源。
  - 一是尾部形状：M 有 s_res 带来的厚尾，O 没有。
  - 二是 O 本身的代理噪声：每个隔夜跳空只有一个平方收益，跳空多的周噪声尤其大 [13]。
- 所以 O 不是硬上限，超过 100 的分数应照实报告，不要截断。
- C2「与 70 的差距照实登记」应加注：跨时期的分数不可直接比较。

### 1.4 Diebold–Mariano 检验在自相关损失差下的做法

**结论：需修改。**

**证据。**
- Harvey 等（2017，经 [15] 转引，二手）发现 fixed-m 方法在小样本下优于 HLN 修正 [14]。
- fixed-b（Bartlett 核，M = ⌊T^½⌋）和 fixed-m（Daniell 核，m = ⌊T^⅓⌋）在小样本下检验水平准确，功效接近按水平调整后的功效。例如 T = 128、M = 5 时，双侧 5% 临界值是 2.0766 而不是 1.96 [15]。
- 这套方法可推广到恰当密度评分 [16]。Lazarus 等的带宽规则 M = ⌊1.3 T^½⌋、m = ⌊0.2 T^⅔⌋（经 [16] 转引，二手）。
- **损失差强持续时，DM 的功效会塌掉，甚至错误拒绝原假设**；应先检查损失差的相依性 [17]。
- 有现成的 R 实现可以对照 [18]。
- 高频数据下 fixed-b 对检验水平有明显改善（Li & Patton，经 [15] 转引）[24]。

**适用性与局限。** 推断：模型扇面和常数波动扇面之间的损失差会继承波动聚集，持续性很可能不低。危机周（如 2020 年 3 月）会主导均值和方差。

**对方案的影响。**
- 0.3 和 C2 的「DM（HAC 标准误）」改为**同时报告 fixed-b 与 fixed-m**。本项目自算的带宽：

| 样本 | fixed-b M | fixed-m m | Lazarus 规则 M / m |
|---|---|---|---|
| 挑选期 T ≈ 410 | 20 | 7 | 26 / 11 |
| 保留集 T ≈ 150 | 12 | 5 | — |

- 检验前先画损失差的自相关图并做持续性检验，持续性极高时不报「显著」[17]。
- 推断：再加一版无量纲损失 CRPS_M,w / CRPS_B,w 的 DM 作为稳健性检验，看显著性是不是只来自少数高波动周。

### 1.5 理想扇面的真实波动：5 分钟 RV 与隔夜跳空

**结论：支持（附条件）。**

**证据。**
- 比较了 31 个资产上的 400 多种已实现测度，很难显著胜过 5 分钟 RV [19]。
- **反证**：在流动性最好的一批 NYSE 股票上，抗噪估计量对许多股票的 MSE 低于 5 分钟 RV [20]。
- 加入隔夜项的模型对全天波动的预测更好，忽略隔夜信息会低估风险 [21]。
- Hansen & Lunde 的方差加权合成见「未能核实」，其方法经 [21] 转述。
- 代理噪声会影响排序 [13]。

**适用性与局限。** [19][20] 比较的是日内开盘到收盘的估计量，对象是个股，不是 QQQ 这样的 ETF。没有找到 2022–2026 年关于 ETF 周度 RV 怎样处理周末跳空的研究。推断：QQQ 流动性极好，5 分钟级的微观结构噪声应该很小，所以 [20] 是做稳健性检验的理由，不是改换估计量的理由。

**对方案的影响。**
- B2 的「5 分钟收益平方和 + 每天开盘跳空平方」已经包含周一跳空，也就是从 S0（周五收盘）算起的周末跳空，与 [21] 一致。
- 推断：直接求和得到的是事后二次变差，适合「事后知道」的理想扇面；Hansen–Lunde 式加权的目标是期望方差，二者目标不同。应**在 C 阶段登记前固定一种**，另一种作为稳健性检验。
- 再用一个抗噪或子采样估计量复算一次 O [20]。

### 1.6 日内价格路径概率预测的评估先例

**结论：无直接先例。方案的「变换评分」路线可行。**

**证据。** 基于签名核（signature kernel）的路径评分可证明严格恰当，已用于汇率条件预测和限价簿生成 [22]。路径分布的恰当评分也有一般框架 [23]（均为预印本）。没有找到用「逐点 CRPS + 路径诊断」评价股指或 ETF 日内分位数扇面的金融文献。

**适用性与局限。** 签名核评分计算量大，仍在预印本阶段，在约 400 个评价样本下的功效没有研究过。

**对方案的影响。** 主指标维持 1.1 的变换路线。签名核评分留到 P5 以后作研究附加项，不进成绩单。

## 主题 2 校准与防泄漏：按 h 拆开、按揭晓时间更新，都有文献直接对应

### 2.1 多步预测的自适应共形：按 h 分开还是混在一起

**结论：支持 A3（小幅修改）。**

**证据。**
- Wang & Hyndman 给每个 h 各配一个状态，在 t 时刻只用已经揭晓的误差 err_{t|t−h} 更新 h 步状态 [25]（预印本）。
- 每个 h 的长期覆盖率下界是 1 − α − 2(c·g(T−h) + h)/(T−h)，**其中 h/(T−h) 是延迟的代价** [25]。
- 作者反对混合各个 h，理由是各 h 的评分分布不同；上下尾各按 α/2 分开跟踪 [25]。
- 实证结果：
  - 电力需求数据上各 h 覆盖约 89–91%，h=5 时为 94.8%；
  - 外出就餐支出数据上 h=1 为 88.9%、h=12 为 91.6%，而调好参的多步 ACI 在 h=12 只有 85.5% [25]。
- ACI 本身在任何数据生成过程下都能保证长期覆盖频率 [31]。
- DtACI 在线自动调步长，局部区间上的遗憾值很小，实证对象就包括**股市波动预测** [27]。
- AgACI 用专家聚合免去手调学习率 [28]。
- 共形 PID 的积分项加「评分预测器」可以吸收系统性误差，实证包括市场收益 [26]。
- Bellman 共形以优化宽度为目标 [29]，综述把时间序列的补救办法分成三类 [30]，CF-RNN 是静态的分步共形 [32]。

**适用性与局限。** 以上数据都不是金融收益，保证也都是时间平均的边际覆盖，不保证条件覆盖。推断：

- 混合的 ACI 只把**混合流**的平均覆盖拉回 α，所以周五（h=5）74% 与周一（h=4）84% 可以长期互相抵消。拆开后，这种抵消就没了。
- 拆开后每个 h 每年只有约 50 个点。本项目自算：覆盖率的二项标准误每年约 5.7 个百分点，410 周约 2.0 个百分点。
- 文献保证的只是「被校准那个量」的覆盖率。如果 ACI 仍按整周终点校准，15 分钟点的覆盖率没有保证。

**对方案的影响。**
- A3 改为每个 h 一个 ACI 状态，按**剩余交易日数**做键，这样节假日短周也能正确对应。
- 步长改用 DtACI 或 AgACI，二选一，并登记在 DECISIONS.md。
- 上下尾分开跟踪。
- C2 中的「15 分钟 80% 覆盖率在 75–85%」继续作为独立护栏单独监控。
- 按 VIX、FOMC 拆开的覆盖率（review.py）仍然必要。
- 共形 PID 的评分预测器可以复用 HAR 波动，作为可选升级，不是本轮必需。

### 2.2 重叠标签与「揭晓时间」泄漏

**结论：支持现有的 purge / embargo 与 A1、A2。**

**证据。**
- 一项覆盖 17 个领域的调查在 329 篇论文中发现了泄漏类错误；追踪页面现在记录了 41 项研究、30 个领域、648 篇论文，「时间泄漏」是一个固定类别 [33]。
- 在纯噪声上，打乱的 5 折得到 IC +0.32，连续的 5 折只有 +0.004；purged k-fold 只是「用距离付代价」，治不了非平稳 [34]（单作者预印本）。
- 5 日标签的相邻样本共享 4 天价格，embargo 至少要等于预测期 [35]（实务文档）。
- purge / embargo 的做法通常归于 López de Prado [36]，但这一归属在出版社页面上无法确认，属二手。

**适用性与局限。** [33] 不针对金融，也不给重叠标签的具体处方。它的价值在于把「用了未揭晓标签」定性为公认的泄漏类别。

**对方案的影响。**
- A1 的证据（改成严格因果后，波动改善量从 0.0866 降到 0.0027）就是典型的时间泄漏。
- A2 的「打乱揭晓日 ≥ t 的标签，输出不变」测试设计正确。
- 推断：
  - 每一行显式存 `reveal_date`。
  - B4 的回测热身必须用与实盘相同的揭晓队列，否则成绩单会高估实盘表现。
  - 每周 5 行共用一个揭晓日，覆盖率、Brier 等指标的置信区间应**按整周做块自助抽样**。

### 2.3 标签平滑与 p_up 的校准

**结论：需修改。**

**证据。**
- 标签平滑能改善大型多分类网络的原始校准 [37]。
- 训练时压制过度自信的模型更难再做事后校准 [38]。注意：[38] 的摘要没有点名标签平滑，「标签平滑在其研究之列」来自检索片段，未核实。
- **标签平滑会一致地损害「只在有把握时出手」的选择性分类**，logit 归一化能挽回大部分损失 [39]。
- 样本小时保序回归（isotonic）容易过拟合，beta 校准与 logistic 校准一样好拟合，而且更灵活 [40]。
- CORP 可靠性图比分箱图更稳定，还附带评分分解 [41]。
- 分箱 ECE 不连续，平滑 ECE 等指标更可取 [42]。
- 应该用恰当评分的变化来衡量重校准的效果 [43]。

**适用性与局限。** 以上全部来自大型多分类任务，没有一篇研究低信噪比的二元金融方向预测。推断（本项目自算）：平滑系数 ε = 0.05 时，交叉熵的最优输出是 (1−ε)p + ε/2，会把 p 向 0.5 收缩 5%。p = 0.55 时，输出约为 0.5475。

**对方案的影响。**
- K1 的漂移公式直接吃 Φ⁻¹(p_up)，所以 **C1 登记前要把「样本外重校准」写进 K1**：在每个 walk-forward 训练窗内，对 OOF 的 p_up 拟合 logistic 或 beta 校准（不用保序回归），并把 p_up 截断在 OOF 有支撑的范围内（推断）。
- 周五（h=5）和周四（h=1）的信噪比不同，可以考虑按 h 分参数，或把 h 作为协变量。
- 「有把握才出手」应该用回测比较去掉平滑和保留平滑 [39]。
- 成绩单上的 p_up、p_crash 以及 D3 的触及概率，都改用 CORP 图加 Brier 分解来展示。

### 2.4 延迟反馈下的递推状态更新

**结论：支持 A1。**

**证据。**
- 在延迟反馈下，遗憾值在对抗情形中按倍数增加，在随机情形中按加数增加。可以用黑箱归约把任何无延迟学习器改成延迟版本，而不用改基学习器本身 [44]。
- [25] 的 err_{t|t−h} 方案就是这一原则在多步共形上的应用。
- [27][28] 的分析都是一步揭晓。配上「揭晓时才喂入」的队列，二者照样可用。

**适用性与局限。** 没有找到与本项目隐变量 z 形式相同的文献，这里的建议依据的是一般性的延迟反馈原则。

**对方案的影响。**
- A1「z 只用整周行递推，各个剩余天数共用一个 z」与文献原则一致。
- 推断：同一周的 5 行在同一时刻揭晓，逐行递推的结果会依赖顺序。应**每周更新一次**：每个 h 各一次，或用该周的平均残差更新一次。
- 修正后，z 的表面收益缩小是预期之内的诚实结果。

## 主题 3 分布与波动：锚定漂移和 QLIKE 有力支持，NN 胜 HAR 证据分裂

### 3.1 K1 漂移锚定历史均值

**结论：支持。**

**证据。**
- 用截至 2021 年底的数据重测 2008 年后提出的 29 个预测变量：超过三分之一连样本内显著性都丢了，剩下的约一半样本外表现差 [45]（仅核实摘要）。
- 给系数和预测值加符号约束（不允许负的预期溢价）后，许多回归能胜过历史均值 [46]。
- 组合预测能稳定胜过历史均值，部分原因是组合本身起到了向均值收缩的作用 [47]。
- 短期收益的信噪比极低，波动却大体可以预测 [49]。
- **反证**：分位数神经网络在全球股票上的均值、方差预测胜过标准模型 [48]（预印本）。但它是个股横截面，不能直接迁移到单一指数的周度漂移。

**适用性与局限。** 证据都是月度、季度、年度频率，没有核实到周度的研究。推断（本项目自算）：现行映射在周 σ ≈ 2.5%、p_up = 0.60 时给出约 0.63% / 周的漂移（年化约 33%），是长期周均值的数倍。

**对方案的影响。**
- K1 的公式 μ̄_h + κσ[Φ⁻¹(p_up) − Φ⁻¹(p̄)] 正是文献支持的「锚定 + 小幅偏离」形式，B 扇面用历史均值也是一个不弱的基准 [45]。需要改三处：
  1. **收缩系数要么在 C1 登记前固定数值，要么在每个训练窗内估计**，不能在 2016–2023 上搜出来再报告。推断：它与 ACI 的 κ 同名，建议改名为 λ。
  2. 可选：仿照 [46] 加一个下限，例如漂移 ≥ 0。
  3. 推断：Φ⁻¹ 映射移动的其实是中位数。FHS 噪声要先去均值，使均值等于 μ̄_h。方案减去 Φ⁻¹(p̄) 已经部分避免了「偏度被算两次」的问题。

### 3.2 K1 的 FHS 噪声

**结论：支持（需修改）。**

**证据。**
- FHS 起源于 GARCH 过滤后对残差重抽样 [50]。
- FHS 分两步：先去波动，再按当前波动还原。过滤会改变序列的偏度、峰度和自相关；FHS 顺周期性强，校准（如衰减系数）需要持续监控 [51]。
- 2025 年的预印本在 10 日不重叠窗口（2008 年 12 月至 2023 年 9 月）上发现：对**股指**，普通 GARCH-FHS 很有竞争力（进入模型置信集 11 次），与分位数 FHS 没有显著差别；对个股，用已实现测度做过滤更好 [52]。
- 一份 8 页的课程项目报告发现 GARCH-FHS 的破位率与名义值一致 [53]，分量很轻。

**适用性与局限。** 没有找到评价周度股指完整分布的同行评审 FHS 研究，[52][53] 都是预印本，也没有用神经网络波动做过滤的证据。

**对方案的影响。** 「历史标准化周收益自助抽样」需要改三处：
1. 用**扇面实际使用的同一个波动预测**（样本外的 MLP / HAR 混合波动）去标准化，让噪声与波动头协调一致 [51][52]。
2. 推断：只有约 570 个周残差，尾部抽样有限，可以考虑按连续交易日成块重抽日残差。12 个 ETF 合并的残差会混入不同的偏度，宜只用 QQQ 或权益类子集。
3. 用 CRPS、PIT、−3% 阈值评分来评价噪声模型，不要只看破位次数。

推断：FHS 和 ACI 都会在冲击后加宽扇面，要检查二者是否重复加宽。

### 3.3 K2 波动头改 QLIKE

**结论：支持（强）。**

**证据。**
- 当波动代理有噪声但条件无偏时，只有一族特定的损失能正确排序波动预测。在其中的齐次子族里，MSE 对应 b = 0，QLIKE 对应 b = −2 [13]。
- **对数波动的 MSE（本项目现行的损失）和标准差的 MSE 都不稳健**，会选出有偏的预测；代理越精确（例如 5 分钟 RV），扭曲越小 [13]。
- 用 QLIKE 训练能「显著稳定」神经波动模型的优化 [54]（预印本）。
- WLS 估计的 HAR 是表现最好的 HAR 变体 [55]。

**适用性与局限。** [13] 讲的是评价和排序。没有找到同行评审研究在同一数据上比较 QLIKE 训练与对数 MSE 训练并给出幅度。推断：现行标签是 1–5 个日收益平方和开方，对数 MSE 的 Jensen 偏差会随 h 系统变化，h=1（周四收盘的预测）最严重。

**对方案的影响。**
- K2 的「神经网络波动头改 QLIKE」获得支持；「HAR 仍做对数回归，并按 h 做 Duan 涂抹修正」与「对数 HAR 加偏差修正」的建议一致。WLS HAR 是可选的替代 [55]。
- 推断：50/50 的混合权重如果要改成用 QLIKE 在 OOF 上估计，必须在登记前写清楚。
- 另见 4.2：换损失会改变三个头之间的相对权重。

### 3.4 K2 的 5 分钟 RV 标签，以及 NN 与 HAR 之争

**结论：标签改换「支持（需修改）」；保留 HAR 混合「支持」，不上调 NN 权重。**

**证据。**
- 日收益平方是极嘈杂的尺子，高频已实现波动好得多 [56]；[13] 也指出代理越精确，扭曲越小。
- 正方：
  - 工作论文版显示，在 12 个预测变量、1 日预测期下，NN 比 HAR 的 MSE 低约 11.5%（随机森林低 9.4%，弹性网低 9.0%），但在最高 RV 十分位只低 7.4%；**换到对数空间后各模型「几乎相同」** [49]。
  - 合并 S&P 500 成分股并利用日内共性时，NN 占优 [57]。
- **反证**：
  - Audrino & Chassot 用 1,445 只股票（2016–2020 训练，2022 至 2023 年 11 月测试）比较：在 630 天滚动窗口上每天重估的 WLS HAR 很难被打败，均值 MSE 0.432 对 NN 的 0.559，NN 约差 29%；他们认为早先 ML「胜出」用的是设定不当的 HAR 基准 [55]（预印本）。
  - Kilic 发现带体制切换的 HAR（THAR、STHAR）一致胜过 ML，ML 没有一致优势 [58]（工作论文）。

**适用性与局限。** 这些研究都是日频个股面板，样本量比本项目（约 570 周 × 12 个 ETF）大几个数量级。推断：本项目用对数波动、周度预测期，NN 的预期优势很小，甚至为负。

**对方案的影响。**
- PLAN 现稿的 K2 没有换标签。建议在 C1 登记前把 **K2 的标签改为「5 分钟 RV + 每日隔夜跳空」，口径与 B2 的理想扇面完全一致**。推断：这样训练目标正好对上偏差分的分母。
- RV 从 2016 年才有，2016 年前沿用日收益标签。在 QLIKE 下，两种标签对方差都无偏。
- 50/50 混合不上调 NN 权重；HAR 至少每周滚动重估。
- THAR / STHAR 是便宜的挑战者，但不在 6 个候选里，留到下一轮。

### 3.5 CRPS 训练的分布头（提问中的 K3）

**结论：原则上支持；本轮需修改，即不加入或替换一个候选。**

**证据。**
- 用解析高斯 CRPS 训练的网络在 537 个站点上的 CRPS 是 0.78–0.82，最强基准是 0.80–0.85，原始集合预报是 1.16；即比最强基准只好约 2.5–3%，而训练样本有 18 万到 160 万 [59]。
- 高斯响应下最大似然的尾部偏薄；换成 Student-t 后，最小 CRPS 与最大似然的结果几乎一样，最大似然略有效率优势 [60]。
- scoringRules 提供 t 分布、两段正态等的解析 CRPS [61]。
- engression 用能量分数训练生成式回归，其外推优势依赖特定的噪声假设 [62]。
- 电价上 Johnson SU 分布头显著胜过基准 [63]。注：「>7%」这个数字来自检索记录里的摘要文本。
- 六个股指上，LSTM 配偏态 t 在多数指标上最好，但与 GARCH 相比只是有竞争力，不明显更好 [64]（预印本）。

**适用性与局限。** 金融证据薄，而且多是预印本，也没有周度股指上用 CRPS 训练的研究。推断：在数据丰富的天气场景下 CRPS 才改进约 3%，周度股票收益的增益很可能更小。分布头的主要价值在于让 P(up)、P(<−3%)、σ 在构造上自洽。

**对方案的影响。**
- C1 固定 6 个候选，加分布头就会变成第 7 个。推断：建议放到下一轮；如果一定要本轮做，可以替换信息量最低的 K5（它只是 K3 与 K4 的组合）。
- 设计要点：
  - 位置参数 = μ̄ 加一个受权重衰减约束的小偏离；
  - 尺度参数来自波动头；
  - 形状参数全局共享，或直接取自 FHS 残差，必须能表达负偏；
  - 另外保留 −3% 大跌事件的 Brier 分数。

## 主题 4 深度学习方法论：小而浅、先调权重、报告种子带

### 4.1 深网络还是浅网络，以及 K4 / K5 分组子网

**结论：支持浅网络；分组子网「中性」。**

**证据。**
- 在大型个股面板上：
  - NN1（32）样本外 R² 为 0.33%，NN3 达到峰值 0.40%，4–5 层没有进一步改进，论文明言「浅学习胜过深学习」；
  - 本项目的 32→16 主干正是其中的 NN2 [65]。
- 「复杂度美德」认为参数多于样本的模型更能揭示收益可预测性 [66]。
- **反证**：Nagel 指出，这类随机特征岭回归在短窗口里实际上变成了「按近期程度加权的动量」，又因为相似度随波动上升而下降，最终成为**按波动择时的动量**；把数据换成反转之后，它照样构造出同一策略并失败 [67]（工作论文）。
- 原作者回应说这些质疑「关系不大」，并提出「集成复杂度美德」[68]（工作论文）。争论没有定论。

**适用性与局限。** 推断：[65] 的样本比约 570 个周度指数观测大几个数量级，所以这里支持加深的理由更弱。[66] 用的是岭回归，不是带早停的 MLP。

**对方案的影响。**
- K4 是 5 个单层子网，每个 4–8 个神经元，深度相同，再接一个 16 个神经元的共享层，总深度仍是 2 层，符合 CLAUDE.md 的复杂度预算。方案已经放弃「不同深度注入」的想法，这一点与文献一致。
- 文献既不支持也不反对按特征分组，所以 K4 只能凭 OOF 证据说话。
- 推断：借用 Nagel 的诊断，把 P(up) 对「近期收益 × 波动」回归。如果解释力很高，就要拿一个 2 参数规则作为对照基准。

### 4.2 多任务：负迁移与独立塔

**结论：需修改（先调损失权重）。**

**证据。**
- PCGrad 通过投影来缓解梯度冲突 [69]。MMoE 在任务关联较弱时更好 [70]（仅核实摘要）。
- 但 2022–2023 年的三项研究一致发现：**简单加权求和加标准正则化，与专门的多任务优化器打平甚至更好** [71][72][73]。
- 按实证结果分组的任务网络，胜过单一大网和完全分开的小网 [74]。

**适用性与局限。** 没有找到金融方向 / 波动 / 尾部三头之间负迁移的研究。推断：方向的 AUC 只有 0.504，独立的方向塔造不出信号，只能隔离噪声。

**对方案的影响。**
- 推断：K2 把波动损失从对数 MSE 换成 QLIKE，会**同时改变共享主干里三个头的相对权重**，「损失稳健性」和「任务重新加权」的效果混在了一起。登记 K2 时应固定各头损失的归一化方式，例如除以 K0 在挑选期的基准损失。
- 独立方向塔不进 C1，可以作为阶段 B 的诊断，但要计入试验次数 N（见 5.6）。

### 4.3 欠定性、种子方差与预测多重性

**结论：支持集成；报告方式需修改。**

**证据。**
- 流水线经常产出多个验证分数相当、但在分布外行为迥异的模型 [75]。
- 应该度量并报告多重性 [76]。
- 模型间方差是被低估的误差来源，在预测随意时弃权的集成可以缓解 [77]。
- 小集成就能缓解或消除多重性；靠加容量只能通过提高准确率间接起作用 [78]（预印本）。
- 一份综述梳理了随意性的来源 [79]（预印本）。

**适用性与局限。** 证据来自医疗、公平性等领域。项目数据：单个种子的逐行标准差为 0.022，时间序列上的标准差为 0.027。推断（本项目自算）：5 个种子的均值约含 0.010 的种子噪声，约占 P(up) 方差的 13%（假设各种子误差独立）。

**对方案的影响。**
- 推断：C2「冠军 = 偏差分最高者」应该**用另一组种子重跑 K0 和冠军，量出偏差分的种子带**，并要求冠军的领先幅度超过这条带。
- D3 显示 p_up 时附上种子极差；各种子在 0.5 两侧意见不一时，算作「不出手」。

### 4.4 相关特征下的归因与 L1 闸门的稳定性

**结论：需修改。**

**证据。**
- 特征相关时，置换重要性会迫使模型在数据稀疏区域外推，夸大相关特征的重要性；应改用「去掉再重训」[80]。
- 假设特征独立的 SHAP 可能「非常错」，可以改为按组合并 Shapley 值 [81]（仅核实摘要）。
- 不同的重要性方法回答的是不同的问题 [82]。
- Lasso 通常只在相关代理中随机选一个，稳定性选择甚至可能一个都不选 [83]（预印本）。

**适用性与局限。** 没有找到金融 MLP 在相关技术指标下的归因研究。

**对方案的影响。**
- 模型卡上「波动类占 36–54%」这样的区间本身就说明归因不稳定，只宜表述为组级结论。
- 推断：C0「只加与已有特征相关 < 0.7 的」与 [83] 一致。
- K4 的分组子网天然适合按组「去掉再重训」。
- 闸门的存活应按特征组、跨种子和跨折统计频率。

### 4.5 小而嘈杂验证集上的早停

**结论：需修改（无直接证据）。**

**证据。**
- 重叠的被解释变量会造成误差自相关，聚合后可以等价为不重叠的回归 [84]。
- 用含噪验证集监控也能做到近似最优的早停 [85]（预印本，i.i.d. 分类，适用性有限）。

**适用性与局限。** 没有找到金融深度学习里验证集大小或标签重叠如何影响早停的研究。推断：104 周验证窗大约只相当于 104 个独立点，方向头的验证曲线几乎全是噪声。

**对方案的影响。** 推断：
- K2 换成 QLIKE 后，早停指标的量纲也变了。**停止规则要在登记里写死**，例如只看波动加大跌的损失和，或者用 OOF 固定训练轮数。
- 比较配置时，用周度聚合的不确定性。

### 4.6 12 个 ETF 合并训练

**结论：支持（附条件）。**

**证据。**
- 全局模型不需要序列彼此相似；它的复杂度不随序列数增长 [86]。
- 合并训练的收益取决于序列间关联、数据量和模式复杂度 [87]。
- 利用跨股票共性能提升波动预测 [57]。

**适用性与局限。** [87] 用的是独立的模拟序列，没有研究同日冲击高度相关的情形。推断：12 个 ETF 带来的有效独立观测远少于 12 倍，合并主要帮助波动和大跌头，对方向帮助不大。

**对方案的影响。** 偏差分只在 QQQ 上计算，与此一致。FHS 残差池宜只用 QQQ 或权益类子集（见 3.2）。不确定性要按周聚类。

## 主题 5 新输入与研究流程：多数候选只配波动头，流程要计入已用掉的试验

### 5.1 技术指标（EMA、RSI、MACD、ROC、ADX）

**结论：支持 C0 的相关性过滤；需修改。**

**证据。**
- Neely 等人用月度数据（1950–2011，样本外 1966–2011）测试了 14 个指标，全部是均线交叉、9 / 12 个月动量或 OBV 信号：
  - 单个信号的样本内 R² 最高 1.03%；
  - 技术、宏观、全部主成分的 R² 分别为 0.84%、1.18%、2.02%，二者互补；
  - 作者特意使用月度数据，周度和日度留作「后续研究」[88]。
- 技术信号只在低不确定性体制下有效 [89]（仅核实摘要）。
- 2024–2025 年「ML + 价格图形」的强结果都是个股横截面 [90][91]。
- 时间序列预测变量普遍衰减 [45]。

**适用性与局限。** 推断：ROC 就是动量，MACD 是平滑后的均线交叉，与现有特征高度共线；只有 RSI 和 ADX 带来些许不同的信息。本项目自算：410 周的方向命中率标准误约 2.5 个百分点，约 150 个保留周约 4 个百分点。

**对方案的影响。**
- C0「只保留相关 < 0.7 的，预计 ADX 能留下」与文献一致。
- ADX 的参数要预先固定，不做回看窗口搜索。推断：ADX 更像波动 / 体制输入，应同时在波动和大跌头上评价。
- 可以用 VIX 做门控来检验 [89] 的体制依赖。

### 5.2 汇总做空比例

**结论：作为周度方向输入，否定；若保留，需修改。**

**证据。**
- 做空比例对年度收益的样本内 / 样本外 R² 分别为 12.89% 和 13.24% [92]（仅核实摘要）。
- 做空效率指标的月度样本内 R² 为 1.64%，12 个月为 8.49%，月度样本外 R² 约 0.99–1.67%；衰退期月度 R² 为 3.37%，正常期为 0.78%。该研究**只用截至当月的数据做去趋势**，以保证实时性 [93]。
- 32 个国家中有 24 个可预测，在下行期更强 [94]（仅核实摘要）。
- FINRA 数据：每月两次，于结算日后第 7 个营业日公布，**更正会覆盖旧值**，交互界面只保留滚动 5 年 [95]。

**适用性与局限。** 文献的预测期是月到年，主要力量在 6–12 个月；用纳斯达克 100 成分股做的代理变量与文献中的全市场指数不是同一个变量。推断：周度 R² 只是月度值的一小部分，约 410 周难以检出。

**对方案的影响。**
- 建议**移出 K3**。
- 如果保留，C0 要确认三件事：按公布日对齐（结算日 + 7 个营业日，比方案写的「约 2 周」更具体）；能否拿到时点一致（point-in-time）的历史；去趋势是否仿照 [93] 只用过去数据。
- 只作为大跌 / 波动头的慢变量来评价。

### 5.3 加密资产

**结论：需修改（对方向基本不纳入）。**

**证据。**
- 疫情后，比特币对股市波动的溢出上升约 12–16 个百分点，可解释股票价格波动变动的 14–18%、收益变动的 8–10% [96]（政策简报）。
- 加密资产在多数时期是溢出的输出方，压力期方向会反转，并且随时间变化 [97]（工作论文）。

**适用性与局限。** 「溢出」指 VAR 预测误差方差分解中的占比，主要反映同期共振，不是周度样本外预测。推断：这一关系 2020 年前很弱、之后很强，挑选期 2016–2023 跨越了这次体制断点。

**对方案的影响。**
- C0「沿用现有 crypto 组，不用现货 ETF」与文献一致。
- 推断：优先把 **BTC 已实现波动**（对齐到美东 16:00）作为波动 / 大跌头的输入，而不是用 BTC 收益做方向输入。
- 评价时预先规定分开报告 2016–2019 和 2020–2023 两段。

### 5.4 航运指数

**结论：否定。**

**证据。** 唯一较知名的证据是：BDI 的 3 个月增长率对 1985–2010 年（305 个月）的月度和季度股指收益有预测力，到 6 个月时消失；作者承认滞后期的选择可能存在数据窥探 [98]（工作论文，二手转述）。没有核实到 2022–2026 年集装箱或油轮指数预测美股的研究。

**适用性与局限。** 证据是月度频率，只涉及干散货，而且早于 2011 年，与纳斯达克科技股的周度收益缺少经济渠道。

**对方案的影响。** C0 打算用「油轮、干散货公司股票篮子」做替代，这在文献里**没有任何依据**：它是航运公司的股价，不是运价。建议从候选中移出。

### 5.5 成交额

**结论：需修改。**

**证据。** 成交量在 [88] 里只以 OBV 趋势信号的形式出现。在中国市场，把成交量分解后加入 HAR-RV，能显著改善样本外 RV 预测 [99]（仅核实摘要）。

**适用性与局限。** 没有核实到美国指数层面的近期证据。推断：美元成交额会被价格水平和 ETF 规模增长主导，必须相对自身过去的滚动均值去趋势。

**对方案的影响。** PLAN 的 K3 里没有成交额，项目也已经有量价组。若要加入，只作为异常对数成交额的 HAR-X 项进入波动头，并且要证明它相对现有量价组有增量价值。

### 5.6 回测过拟合、保留集与预先登记

**结论：支持 C 阶段的框架；需修改。**

**证据。**
- 留出集对投资回测常常不可靠，可以用组合对称交叉验证（CSCV）估计回测过拟合概率（PBO）[100]。
- **试验越多，零假设下的期望最大值就越高**：5 年日度数据上夏普 2.5，做 1 次试验时显著，做到 89 次独立试验后置信度就跌到 0.95 以下 [101]。
- 新因子的 t 值应大于 3.0 [102]。
- 452 个异象中，65% 达不到 |t| ≥ 1.96，82% 达不到 2.78 [103]。
- **反证**：Jensen–Kelly–Pedersen 的贝叶斯模型发现大多数因子可以复制，它们归为 13 个主题，在 93 个国家的样本外依然有效 [104]。但这是横截面因子，单一指数时间序列的更近类比是 [45]，结论悲观。
- 164 个团队分析同一份数据，「非标准误差」相当大 [105]。
- 根据前面结果自适应地重复使用留出集会使其失效 [106]。
- 预先登记本身没有减少 p-hacking，**完整的预分析计划**才有效 [107]（工作论文）。

**适用性与局限。** 没有找到把 PBO 或通缩夏普用于 CRPS 这类概率评分的研究，下面的移植属推断。

**对方案的影响。**
- C2「只打开一次、只比冠军与 K0」与 [106] 一致。
- 推断，需要补四项：
  1. 统计 2016–2023 上已经评估过的配置数 N（来源：experiments.csv、dir_search.json、mining 候选），按「N 次零假设试验的期望最大值」设门槛 [101]。
  2. 在 6 个候选上按周分块跑 CSCV，估计 PBO [100]。
  3. 预分析计划要写到能直接执行：公式、滞后对齐、种子、停止规则、平局处理、缺失数据处理 [107][105]。
  4. 采用条件 1 只比较点估计，约 150 周下冠军与 K0 的差异可能只是噪声。要么加一项冠军对 K0 的 fixed-smoothing DM，要么在登记里写明「不显著也采用」的理由。保留集结果为零时，应解读为「未证明」。

## 结论

文献给这份方案的最大修正不在模型上，而在度量上。偏差分的 0–100 刻度依赖一个带噪声的理想扇面，它的显著性检验面对的是继承了波动聚集的损失差，而挑选期已经被用过四次。在这三重噪声下，「冠军略高于 K0」几乎没有信息量。所以最值得先做的是阶段 B：把 fixed-smoothing DM、种子带和已用试验次数 N 的门槛一并量出来。这些数字会直接决定阶段 C 能不能检出任何候选的真实改进。

文献对改进来源的判断相当一致：可学的信号在波动，不在方向。QLIKE、RV 标签、FHS、按 h 校准都在改进「宽度是否对」，而做空比例、航运、加密收益这类方向输入基本被否定或降级为波动输入。这意味着偏差分的天花板主要由波动预测质量决定，NN 相对 HAR 的增益在同类研究里从「约 10%」到「差 29%」不等。把 70 分当作需要证据的假设，而不是目标，才与这批文献相称。

## 参考文献

[1] Scheuerer, M., & Hamill, T. M. (2015). Variogram-Based Proper Scoring Rules for Probabilistic Forecasts of Multivariate Quantities. *Monthly Weather Review*, 143(4), 1321–1334. DOI 10.1175/MWR-D-14-00269.1. https://repository.library.noaa.gov/view/noaa/22327 （仅核实摘要/库记录）

[2] Pic, R., Dombry, C., Naveau, P., & Taillardat, M. (2025). Proper scoring rules for multivariate probabilistic forecasts based on aggregation and transformation. *Advances in Statistical Climatology, Meteorology and Oceanography*, 11, 23–58. DOI 10.5194/ascmo-11-23-2025. https://ascmo.copernicus.org/articles/11/23/2025/

[3] Marcotte, É., Zantedeschi, V., Drouin, A., & Chapados, N. (2023). Regions of Reliability in the Evaluation of Multivariate Probabilistic Forecasts. ICML 2023. https://arxiv.org/abs/2304.09836

[4] Alexander, C., Coulon, M., Han, Y., & Meng, X. (2021). Evaluating the Discrimination Ability of Proper Multivariate Scoring Rules. 预印本，arXiv 2101.12693. https://arxiv.org/abs/2101.12693 （仅核实摘要）

[5] Ziel, F., & Berk, K. (2019). Multivariate Forecasting Evaluation: On Sensitive and Strictly Proper Scoring Rules. 预印本，arXiv 1910.07325. https://arxiv.org/abs/1910.07325 （仅核实摘要）

[6] Waghmare, K., & Ziegel, J. (2025). Proper scoring rules for estimation and forecast evaluation. 预印本，arXiv 2504.01781. https://arxiv.org/html/2504.01781v3

[7] Laio, F., & Tamea, S. (2007). Verification tools for probabilistic forecasts of continuous hydrological variables. *Hydrology and Earth System Sciences*, 11, 1267–1277. DOI 10.5194/hess-11-1267-2007. https://hess.copernicus.org/articles/11/1267/2007/

[8] Gneiting, T., & Ranjan, R. (2011). Comparing Density Forecasts Using Threshold- and Quantile-Weighted Scoring Rules. *Journal of Business & Economic Statistics*, 29(3), 411–422. DOI 10.1198/jbes.2010.08110. https://ideas.repec.org/a/taf/jnlbes/v29y2011i3p411-422.html （仅核实摘要）

[9] Bracher, J., Ray, E. L., Gneiting, T., & Reich, N. G. (2021). Evaluating epidemic forecasts in an interval format. *PLoS Computational Biology*, 17(2), e1008618. DOI 10.1371/journal.pcbi.1008618. https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1008618

[10] Adachi, M., Fujisawa, M., & Osborne, M. A. (2025). Fixing the Pitfalls of Probabilistic Time-Series Forecasting Evaluation by Kernel Quadrature. 预印本，arXiv 2503.06079. https://arxiv.org/abs/2503.06079

[11] Zamo, M., & Naveau, P. (2018). Estimation of the Continuous Ranked Probability Score with Limited Information and Applications to Ensemble Weather Forecasts. *Mathematical Geosciences*, 50, 209–234. DOI 10.1007/s11004-017-9709-7. https://link.springer.com/10.1007/s11004-017-9709-7 （仅核实摘要，取自检索结果；正文未读）

[12] Gneiting, T., & Raftery, A. E. (2007). Strictly Proper Scoring Rules, Prediction, and Estimation. *Journal of the American Statistical Association*, 102(477), 359–378. DOI 10.1198/016214506000001437. https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf （全文已读；卷期与 DOI 未在出版社页面核对）

[13] Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246–256. DOI 10.1016/j.jeconom.2010.03.034. https://econpapers.repec.org/RePEc:eee:econom:v:160:y:2011:i:1:p:246-256

[14] Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281–291. https://econpapers.repec.org/RePEc:eee:intfor:v:13:y:1997:i:2:p:281-291 （书目已核实；内容为二手，经 [15] 转引）

[15] Coroneo, L., & Iacone, F. (2020). Comparing predictive accuracy in small samples using fixed-smoothing asymptotics. *Journal of Applied Econometrics*, 35(4), 391–409. DOI 10.1002/jae.2756. https://eprints.whiterose.ac.uk/155897/15/jae.2756.pdf

[16] Coroneo, L., Iacone, F., & Profumo, F. (2022). Density forecast comparison in small samples. University of York Discussion Paper 22/03（工作论文，预印本）. https://www.york.ac.uk/media/economics/documents/discussionpapers/2022/2203.pdf

[17] Coroneo, L., & Iacone, F. (2025). Testing for equal predictive accuracy with strong dependence. *International Journal of Forecasting*, 41(3), 1073–1092. https://arxiv.org/abs/2409.12662 （仅核实摘要）

[18] Shin, M., & Schor, N. (2026). ForeComp: An R Package for Comparing Predictive Accuracy Using Fixed-Smoothing Asymptotics. 预印本，arXiv 2603.07458. https://arxiv.org/abs/2603.07458 （仅核实摘要）

[19] Liu, L. Y., Patton, A. J., & Sheppard, K. (2015). Does anything beat 5-minute RV? A comparison of realized measures across multiple asset classes. *Journal of Econometrics*, 187(1), 293–311. DOI 10.1016/j.jeconom.2015.02.008. https://econpapers.repec.org/RePEc:eee:econom:v:187:y:2015:i:1:p:293-311 （仅核实摘要）

[20] Bowers, C., & Heaton, C. (2025). Empirical Evaluation of Competing High-Frequency Estimators of Quadratic Variation. *Journal of Financial Econometrics*, 23(3), 351–416. DOI 10.1093/jjfinec/nbaf007. https://econpapers.repec.org/RePEc:oup:jfinec:v:23:y:2025:i:3:p:351-416. （仅核实摘要）

[21] Kim, D., Shin, M., & Wang, Y. (2023). Overnight GARCH-Itô Volatility Models. *Journal of Business & Economic Statistics*, 41(4), 1215–1227. DOI 10.1080/07350015.2022.2116027. https://par.nsf.gov/servlets/purl/10500403

[22] Issa, Z., Horvath, B., Lemercier, M., & Salvi, C. (2023). Non-adversarial training of Neural SDEs with signature kernel scores. 预印本，arXiv 2305.16274. https://arxiv.org/abs/2305.16274 （仅核实摘要）

[23] Bonnier, P., & Oberhauser, H. (2021). Proper Scoring Rules, Gradients, Divergences, and Entropies for Paths and Time Series. 预印本，arXiv 2111.06314. https://arxiv.org/abs/2111.06314 （仅核实摘要）

[24] Li, J., & Patton, A. J. (2018). Asymptotic inference about predictive accuracy using high frequency data. *Journal of Econometrics*, 203(2), 223–240. （二手，经 [15] 转引；原文未打开）

[25] Wang, X., & Hyndman, R. J. (2024; v3 2026). Online conformal inference for multi-step time series forecasting. 预印本，arXiv 2410.13115. https://arxiv.org/abs/2410.13115

[26] Angelopoulos, A. N., Candès, E. J., & Tibshirani, R. J. (2023). Conformal PID Control for Time Series Prediction. NeurIPS 2023. https://arxiv.org/abs/2307.16895 （仅核实摘要）

[27] Gibbs, I., & Candès, E. J. (2024). Conformal Inference for Online Prediction with Arbitrary Distribution Shifts. *Journal of Machine Learning Research*, 25(162), 1–36. https://www.jmlr.org/papers/v25/22-1218.html （仅核实摘要）

[28] Zaffran, M., Féron, O., Goude, Y., Josse, J., & Dieuleveut, A. (2022). Adaptive Conformal Predictions for Time Series. ICML 2022, PMLR 162, 25834–25866. https://proceedings.mlr.press/v162/zaffran22a.html （仅核实摘要）

[29] Yang, Z., Huang, Y. M., Candès, E., & Lei, L. (2024; v3 2026). Bellman Conformal Inference: Calibrating Prediction Intervals For Time Series. 预印本，arXiv 2402.05203. https://arxiv.org/abs/2402.05203 （仅核实摘要）

[30] Stocker, M., Małgorzewicz, W., Fontana, M., & Ben Taieb, S. (2025). A Gentle Introduction to Conformal Time Series Forecasting. 预印本，arXiv 2511.13608. https://arxiv.org/abs/2511.13608 （仅核实摘要）

[31] Gibbs, I., & Candès, E. (2021). Adaptive Conformal Inference Under Distribution Shift. NeurIPS 34. https://proceedings.neurips.cc/paper/2021/hash/0d441de75945e5acbc865406fc9a2559-Abstract.html （仅核实摘要）

[32] Stankeviciute, K., Alaa, A. M., & van der Schaar, M. (2021). Conformal Time-series Forecasting. NeurIPS 34. https://proceedings.neurips.cc/paper/2021/hash/312f1ba2a72318edaaa995a67835fad5-Abstract.html （仅核实摘要）

[33] Kapoor, S., & Narayanan, A. (2023). Leakage and the Reproducibility Crisis in ML-based Science. *Patterns*. DOI 10.1016/j.patter.2023.100804（2022 年预印本 arXiv 2207.07048）. https://arxiv.org/abs/2207.07048 ；追踪页 https://reproducible.cs.princeton.edu/ （仅核实摘要；期刊页 403）

[34] Li, J. (2026). The Impossible Trinity of Time-Series Validation: A Conservation Law among Training Sufficiency, Test Coverage, and Temporal Causality. 预印本，arXiv 2609.29530. https://arxiv.org/abs/2609.29530 （仅核实摘要；单作者，未经同行评审）

[35] temporalcv documentation. Financial Cross-Validation with PurgedKFold.（实务文档，非同行评审）https://temporalcv.readthedocs.io/en/stable/auto_examples/06_financial_cv.html

[36] López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley. ISBN 978-1-119-48208-6. https://www.wiley.com/en-us/Advances+in+Financial+Machine+Learning-p-9781119482086 （书目已核实；purge/embargo 的章节归属为二手）

[37] Müller, R., Kornblith, S., & Hinton, G. (2019). When Does Label Smoothing Help? NeurIPS 2019. https://arxiv.org/abs/1906.02629 （仅核实摘要）

[38] Wang, D.-B., Feng, L., & Zhang, M.-L. (2021). Rethinking Calibration of Deep Neural Networks: Do Not Be Afraid of Overconfidence. NeurIPS 34. https://proceedings.neurips.cc/paper/2021/hash/61f3a6dbc9120ea78ef75544826c814e-Abstract.html （仅核实摘要）

[39] Xia, G., Laurent, O., Franchi, G., & Bouganis, C.-S. (2025). Towards Understanding Why Label Smoothing Degrades Selective Classification and How to Fix It. ICLR 2025. https://arxiv.org/abs/2403.14715 （仅核实摘要）

[40] Kull, M., Silva Filho, T., & Flach, P. (2017). Beta calibration: a well-founded and easily implemented improvement on logistic calibration for binary classifiers. AISTATS 2017, PMLR 54, 623–631. https://proceedings.mlr.press/v54/kull17a.html （仅核实摘要）

[41] Dimitriadis, T., Gneiting, T., & Jordan, A. I. (2021). Stable reliability diagrams for probabilistic classifiers. *PNAS*, 118, e2016191118. DOI 10.1073/pnas.2016191118. https://arxiv.org/abs/2008.03033 （仅核实摘要）

[42] Błasiok, J., Gopalan, P., Hu, L., & Nakkiran, P. (2023). A Unifying Theory of Distance from Calibration. STOC 2023. https://arxiv.org/abs/2211.16886 （仅核实摘要）

[43] Gruber, S. G., & Buettner, F. (2022). Better Uncertainty Calibration via Proper Scores for Classification and Beyond. NeurIPS 35. https://arxiv.org/abs/2203.07835 （仅核实摘要）

[44] Joulani, P., György, A., & Szepesvári, C. (2013). Online Learning under Delayed Feedback. ICML 2013, PMLR 28(3), 1453–1461. https://proceedings.mlr.press/v28/joulani13.html （仅核实摘要）

[45] Goyal, A., Welch, I., & Zafirov, A. (2024). A Comprehensive 2022 Look at the Empirical Performance of Equity Premium Prediction. *Review of Financial Studies*, 37(11), 3490–3557. DOI 10.1093/rfs/hhae044. https://ideas.repec.org/a/oup/rfinst/v37y2024i11p3490-3557..html （仅核实摘要）

[46] Campbell, J. Y., & Thompson, S. B. (2008). Predicting Excess Stock Returns Out of Sample: Can Anything Beat the Historical Average? *Review of Financial Studies*, 21(4), 1509–1531. DOI 10.1093/rfs/hhm055. https://econpapers.repec.org/RePEc:oup:rfinst:v:21:y:2008:i:4:p:1509-1531 （仅核实摘要）

[47] Rapach, D. E., Strauss, J. K., & Zhou, G. (2010). Out-of-Sample Equity Premium Prediction: Combination Forecasts and Links to the Real Economy. *Review of Financial Studies*, 23(2), 821–862. DOI 10.1093/rfs/hhp063. https://ideas.repec.org/a/oup/rfinst/v23y2010i2p821-862.html （仅核实摘要）

[48] Barunik, J., Hronec, M., & Tobek, O. (2024). Forecasting stock return distributions around the globe with quantile neural networks. 预印本，arXiv 2408.07497. https://arxiv.org/abs/2408.07497 （仅核实摘要）

[49] Christensen, K., Siggaard, M., & Veliyev, B. (2023). A Machine Learning Approach to Volatility Forecasting. *Journal of Financial Econometrics*, 21(5), 1680–1727. DOI 10.1093/jjfinec/nbac020. https://econpapers.repec.org/RePEc:oup:jfinec:v:21:y:2023:i:5:p:1680-1727. ；工作论文版 CREATES RP 2021-03: https://repec.econ.au.dk/repec/creates/rp/21/rp21_03.pdf （发表版仅核实摘要；文中数字取自 2021 年工作论文全文，发表版可能不同）

[50] Barone-Adesi, G., Giannopoulos, K., & Vosper, L. (1999). VaR without correlations for portfolios of derivative securities. *Journal of Futures Markets*, 19(5), 583–602. https://econpapers.repec.org/RePEc:wly:jfutmk:v:19:y:1999:i:5:p:583-602 （仅核实摘要）

[51] Gurrola-Perez, P., & Murphy, D. (2015). Filtered historical simulation Value-at-Risk models and their competitors. Bank of England Working Paper No. 525（工作论文）. https://www.bankofengland.co.uk/-/media/boe/files/working-paper/2015/filtered-historical-simulation-value-at-risk-models-and-their-competitors.pdf

[52] Gerlach, R., Naimoli, A., & Storti, G. (2025). Using quantile time series and historical simulation to forecast financial risk multiple steps ahead. 预印本，arXiv 2502.20978. https://arxiv.org/html/2502.20978v2

[53] Tian, X. (2025). Comparative Evaluation of VaR Models: Historical Simulation, GARCH-Based Monte Carlo, and Filtered Historical Simulation. 预印本，arXiv 2505.05646. https://arxiv.org/abs/2505.05646 （仅核实摘要；课程项目，权重低）

[54] Reisenhofer, R., Bayer, X., & Hautsch, N. (2022). HARNet: A Convolutional Neural Network for Realized Volatility Forecasting. 预印本，arXiv 2205.07719. https://arxiv.org/abs/2205.07719 （仅核实摘要）

[55] Audrino, F., & Chassot, J. (2024). HARd to Beat: The Overlooked Impact of Rolling Windows in the Era of Machine Learning. 预印本，arXiv 2406.08041. https://arxiv.org/html/2406.08041v1

[56] Andersen, T. G., & Bollerslev, T. (1998). Answering the Skeptics: Yes, Standard Volatility Models Do Provide Accurate Forecasts. *International Economic Review*, 39(4), 885–905. DOI 10.2307/2527343. https://econpapers.repec.org/RePEc:ier:iecrev:v:39:y:1998:i:4:p:885-905 （仅核实摘要）

[57] Zhang, C., Zhang, Y., Cucuringu, M., & Qian, Z. (2024). Volatility Forecasting with Machine Learning and Intraday Commonality. *Journal of Financial Econometrics*, 22(2), 492–530. DOI 10.1093/jjfinec/nbad005. https://arxiv.org/abs/2202.08962 （仅核实摘要）

[58] Kilic, R. (2025). Linear and nonlinear econometric models against machine learning models: realized volatility prediction. Finance and Economics Discussion Series 2025-061, Federal Reserve Board（工作论文）. DOI 10.17016/FEDS.2025.061. https://www.federalreserve.gov/econres/feds/files/2025061pap.pdf

[59] Rasp, S., & Lerch, S. (2018). Neural networks for postprocessing ensemble weather forecasts. *Monthly Weather Review*, 146, 3885–3900. DOI 10.1175/MWR-D-18-0187.1. https://arxiv.org/abs/1805.09091

[60] Gebetsberger, M., Messner, J. W., Mayr, G. J., & Zeileis, A. (2018). Estimation Methods for Nonhomogeneous Regression Models: Minimum Continuous Ranked Probability Score versus Maximum Likelihood. *Monthly Weather Review*, 146(12), 4323–4338. DOI 10.1175/MWR-D-17-0364.1. https://www.zeileis.org/news/crps_vs_ml/ （仅核实作者项目页摘要）

[61] Jordan, A., Krüger, F., & Lerch, S. (2019). Evaluating Probabilistic Forecasts with scoringRules. *Journal of Statistical Software*, 90(12), 1–37. DOI 10.18637/jss.v090.i12. https://www.jstatsoft.org/article/view/v090i12

[62] Shen, X., & Meinshausen, N. (2024). Engression: Extrapolation through the Lens of Distributional Regression. *Journal of the Royal Statistical Society Series B*. DOI 10.1093/jrsssb/qkae108. https://arxiv.org/abs/2307.00835

[63] Marcjasz, G., Narajewski, M., Weron, R., & Ziel, F. (2023). Distributional neural networks for electricity price forecasting. *Energy Economics*, 125, 106843. https://arxiv.org/abs/2207.02832 （仅核实摘要；数字取自检索记录摘要）

[64] Michańków, J. (2025). Forecasting Probability Distributions of Financial Returns with Deep Neural Networks. 预印本，arXiv 2508.18921. https://arxiv.org/abs/2508.18921 （仅核实摘要）

[65] Gu, S., Kelly, B., & Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. *Review of Financial Studies*, 33(5), 2223–2273. DOI 10.1093/rfs/hhaa009. https://www.aqr.com/-/media/AQR/Documents/Journal-Articles/Empirical-Asset-Pricing-in-Machine-Learning.pdf

[66] Kelly, B., Malamud, S., & Zhou, K. (2024). The Virtue of Complexity in Return Prediction. *Journal of Finance*, 79(1), 459–503. DOI 10.1111/jofi.13298. https://econpapers.repec.org/RePEc:bla:jfinan:v:79:y:2024:i:1:p:459-503 （仅核实摘要）

[67] Nagel, S. (2025). Seemingly Virtuous Complexity in Return Prediction. NBER Working Paper 34104 / BFI WP 2025-104（工作论文）. https://bfi.uchicago.edu/working-papers/seemingly-virtuous-complexity-in-return-prediction/ （仅核实摘要）

[68] Kelly, B. T., & Malamud, S. (2025). Understanding The Virtue of Complexity. AQR working paper, July 10, 2025（工作论文）. https://www.aqr.com/Insights/Research/Working-Paper/Understanding-The-Virtue-of-Complexity （仅核实摘要页）

[69] Yu, T., Kumar, S., Gupta, A., Levine, S., Hausman, K., & Finn, C. (2020). Gradient Surgery for Multi-Task Learning. NeurIPS 2020. https://proceedings.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html （仅核实摘要）

[70] Ma, J., Zhao, Z., Yi, X., Chen, J., Hong, L., & Chi, E. H. (2018). Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts. KDD 2018. DOI 10.1145/3219819.3220007. https://research.google/pubs/modeling-task-relationships-in-multi-task-learning-with-multi-gate-mixture-of-experts/ （仅核实摘要）

[71] Kurin, V., De Palma, A., Kostrikov, I., Whiteson, S., & Kumar, M. P. (2022). In Defense of the Unitary Scalarization for Deep Multi-Task Learning. NeurIPS 2022. DOI 10.52202/068431-0884. https://proceedings.neurips.cc/paper_files/paper/2022/hash/4f301ae934f396086bfefd1139039dbd-Abstract.html （仅核实摘要）

[72] Xin, D., Ghorbani, B., Gilmer, J., Garg, A., & Firat, O. (2022). Do Current Multi-Task Optimization Methods in Deep Learning Even Help? NeurIPS 2022. DOI 10.52202/068431-0988. https://proceedings.neurips.cc/paper_files/paper/2022/hash/580c4ec4738ff61d5862a122cdf139b6-Abstract.html （仅核实摘要）

[73] Royer, A., Blankevoort, T., & Ehteshami Bejnordi, B. (2023). Scalarization for Multi-Task and Multi-Domain Learning at Scale. NeurIPS 2023. https://arxiv.org/abs/2310.08910v1 （仅核实摘要）

[74] Standley, T., Zamir, A., Chen, D., Guibas, L., Malik, J., & Savarese, S. (2020). Which Tasks Should Be Learned Together in Multi-task Learning? ICML 2020, PMLR 119, 9120–9132. https://proceedings.mlr.press/v119/standley20a.html （仅核实摘要）

[75] D'Amour, A., Heller, K., Moldovan, D., et al. (2022). Underspecification Presents Challenges for Credibility in Modern Machine Learning. *Journal of Machine Learning Research*, 23(226), 1–61. https://jmlr.org/papers/v23/20-1335.html （仅核实摘要）

[76] Marx, C., Calmon, F., & Ustun, B. (2020). Predictive Multiplicity in Classification. ICML 2020, PMLR 119, 6765–6774. https://proceedings.mlr.press/v119/marx20a.html （仅核实摘要）

[77] Cooper, A. F., Lee, K., Choksi, M. Z., Barocas, S., & De Sa, C. (2024). Arbitrariness and Social Prediction: The Confounding Role of Variance in Fair Classification. AAAI 2024, 38(20), 22004–22012. DOI 10.1609/aaai.v38i20.30203. https://ojs.aaai.org/index.php/AAAI/article/view/30203 （仅核实摘要）

[78] Lockfisch, S., Schwethelm, K., Menten, M., Braren, R., Rueckert, D., Ziller, A., & Kaissis, G. (2025). On Arbitrary Predictions from Equally Valid Models. 预印本，arXiv 2507.19408. https://arxiv.org/abs/2507.19408 （仅核实摘要）

[79] Ganesh, P., Taik, A., & Farnadi, G. (2025). Systemizing Multiplicity: The Curious Case of Arbitrariness in Machine Learning. 预印本，arXiv 2501.14959（列为 AIES 2025 待刊）. https://arxiv.org/abs/2501.14959 （仅核实摘要）

[80] Hooker, G., Mentch, L., & Zhou, S. (2021). Unrestricted permutation forces extrapolation: variable importance requires at least one more model, or there is no free variable importance. *Statistics and Computing*. DOI 10.1007/s11222-021-10057-z. https://arxiv.org/abs/1905.03151 （仅核实摘要；期刊页未打开）

[81] Aas, K., Jullum, M., & Løland, A. (2021). Explaining individual predictions when features are dependent: More accurate approximations to Shapley values. *Artificial Intelligence*, 298, 103502. https://arxiv.org/abs/1903.10464v3 （仅核实摘要）

[82] Ewald, F. K., Bothmann, L., Wright, M. N., Bischl, B., Casalicchio, G., & König, G. (2024). A Guide to Feature Importance Methods for Scientific Inference. xAI 2024, CCIS vol. 2154, Springer. https://arxiv.org/abs/2404.12862 （仅核实摘要）

[83] Faletto, G., & Bien, J. (2022). Cluster Stability Selection. 预印本，arXiv 2201.00494. https://arxiv.org/abs/2201.00494 （仅核实摘要）

[84] Britten-Jones, M., Neuberger, A., & Nolte, I. (2011). Improved inference and estimation in regression with overlapping observations. *Journal of Business Finance & Accounting*, 38(5–6), 657–683. DOI 10.1111/j.1468-5957.2011.02244.x. https://wrap.warwick.ac.uk/2935/ （仅核实摘要）

[85] Toner, W., & Storkey, A. (2024). Noisy Early Stopping for Noisy Labels. 预印本，arXiv 2409.06830. https://arxiv.org/abs/2409.06830 （仅核实摘要）

[86] Montero-Manso, P., & Hyndman, R. J. (2021). Principles and algorithms for forecasting groups of time series: Locality and globality. *International Journal of Forecasting*, 37(4), 1632–1653. DOI 10.1016/j.ijforecast.2021.03.004. https://arxiv.org/abs/2008.00444 （仅核实摘要）

[87] Hewamalage, H., Bergmeir, C., & Bandara, K. (2022). Global Models for Time Series Forecasting: A Simulation Study. *Pattern Recognition*, 124, 108441. https://arxiv.org/abs/2012.12485v3 （仅核实 arXiv 摘要；期刊信息来自检索列表）

[88] Neely, C. J., Rapach, D. E., Tu, J., & Zhou, G. (2014). Forecasting the Equity Risk Premium: The Role of Technical Indicators. *Management Science*, 60(7), 1772–1791. DOI 10.1287/mnsc.2013.1838. https://econpapers.repec.org/RePEc:inm:ormnsc:v:60:y:2014:i:7:p:1772-1791 ；工作论文版 https://fraser.stlouisfed.org/docs/publications/frbsl_wp/2010-008.pdf （样本与 R² 取自工作论文版全文）

[89] Ferrer Fernández, M., Henry, Ó., Pybis, S., & Stamatogiannis, M. P. (2023). Can we forecast better in periods of low uncertainty? The role of technical indicators. *Journal of Empirical Finance*, 71, 1–12. DOI 10.1016/j.jempfin.2022.12.014. https://ideas.repec.org/a/eee/empfin/v71y2023icp1-12.html （仅核实摘要）

[90] Murray, S., Xia, Y., & Xiao, H. (2024). Charting by machines. *Journal of Financial Economics*, 153, 103791. DOI 10.1016/j.jfineco.2024.103791. https://ideas.repec.org/a/eee/jfinec/v153y2024ics0304405x2400014x.html （仅核实摘要）

[91] Cakici, N., & Zaremba, A. (2025). Accounting vs technical information: what matters more for stock return predictability? *Journal of International Financial Markets, Institutions and Money*, 104, 102207. DOI 10.1016/j.intfin.2025.102207. https://ideas.repec.org/a/eee/intfin/v104y2025ics1042443125000976.html （仅核实摘要）

[92] Rapach, D. E., Ringgenberg, M. C., & Zhou, G. (2016). Short interest and aggregate stock returns. *Journal of Financial Economics*, 121(1), 46–65. DOI 10.1016/j.jfineco.2016.03.004. https://econpapers.repec.org/RePEc:eee:jfinec:v:121:y:2016:i:1:p:46-65 （仅核实摘要）

[93] Chen, Y., Da, Z., & Huang, D. (2022). Short selling efficiency. *Journal of Financial Economics*, 145, 387–408. DOI 10.1016/j.jfineco.2021.08.006. https://www3.nd.edu/~zda/SSE.pdf

[94] Gorbenko, A., & Kacperczyk, M. (2023). Short Interest and Aggregate Stock Returns: International Evidence. *Review of Asset Pricing Studies*, 13(4), 691–733. DOI 10.1093/rapstu/raad007. https://econpapers.repec.org/RePEc:oup:rasset:v:13:y:2023:i:4:p:691-733. （仅核实摘要）

[95] FINRA. About Equity Short Interest（数据说明页，非论文）. https://www.finra.org/finra-data/browse-catalog/equity-short-interest

[96] Iyer, T. (2022). Cryptic Connections: Spillovers between Crypto and Equity Markets. IMF Global Financial Stability Note No. 2022/01（政策简报，非同行评审）. https://www.imf.org/en/publications/global-financial-stability-notes/issues/2022/01/10/cryptic-connections-511776/index.md

[97] Iyer, R., & Popescu, A. (2023). New Evidence on Spillovers Between Crypto Assets and Financial Markets. IMF Working Paper WP/2023/213（工作论文）. DOI 10.5089/9798400256622.001. https://www.imf.org/en/publications/wp/issues/2023/09/30/new-evidence-on-spillovers-between-crypto-assets-and-financial-markets-539476/index.md （仅核实摘要页）

[98] Bakshi, G., Panayotov, G., & Skoulakis, G. (2011). The Baltic Dry Index as a Predictor of Global Stock Returns, Commodity Returns, and Global Economic Activity. SSRN 工作论文（预印本；期刊发表未确认）. 转述来源：https://www.cxoadvisory.com/economic-indicators/baltic-dry-index-as-return-predictor （二手）

[99] Liu, M., Choo, W.-C., Lee, C.-C., & Lee, C.-C. (2023). Trading volume and realized volatility forecasting: Evidence from the China stock market. *Journal of Forecasting*, 42(1), 76–100. DOI 10.1002/for.2897. https://econpapers.repec.org/RePEc:wly:jforec:v:42:y:2023:i:1:p:76-100 （仅核实摘要）

[100] Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. (2017). The probability of backtest overfitting. *Journal of Computational Finance*, 20(4), 39–69. DOI 10.21314/JCF.2016.322. https://www.risk.net/journal-of-computational-finance/2471206/the-probability-of-backtest-overfitting （仅核实摘要）

[101] Bailey, D. H., & López de Prado, M. (2021). The False Strategy Theorem: A Financial Application of Experimental Mathematics. *American Mathematical Monthly*, 128(9). DOI 10.1080/00029890.2021.1965068. https://escholarship.org/content/qt95t7k79q/qt95t7k79q.pdf

[102] Harvey, C. R., Liu, Y., & Zhu, H. (2016). …and the Cross-Section of Expected Returns. *Review of Financial Studies*, 29(1), 5–68. DOI 10.1093/rfs/hhv059. https://ideas.repec.org/a/oup/rfinst/v29y2016i1p5-68..html （仅核实摘要）

[103] Hou, K., Xue, C., & Zhang, L. (2020). Replicating Anomalies. *Review of Financial Studies*, 33(5), 2019–2133. DOI 10.1093/rfs/hhy131. https://ideas.repec.org/a/oup/rfinst/v33y2020i5p2019-2133..html （仅核实摘要）

[104] Jensen, T. I., Kelly, B. T., & Pedersen, L. H. (2023). Is There a Replication Crisis in Finance? *Journal of Finance*, 78(5), 2465–2518. DOI 10.1111/jofi.13249. https://research-api.cbs.dk/ws/portalfiles/portal/95651880/theis_ingerslev_jensen_et_al_is_there_a_replication_crisis_in_finance_publishersversion.pdf

[105] Menkveld, A. J., et al. (2024). Nonstandard Errors. *Journal of Finance*, 79(3), 2339–2390. DOI 10.1111/jofi.13337. https://public.econ.duke.edu/~ap172/Menkveld_et_al_2024_Nonstandard%20Errors

[106] Dwork, C., Feldman, V., Hardt, M., Pitassi, T., Reingold, O., & Roth, A. (2015). The reusable holdout: Preserving validity in adaptive data analysis. *Science*, 349(6248), 636–638. DOI 10.1126/science.aaa9375. https://cis.upenn.edu/~aaroth/reusable.html （仅核实作者页与博客摘要）

[107] Brodeur, A., Cook, N. M., Hartley, J. S., & Heyes, A. (2022). Do Pre-registration and Pre-analysis Plans Reduce p-Hacking and Publication Bias? IZA Discussion Paper No. 15476（工作论文）. https://docs.iza.org/dp15476.pdf

### 未能核实（未作为证据使用）

以下文献只见于检索片段、转引，或页面无法打开，正文没有把它们当作证据：

- **书目或正文未核实**：
  - Hansen & Lunde (2005) 全日已实现方差：书目未核实，方法经 [21] 转述。
  - Bailey & López de Prado (2014) Deflated Sharpe Ratio：SSRN 403。
  - Arian, Norouzi Mobarekeh & Seco (2024) *Knowledge-Based Systems* 305:112477：据称 CPCV 优于 walk-forward，页面 403。
  - Gurrola-Perez（*Journal of Risk Model Validation*）：「破位回测无法区分 FHS 校准」，只见检索摘要，题名与年份未知。
- **只经转引、原文未打开**：Pinson & Tastu (2013)、Bolin & Wallin、Lazarus, Lewis, Stock & Watson (2018)、Harvey 等 (2017)、Murphy (1973)、Taylor (2007)。
- **未打开**：Hersbach (2000)、Demetrescu, Hanck & Hoga (2026)、Minderer 等 (2021)、Guo 等 (2017)、Meinshausen & Bühlmann (2010)、Prechelt、Bucci (2020)。
- **检索片段，未核实**：Ahmed, Sarkodie & Leirvik (2023)、Bouri, Salisu & Gupta (2023)、Priestley (2019)、TRID 运价预测记录、2023 年港口集装箱卫星计数论文、2019 年 Bloomberg BDI 专栏、Brooks (1998)、Le & Zurbruegg (2010)。
- **arXiv 未核实**：2503.10345、2611.38217 的延迟附录、2510.19110、2410.03973。
- **事实未在一手页面核实**：美国现货比特币 ETF 的上市日期。

**统计**：参考文献共 107 条，其中 58 条发表于 2022 年及以后；32 条未经同行评审，包括 21 篇 arXiv 预印本、9 篇工作论文 / 讨论稿 / 政策简报，以及 2 份实务或数据文档。
