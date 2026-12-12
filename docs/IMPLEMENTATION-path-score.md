# 实施计划：15 分钟偏差分

写于 2026-12-12，给接手实施的人（或 AI）。

- **方法、公式和论文依据**在 [PLAN-path-score.md](PLAN-path-score.md)；本文件只写**怎么动手**：顺序、改哪些文件、怎么算做完、有什么坑。
- 两份文件冲突时：方法以 PLAN 为准，代码事实以本文件为准（本文件的代码事实在 2026-12-12 逐项核对过）。
- **状态：一步都还没实施。** 用户此前说「先不做」，动手前要先得到用户同意（见 [HANDOFF.md](HANDOFF.md) 第 3 节）。

## 每一步都要守的规矩

1. 改完跑 `uv run pytest` 和 `uv run ruff check .`，必须全过（2026-12-12 基线：46 项通过、ruff 无报错）。
2. 改了特征、超参数或模型结构：跑 `uv run qqq backtest --notes "…"`，并在 `docs/DECISIONS.md` 追加一条（日期 / 决定 / 原因 / 证据）。失败的实验也要留记录。
3. 不碰 2024-01-01 以后的评估；`--unlock-holdout` 只在阶段 C 最后用一次，用之前先登记。
4. 不改 `results/live/` 里已有的 `prediction.json`、`fan.json`。
5. 新常量放 `configs/`，代码里不写 `"QQQ"`，不加新依赖。
6. 一个阶段做完就停下来向用户报告，再进下一阶段。

## 总览

| 步骤 | 内容 | 依赖 | 大致耗时（跑计算） |
|---|---|---|---|
| 0 | 决定是否先关掉隐变量 z（有时限） | 用户决定 | 分钟级 |
| A1–A7 | 修错 | — | 每次回测约 10 分钟 |
| B0 | 扇面共用零件定稿 | A | 分钟级 |
| B1–B5 | 评分模块 | A、B0 | 未测，估计每次几分钟到十几分钟 |
| B6–B7 | 第一次测量与诊断 | B5 | 分组重训约 10 次回测 |
| **检查点** | 和用户确认现行分、候选清单、待定项 | B7 | — |
| C | 预先登记 → 挑选 → 打开一次保留集 | 检查点 | 每个候选几分钟 |
| D | 实盘与前端 | B5（可与 C 并行） | — |

耗时参考（这台电脑，6 个进程）：四个模型的完整回测约 9 分钟；每周重训加预测约 18–20 分钟；28 个候选的 `tune-dir` 约 76 分钟。

---

## 步骤 0：先决定隐变量 z 要不要关

**问题**（2026-12-12 复核，2014–2023 样本外，模型包 `results/models/2026-12-10/`）：

| 行 | 指标 | 不带 z | 现行 z | 只用锚点残差的 z |
|---|---|---|---|---|
| 周五锚点（521 周） | 波动误差（对数 MAE） | 0.340 | **0.529** | 0.327 |
| 周五锚点 | 大跌 AUC | 0.668 | 0.679 | 0.723 |
| 周五锚点 | 在线 ACI 后的 80% 覆盖率 | 83% | 73% | 未测 |
| 周一到周四（1993 行） | 波动误差 | 0.555 | 0.428（有泄漏，不可信） | — |

- 现行 z 在**每一年**都让周五锚点的波动预测变差。
- 原因：样本改成日度后，z 仍然逐行递推。周二到周四的行用到了同一周尚未揭晓的残差，看起来改善很大，于是拟合出很短的记忆和很大的修正力度；
  到了周五，z 几乎只由周四那个 h = 1 的残差决定，而那个残差噪声极大（对数标准差 1.17，锚点只有 0.42）。
- z 当初的启用依据（A/B/C 对照）是**周度**样本上做的，改成日度样本后没有重做过。
- `experiments.csv` 里的 `mlp_har` 记录的是**不带 z** 的预测，所以这个问题在成绩单上看不出来。
- 实盘走同一套参数（`pipeline._apply_latent`），所以会影响真正的预测。

**最后一列是复核时顺手算的**，属于在 2014–2023 上又看了一次，登记时要计入试验次数；大跌的 β 顶到了上限 5.0，也要留意。

**两个做法**（由用户选）：
- **先关掉（建议）**：`configs/model.yaml` 的 `latent.enabled` 改为 `false` → 测试 → 回测 → 登记 DECISIONS.md。等 A1 做完再按结果决定是否重新打开。
- **不动**：照常出预测，等 A1 一起修。代价是这期间的周五预测波动偏差更大，而且存档不可改。

**陷阱**：不要用 `qqq ablation` 的 [B] 对 [C] 来判断。它在全部日度行上打分，泄漏会让 [C] 看起来更好。只看 `week_end == 1` 的行。

---

## 阶段 A：修错

### A1 隐变量 z 按揭晓时间递推，锚点单独一条序列

- **改**：`src/qqqnn/models/latent.py`（`state`、`states`、`fit_params`、`nested_correct`）、`pipeline._apply_latent`、`live.live_residuals`。
- **做法**：
  - 标签的揭晓日就是 Y 里已有的 `next_anchor`。t 收盘后可用的是 `next_anchor <= t` 的残差。
  - 锚点（`week_end == 1`）自成一条序列：λ、β 只用锚点拟合，z 只由锚点残差递推，每周更新一次。锚点之间互不重叠，上一个锚点的标签恰好在这个锚点揭晓。
  - 周一到周四默认**不修正**。要修正得另外证明有用，并计入试验次数。
  - 实盘存档里没有 `week_end` 字段。判断方法：预测日与目标日不在同一个自然周，即 `Timestamp(day).to_period("W-FRI") != Timestamp(target).to_period("W-FRI")`（与 `targets.make_targets_daily` 一致）。写成一个共用函数，A3、D1、D2 都会用到。
- **验收**：
  - A2 的测试通过。
  - 锚点上能复现：不带 z 0.340，新 z 约 0.327（2014–2023，用 2026-12-10 的模型包）。
  - 若重跑后新 z 在锚点上不优于不带 z，就保持关闭并登记。
- `tests/test_latent.py` 里 `test_state_uses_only_past_residuals` 的假数据是周度的，应保持通过。

### A2 揭晓时间的防泄漏测试

- **改**：`tests/test_leakage.py`。
- **做法**：构造日度 Y 和样本外预测，把 `next_anchor > t` 的标签全部打乱，断言 t 时刻的 z、ACI 的 α、s_res、出手阈值都不变。
- **先写测试再改 A1、A3**：改之前它应当失败（证明测得出来），改完通过。

### A3 校准分组

- **改**：`pipeline._calibrate`、`pipeline._make_prediction`（取对应组的 κ、α、s_res）、`pipeline._live_extras`、`fan/aci.py`、`live.live_records`。
- **做法**：
  - 五组状态：锚点、非锚点 h = 1、2、3、4。**锚点不按 h 拆**，短周锚点 h = 4，不能和周一混在一起。
  - 每组的 s_res、ACI 状态只用本组已揭晓的误差。现在的 `_calibrate` 用全样本的 `std()` 算 s_res，回测里等于看了未来，回测路径要改成扩张窗口。
  - 步长自动调节：DtACI 或 AgACI 二选一，动手前登记。
  - 分位水平 10/25/75/90% 各一个 ACI；分位数交叉时排序。
- **存档兼容**：`prediction.json` 现有的 `kappa`、`alpha`、`s_res` 字段保留（写本组的值），前端在读。新增字段只加不改。
- **验收**：各组多年合计覆盖率都在 78–82% 附近（单年标准误约 5.7 个百分点，不按单年判断）。

### A4 样本外预测缓存

- **改**：`pipeline.run_backtest`、`train_bundle`；`.gitignore` 加 `results/cache/`（现在没有这一行）。
- **键**：模型名 + 该模型用到的配置 + 特征列表 + 联合训练资产 + 种子 + 2023 年底前 X、Y 的摘要 + `models/*.py` 与 `targets.py` 的源码摘要。
- **陷阱**：
  - Yahoo 的复权价每次分红后会整段重算，浮点末位会变；摘要前先四舍五入（例如 6 位小数）。
  - NFCI 的历史值每周修订，会让缓存每周真的失效。这不是 bug。若因此几乎不命中，先告诉用户，再决定要不要冻结 2023 年前的宏观数据，不要悄悄放宽键。
- **验收**：同一配置连跑两次，第二次命中，且预测逐位相同；改一个超参数后不命中。

### A6 评分卡改周口径

- **改**：`validation/scorecard.py: score`、`COLUMNS`；`pipeline.scorecard_summary` 里的 `weekly_view`；`app/pages/report.py` 第 75 行附近的文案。
- **做法**：`strat_sharpe`、`bh_sharpe`、`strat_maxdd`、`bh_maxdd` 只在 `week_end == 1` 的行上算；`n_weeks` 改为真正的周数，新增 `n_rows` 记行数。
- **陷阱**：`weekly_view` 现在把 `n_weeks` 当行数用（赋给 `n_days`），要一起改，否则前端会把周数当成天数。旧行的 `n_rows` 是空的，要能回退。
- `append_experiment` 会自动给旧行补空列，不用手动迁移。
- 顺手加上波动误差和大跌 AUC 的锚点口径（`vol_mae_wk`、`auc_crash_wk`）。步骤 0 的问题就是因为没有这两列才一直没被发现。

### A7 NFCI 节假日滞后

- **改**：`configs/base.yaml` 的 `NFCI.lag_days`：5 → 6，并改注释。
- **为什么不按节假日判断**：`holidays.csv` 没有 2025 年以前的常规休市日；`calendar.nyse_holidays()` 是 NYSE 日历，不含哥伦布日、退伍军人节等联邦假日。判断规则写错的风险比滞后一天的代价大。
- **代价**：平常周的周三预测也只能用上一期 NFCI。周五锚点不受影响。
- 若用户想保留周三的时效，再改成按联邦假日日历判断。

### A5 重跑并登记更正（放在阶段 A 最后）

- `uv run qqq backtest --notes "阶段 A 修错后"`，另报锚点口径的波动误差、大跌 AUC、分组覆盖率。
- DECISIONS.md 记一条「更正」：哪些旧数字作废（[C] 组、ACI 覆盖率、夏普与回撤、P4.7 以后的 `n_weeks`）。

---

## 阶段 B：评分模块

### B0 扇面共用零件（先登记，再跑一次对照，整包采纳或放弃）

- **改**：`fan/intraday.py`（`slot_shares`、`overnight_share`、`fomc_multiplier`、`gap_multiplier`）、`fan/simulate.py: step_shares`、`configs/base.yaml`、新增 `configs/events/nfp.csv`。
- 内容见 PLAN 的 B0 ①–④。**第三个周五的倍数默认不放进来**，等用户确认。
- 对照只比 O 扇面的原始 CRPS，所以需要先有 B1–B3 的最小版本。实际顺序：B1 → B2 → B3 的 CRPS 部分 → B0 对照 → B4 以后。
- 顺手清掉两处写死的数：`pipeline._fan_inputs` 里没有 5 分钟数据时的 `np.ones(78)/78`，`simulate.base_drift` 里的 `/ 54`，改用 `calendar.N_SLOTS`、`calendar.FOMC_SLOTS`。
- 非农日期和 CPI 一样来自 BLS，bls.gov 拒绝脚本访问，要在浏览器里取。

### B1 15 分钟线

- 5 分钟线每 3 根取最后一根收盘（完整交易日 26 根，提前收盘日 14 根）。数据在 `data/raw/intraday/QQQ_5m.parquet`，2016-01-04 起。
- **陷阱：提前收盘日要先处理好，否则历史扇面和实际走势对不上**。
  - `holidays.csv` 的 `early_close` 只从 2025 年开始，`calendar.session_slots` 会把更早的半天交易日当成全天，历史扇面的时间网格会多出下午的 K 线。先按 NYSE 官方日历补齐 2016–2024。
  - Alpaca 数据在提前收盘日仍有 13:00 以后的 K 线（收盘后的零星成交），当天根数是 60–78 根而不是 42 根，**不能靠根数识别半天交易日**。评分点、已实现波动都要按日历截到 13:00。
  - 有的提前收盘日恰好有 78 根，`intraday.bar_returns` 会把它当成完整交易日放进日内模板，在 B0 里一并排除。
  - 补日历会改变扇面，要登记。
- **价格口径**：Alpaca 数据是未复权的（`adjustment: raw`），扇面起点 S0 也取自它，两边一致。除息日会多出一个很小的跳空，按未复权价处理，写进文档即可；不要混用复权价。

### B2 理想扇面的真实波动

- sqrt(目标周内 5 分钟对数收益平方和 + 每天开盘跳空平方)，含周五收盘到周一开盘。
- 注意和标签 `y_vol`（日收益平方和开方）**不是同一个量**，两者不能互相代替。

### B3 `src/qqqnn/validation/pathscore.py`

建议的函数（都是纯函数，`cfg` 传参）：

| 函数 | 作用 |
|---|---|
| `to_15min(bars)` | B1 |
| `realized_vol(bars, daily, anchor, target)` | B2 |
| `crps_quantile(q_values, taus, actual)` | 21 个分位数的 CRPS，B、M、O 共用 |
| `baseline_params(daily, anchor)` | B 扇面的漂移与波动（2008 起扩张窗口） |
| `week_score(paths_b, paths_m, paths_o, actual)` | 单周 CRPS、按日分桶、覆盖率、高低价、触及概率 |
| `path_score(weeks)` | 和的比 × 100 |
| `dm_fixed_b(d)`、`persistence(d)` | 显著性与持续性检查 |
| `summary(weeks)` | 汇总成 B5 的列 |

- 测试 `tests/test_pathscore.py`：B 自己得 0 分、O 自己得 100 分；正态样本上与解析 CRPS 的差在实测容差内；三条扇面用同一组随机数和同一个分位数网格。
- 先做核心（CRPS、偏差分、DM、覆盖率），跑通 B6 再加 twCRPS、FZ、包络、变差图这些附加项。

### B4 `pipeline.backtest_fans`

- 对 2016–2023 的每个锚点生成 B、M、O 三条扇面，结果写 `results/runs/<id>/pathscore.parquet`。
- 可复用：`pipeline._fan_inputs(cfg, cutoff)`（已经只用 cutoff 以前的数据）、`pipeline._paths`、`simulate.simulate_paths`（支持直接给 `mu`）。
- 2016 年的日内模板历史很短：模板回看 3 年，2016 年初几乎没有数据，会落到均匀分布或倍数默认值。头几周要么设最短历史、要么排除，**动手前定好并登记**，不要看了分数再决定。
- z、s_res、κ 都取该时点的因果状态（A1、A3）。

### B5 接进回测

- 新列名见 PLAN 的 B5。加进 `scorecard.COLUMNS`，旧行自动留空。

### B6、B7 测量与诊断

- 登记「现行分」，连同置信区间一起告诉用户，并说明它偏乐观。
- B7⑤ 的三个零拟合波动基线先做：它最快回答「神经网络加 HAR 值不值」。

### 检查点：停下来问用户

1. 现行分是多少，目标 70 是否还现实。
2. C1 的候选清单是否照旧。
3. PLAN 里还没确认的默认值（见 HANDOFF 第 3 节）。

---

## 阶段 C：预先登记的实验

1. **统计已用试验次数 N**（写一个小脚本，结果登记）。已知来源：
   - `experiments.csv`：截至 2026-12-12 有 144 行、33 次运行，含重复和基准，要去重。
   - `qqq mine`：生成 492 个候选，有效 453 个。PLAN 写的是 453；保守口径用 492。
   - `results/gate_tuning.json`（9 个组合）、`results/direction_study.json`（7 个）、`results/dir_search.json`（28 个加 2 个事后组合）。
   - 2026-12-12 复核 z 时看过的几种变体，以及 B0 对照。
2. **写预分析计划**进 DECISIONS.md：候选、指标、门槛、数据口径、早停规则、敏感性检查的挪动幅度。登记后不改。
3. **跑挑选期 2016–2023**，按 PLAN 的 C2 选冠军。
4. **打开一次保留集**，只比冠军与 K0，按三条采用条件裁决，结果照实登记。
5. 通过才改 `pipeline.MAIN_MODEL` 或配置，并更新 METHODOLOGY.md、CLAUDE.md 的「当前阶段」。

候选实现提示：
- K2 的损失在 `models/nn.py`，按 5 天等效波动学习（`models/base.py: horizon_scale`），换 QLIKE 后仍要保留这个换算。
- K2 的新标签 2016 年才有、且只有主资产有 5 分钟数据；其余 11 个 ETF 仍用日收益代理。两种标签的水平要对齐，登记时写清。
- K5 的 VXN：加进 `configs/base.yaml` 的 `fred`（VXNCLS），按 `lag_days` 对齐；「资产 → 隐含波动」的映射放配置。
- 种子训练用 `torch.func.vmap` 堆叠，新损失不能有按样本的 Python 分支。

---

## 阶段 D：实盘与前端

按 PLAN 的 D1–D5。代码上的提醒：

- 复盘在 `live.review_day`，只新写 `review.json`。
- `live.week_reviews` 现在用 `h == 5` 认整周预测，**会漏掉短周**；改用 A1 的共用函数。
- 漂移报警在 `review.drift_alarm`；换成 e-detector 后，`configs/base.yaml: review.drift_window` 只留给展示曲线。
- `app/` 里不写计算逻辑；改了 `app/ui.py` 或 `src/` 要重启前端。
- 新的 `fan.json` 字段只对以后的预测生效，前端读旧存档时要能缺字段。

---

## 进度表（做完一步就改这里）

| 步骤 | 状态 | 日期 / 备注 |
|---|---|---|
| 0 z 的去留 | 待用户决定 | |
| A1 | 未开始 | |
| A2 | 未开始 | |
| A3 | 未开始 | |
| A4 | 未开始 | |
| A6 | 未开始 | |
| A7 | 未开始 | |
| A5 | 未开始 | |
| B0–B5 | 未开始 | |
| B6–B7 | 未开始 | |
| C | 未开始 | |
| D | 未开始 | |
