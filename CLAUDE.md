# CLAUDE.md：QQQ 神经网络预测

v2.3 已完成 2021–2023 开发期对照。方向与神经网络增益均未通过筛查，继续关闭发布。 [修复方案与结果](docs/V23-repair.md) · `qqq audit-23`

> 「本周走势」的逐根 15 分钟 K 线预测见 [docs/CANDLES.md](docs/CANDLES.md)。`candles/model.py`、`candles/decode.py` 与 `configs/candles.yaml` 改动即新实验：已训练的权重会拒绝加载，须先登记再重训。

> 当前在用的是逐根 K 线模型（CandleNet、Kronos 微调）。v1、v2、v2.3 和 Kronos 原版已归档，前端在「模型归档」查看，清单见 `configs/catalog.yaml`。历史 P4.x 操作说明仅供旧实验追溯。v2.2 的实验记录、测试和训练边界见 docs/V22-repair.md。保留集与发布继续锁定。

本文件约束对本项目的**所有修改**，对人和 Claude 同样适用。修改前先读完；与本文件冲突的需求，先在 `docs/DECISIONS.md` 登记理由再动手。

## 项目一句话

每个交易日收盘后，用历史数据训练的多任务神经网络预测 QQQ 到**本周最后一个交易日**（周五收盘后则是**下一整周**）的上涨概率、波动率、大跌（< -3%）概率，生成 5 分钟级的「虚化」概率扇面图，并根据样本外偏差自我校准。模型每周重训一次，一周内每天用同一个模型。配套 Streamlit 前端：看训练过程、回测评分、每天的预测与实际走势的叠加。

**当前阶段**：P0–P4 已完成（端到端链路、前端与每周按钮、Alpaca 5 分钟历史、分组特征含量价、隐变量 z 只修正波动率与大跌、12 个 ETF 联合训练、CPI 事件、输入闸门 + 隐藏层剪枝的神经网络 `mlp_gated`，波动率再与 HAR 平均成主模型 `mlp_har`、逐周训练实验与追踪、训练回放视频；P4.7 改为日度样本、每天预测、每周重训；P4.8 自动挖因子 `qqq mine`、「有把握才出手」评分、逐日走向头 `n_path`、复盘与漂移报警 `review.py`、方向候选搜索 `qqq tune-dir`，冠军未过预先登记的规则，主模型方向部分未换）。下一步是 P5（冠军/挑战者影子模式）。另有逐根 15 分钟 K 线模型 CandleNet：2019–2023 振幅与成交量通过，涨跌颜色与收盘路径未通过，只作研究展示，从 2026-12-14 当周起累积实盘。Kronos 微调版 2019–2023 的振幅与成交量误差显著小于原版，但方向与收盘路径仍不如简单对照，同样只作研究展示。路线图见 `docs/METHODOLOGY.md` 末尾。

## 铁律（违反即视为 bug）

1. **不准用未来信息**。特征只能用「该周最后一个交易日收盘时已公开」的数据：
   - Yahoo 序列按 `lag_days` 后移交易日；FRED 序列按「观测日 + lag_days = 公布日」对齐（`features/build.py`）
   - 特征函数只能用 `rolling` / `shift(正数)` 等只看过去的运算，**禁止** `shift(负数)`、`center=True`、全样本统计量
2. **不准打乱时间顺序**做切分；标准化、填补缺失等统计量**只在训练集上拟合**（`models/base.py: Prep`）。
3. **保留集锁**：`holdout_start`（2024-01-01）以后的周默认不能用于**评估**。确需评估时加 `--unlock-holdout`，并先在 `docs/DECISIONS.md` 登记原因；而且只能打开一次。正式的每周模型可以用全部历史训练。
4. **预测存档不可修改**：`results/live/<预测日>/prediction.json`、`fan.json` 写入后不得覆盖或编辑，复盘只能新写 `review.json`。
5. **改模型要用数据说话**：改特征、超参数、模型结构，必须跑 `uv run qqq backtest`，结果自动写入 `results/experiments.csv`，评分卡变好才保留，并在 DECISIONS.md 记一笔。失败的实验也要保留记录。
6. **每天/每周的按钮流程只能用固定超参数重训**，不得在按钮流程里调参或改结构。
7. 喂给 ACI（以及将来的隐变量 z）的偏差必须是**样本外**偏差（walk-forward 的 OOF 或实盘复盘），不能用训练集上的拟合误差。
8. **仓库是公开的**：密钥只放 `.env`（已被 gitignore），代码、配置、日志、提交信息里都不能出现密钥。

`tests/test_leakage.py` 守护第 1、2、3 条。任何改动后 `uv run pytest` 必须全部通过；新增特征会被自动纳入防泄漏测试。

## 架构地图

```
configs/            base.yaml（数据、切分、扇面参数）  model.yaml（超参数、latent 开关）  features.yaml（特征分组）
                    events/holidays.csv  events/fomc.csv  events/cpi.csv（每年年底补充下一年）
src/qqqnn/
  config.py         读取配置和 .env，项目里唯一的配置入口
  data/             sources.py（数据源注册表）  store.py（parquet 缓存）  calendar.py（交易日历、周锚点、事件、NYSE 休市规则）
  features/         registry.py（@feature 注册表）  market.py（含量价）  macro.py（含日历）  build.py（周度对齐 → Dataset）
                    labels.py（特征中文短名，前端表格与视频共用）  mining.py（自动挖因子 → configs/mined_features.yaml）
  targets.py        下周收益、涨跌、波动率、大跌标签
  validation/       splits.py（滚动前推 + purge/embargo + 保留集锁）  scorecard.py（评分卡 → experiments.csv）
  models/           base.py（接口与注册表）  baselines.py  gbm.py  nn.py（多任务 MLP + 深度集成 + 闸门/剪枝）
                    online.py（逐周训练实验：底模 + 每周热启动微调，只用于实验与视频）
                    har.py（HAR 波动率模型；主模型 mlp_har = 带闸门的神经网络 + HAR 各占一半的波动）
                    latent.py（隐变量 z：用样本外偏差修正预测，每任务 2 个参数）
  fan/              intraday.py（日内 U 型、FOMC 倍数校准）  simulate.py（蒙特卡洛路径）  aci.py（自适应宽度）
  review.py         复盘分析：回测按年份/VIX/FOMC 拆开命中率，实盘出错时记录最反常的特征，漂移报警
  tracking.py       训练进度 → results/runs/<id>/progress.jsonl、status.json
  live.py           每天的预测存档与复盘 → results/live/<预测日>/；每周重训的模型包在 results/models/（不入库）
  pipeline.py       唯一的流程编排处：run_backtest / run_weekly / run_weekly_experiment / 前端用的汇总函数
  candles/          逐根 15 分钟 K 线：data.py（合成与拆分）  model.py（CandleNet）  decode.py（选线）  score.py（评分）
                    job.py（Kaggle 打包与导入）  service.py（预测、存档、复盘）。独立于 v2，参数固定在 configs/candles.yaml
                    weekly.py（每周更新与状态，页面和 candle-week 共用）  upload.py（只把新存档提交并推送到 GitHub）  kronos.py（Kronos 精简实现与微调）  tune.py（微调的打包、导入、预测与成对比较），参数固定在 configs/kronos.yaml
  viz/video.py      训练回放视频（matplotlib 画帧 → ffmpeg 编码 MP4，横屏/竖屏）
  viz/candles.py    预测 K 线与实际 K 线的叠加图
  viz/weekly.py     v1 区间图的读取与绘制（归档页用）
  catalog.py        前端的模型目录与成绩汇总，读 configs/catalog.yaml（在用 / 归档、归档原因）
  cli.py            命令行入口
app/                Streamlit 前端：Home.py 只做导航；views/ 下每页一个文件：week（本周走势）、scores（模型成绩）、
                    guide（方法说明）、archive（模型归档），common.py 为公共样式、日期下拉与 K 线视图
                    legacy_v1/ 是停用的 v1 页面，只留作参考。不要放回 app/pages/，Streamlit 会自动把它们显示出来
tests/              防泄漏、扇面、ACI、闸门、视频测试
results/            experiments.csv（入库）  live/（入库）  runs/、videos/、models/（不入库）
```

数据流：`fetch → data/raw → build_dataset（日度 X/Y）→ 每周一次：walk_forward 回测（OOF）→ ACI 校准 → 正式训练 → results/models；每天：预测 → 扇面 → results/live`

## 前端规则

- `app/` 只做两件事：**读取** `results/`、`data/raw/` 并画图；**调用** `qqqnn` 里的函数（如 `pipeline`、`live`、`scorecard`）。
- 不在 `app/` 里写任何计算逻辑（指标、模型、数据处理）。需要新数字时，先在 `src/qqqnn/` 里加函数，再由页面调用。
- 前端只读，唯一例外是「本周走势」的「更新」按钮：由人点击，在后台运行 `candle-week --publish`（固定流程，不训练、不调参），只允许本机点。不得加自动触发，也不得加别的启动按钮。
- 归档模型：在 `configs/catalog.yaml` 把它移出 `active`，写上 `archived` 日期和原因。存档、权重和成绩文件都不移动、不删除。
- 日期统一用 `common.date_picker` 下拉；分页用 `archive.section`，只运行选中的那一页（`st.tabs` 会把隐藏的页也算一遍）。
- 修改 `app/views/` 或 `src/qqqnn/` 后要**重启前端**：Streamlit 的热重载不可靠，旧模块会被继续使用。

## 常见修改的标准步骤

**加一个特征**
1. 在 `features/market.py` 或 `macro.py` 用 `@feature("名称", [依赖序列], "中文说明")` 写函数，只用只看过去的运算
2. 依赖的数据序列不在 `configs/base.yaml` 里时，先加进去，并设置正确的 `lag_days`
3. 在 `configs/features.yaml` 放进合适的组（market / macro / policy）
4. `uv run pytest`（自动检查泄漏）→ `uv run qqq backtest --notes "加入 xxx"` → 对比评分卡 → 记入 DECISIONS.md

**加一个数据源**
1. 在 `data/sources.py` 写 `fetch_xxx(cfg, log)`，结果用 `store.save` 写入缓存，并注册到 `FETCHERS`
2. 在 `configs/base.yaml` 加配置；密钥通过 `config.secret("NAME")` 读取，并在 `.env.example` 里加空占位
3. 在 `features/build.py: load_panel` 里接入，明确「公布时间」的对齐方式

**加一个模型**
1. 新建 `models/xxx.py`，继承 `Model`，实现 `fit/predict`（输出 `p_up, p_crash, vol, p_up_std` 四列），用 `@register("xxx")` 注册
2. 在 `models/base.py: make_model` 的导入行加上模块；在 `configs/model.yaml` 加超参数
3. 训练循环里用 `tracker.log(kind="epoch", ...)` 记录进度，前端就能画出来
4. `uv run qqq backtest --model xxx` 对比；要替换主模型时改 `pipeline.MAIN_MODEL` 并登记 DECISIONS.md

**加一个前端图表**：数据计算放在 `src/qqqnn/`，图表放在对应页面或 `app/views/common.py`。新页面要在 `app/Home.py` 的 `st.navigation` 里登记。
页面写法：先给结论（一句话 + 大字卡片），再放图，术语和原始表格收进折叠栏；文案说人话。

**改验证切分**：只改 `configs/base.yaml` 的 `validation`；改动后之前的 experiments.csv 结果不再可比，要在 notes 和 DECISIONS.md 里注明。

## 常用命令

```bash
uv sync                          # 安装依赖（Python 3.12，torch < 2.10 以兼容 macOS 13）
uv run pytest                    # 测试（必须全部通过）
uv run ruff check .              # 代码检查
uv run qqq fetch                 # 更新数据
uv run qqq backtest --notes "…"  # 回测四个模型，写入 experiments.csv（--pool/--no-pool 切换多资产联合训练）
uv run qqq ablation              # 对照实验 A（市场+宏观）/ B（+政策）/ C（+隐变量 z）
uv run qqq compare-groups --add volume --add calendar   # 特征组对照：基线 / 逐个加入 / 全部加入
uv run qqq weekly-exp --arm W1G  # 逐周训练实验（W1 微调 / W1G +闸门 / W2 过拟合+污染 / W3 随机标签）
uv run qqq render --run <id> --format both   # 把逐周实验渲染成训练回放视频（需要 ffmpeg）
uv run qqq tune-gates --stage select  # 神经元开关比例调参（select → confirm，每段只能跑一次）
uv run qqq tune-arch --stage select   # 网络结构调参（预先登记的候选，select → confirm，每段只能跑一次）
uv run qqq mine                  # 自动挖因子：只用挖掘期筛选，写 configs/mined_features.yaml（组名 mined）
uv run qqq tune-dir              # 方向候选搜索（特征组 × 结构 × 损失），选段挑冠军、确认段验证，可断点续跑
uv run qqq model-card            # 训练一次主模型，写出「网络里都有什么、各占多少」（前端「模型里有什么」页）
uv run qqq daily                 # 每天流程（等同前端按钮）：复盘 → 本周未训练则重训 → 预测到本周最后一个交易日；--now 可模拟时间
uv run qqq weekly                # 强制重训一次再预测（等同 daily --retrain）
uv run qqq backfill --week 2026-12-07  # 事后补算某周没跑的日子 → results/backfill/（图上虚线，不算实盘成绩）
uv run qqq candle-week            # 每周更新，一条搞定：补行情 → 复盘走完的周 → 在用模型预测下周。做过的跳过，哪天运行都行；周一美东 9:30 前做才算实盘。等同页面的「更新」按钮，加 --publish 会把新存档推送到 GitHub
uv run qqq candle-fetch           # 重训前用：更新主资产与 11 个 ETF 的 5 分钟线（ETF 只作 K 线模型的训练样本）
uv run qqq candle-prepare 2026-12-11 --approve   # 生成 Kaggle 数据包与两个 Notebook（不上传）
uv run qqq candle-import <文件>    # 导入 candles-output.zip、kronos-output.zip 或 kronos-*.json，核对校验码
uv run qqq candle-predict 2026-12-11   # 单独给某个截止日做预测（平时用 candle-week）
uv run qqq candle-predict 2026-12-11 --model kronos_tuned   # 同上，用微调后的 Kronos，本机 CPU 即可
uv run qqq kronos-prepare <行情包校验码> 2026-12-11 --shapes <json> --approve   # 生成 Kronos 微调的 Notebook（不上传）
uv run qqq kronos-report <任务校验码>   # 微调版与原版成对比较 → reports/kronos-metrics.json
uv run qqq candle-review          # 单独复盘已走完的实盘周（平时用 candle-week）
uv run qqq app                   # 启动前端 http://localhost:8501
```

## 代码约定

- 标识符用英文，注释、文档、前端文案用中文
- 函数尽量是纯函数；配置通过参数 `cfg` 传入，不读全局状态
- 「目标资产自身」类特征一律依赖面板里的 `TARGET`，多资产训练才能正确替换；只想描述目标资产本身（不随多资产替换）的特征用 `MAIN`。
  代码里不写 `"QQQ"`：目标资产是 `configs/base.yaml` 的 `target.symbol`
- **不写死常量**：交易时段、阈值、路径、随机种子等一律放进 `configs/`（交易时段在 `market`，由 `data/calendar.py` 统一读出）
- 事件日历（FOMC、CPI、休市）在 `configs/events/`，CPI 来自 BLS（bls.gov 拒绝脚本访问，需在浏览器里取）
- 训练只用 CPU：网络太小，GPU 实测更慢（见 DECISIONS.md）；集成的各个种子用 `torch.func.vmap` 堆叠成一次训练
- 5 分钟数据：Alpaca 为主（`.env` 密钥），Yahoo 只补最近一段且不覆盖已有数据；FOMC 和休市日历每年年底补充下一年（`configs/events/`）
- 时间一律用美东时间、无时区的 `pandas.Timestamp`；周用「周一日期」标识，锚点用「该周最后一个交易日」
- 新代码要有类型标注；保持 `ruff check` 通过

## 复杂度预算

- **暂不引入**：扩散模型、专家混合、EWC、MAML、新闻 NLP、社交媒体抓取、MLflow、数据库、独立 JS 前端工程。需要时先在 DECISIONS.md 论证。
- 新增依赖或新的顶层模块，必须在 DECISIONS.md 写明理由和替代方案。
- 神经网络保持小容量（1–2 层、几十个神经元）。加大容量要有回测证据。

## 文档同步

- 方法论变化 → 更新 `docs/METHODOLOGY.md`
- 任何重要决定（换模型、改切分、加依赖、解锁保留集）→ 在 `docs/DECISIONS.md` 追加一条：日期 / 决定 / 原因 / 证据
- 阶段推进 → 更新本文件「当前阶段」
