# 交接文档（2026-12-10）

给接手这个项目的人（或 AI）。先读这份，再读 `CLAUDE.md`（规则）、`docs/METHODOLOGY.md`（方法）、`docs/DECISIONS.md`（每个决定的理由和证据）。

## 1. 项目现在是什么样

每个交易日收盘后，用神经网络预测 QQQ 到**本周最后一个交易日**收盘（周五收盘后则预测**下一整周**）：
上涨概率、波动率、大跌（跌超 3%）概率，再画成 5 分钟级的概率扇面图。模型**每周重训一次**，一周内每天用同一个模型出预测。

- 主模型 `mlp_har`：带输入闸门和隐藏层剪枝的小型多任务神经网络（32→16），波动率再与 HAR 模型各占一半。
- 12 个 ETF 联合训练，测试只在 QQQ 上做；隐变量 z 和 ACI 用样本外偏差自我校准。
- 前端：Streamlit，`uv run qqq app` → http://localhost:8501。

## 0. 交接时的中断状态（先看这里）

- 2026-12-10 美东下午，第一份每日预测（用 12-09 收盘数据，预测到 12-11 周五收盘）**跑到约 1/3 时被手动停止**，
  因为要换到另一台电脑。没有生成任何存档：`results/live/` 是空的，`results/models/` 不存在（还没有训练好的模型包）。
- 回测、调参都已跑完，结果在 `results/experiments.csv`、`results/gate_tuning.json`、`docs/DECISIONS.md`。
- **在新电脑上接着做**：

  ```bash
  git clone https://github.com/XLBen/QQQ-Neural-Network-Prediction.git && cd QQQ-Neural-Network-Prediction
  uv sync
  # 手动把旧电脑的 .env 拷过来（不要经过 GitHub！），或者按 .env.example 重新填 Alpaca 密钥
  uv run qqq fetch          # data/ 不入库，新电脑要重新下载（日线很快；Alpaca 5 分钟历史从 2016 年起，要几分钟）
  uv run pytest             # 应该全部通过
  uv run qqq daily          # 生成预测：本周第一次会先重训（20–25 分钟），之后每天约 1 分钟
  uv run qqq app            # 打开前端，在「预测」页检查图和卡片
  ```

  `qqq daily` 只预测「最近一个已收盘的交易日」。错过的日子不会补，这是故意的：补出来的不算真正的事前预测。
- **前端的「预测」「往期记录」页按每日预测改写过，但还没有真实存档可以在浏览器里检查**，第一份预测生成后请看一遍。

### 关于 GPU

- 现在的代码**只用 CPU**，没有把张量放到 GPU 上：网络很小（32→16，几千个参数，batch 64），放上 GPU 来回拷贝的开销比计算还大，
  通常更慢。
- 真正决定速度的是 **CPU 核数**：回测按「折 × 模型」分给多个进程并行（`configs/base.yaml: compute.workers: auto` = 核数 − 1）。
  新电脑核越多，回测和每周重训越快。
- 如果真想试 GPU：要在 `models/nn.py` 里加 device 处理，并且先用 `qqq backtest` 证明结果一致、确实更快，再登记到 DECISIONS.md。
- `pyproject.toml` 里 `torch<2.10` 是为了兼容 macOS 13；Linux / Windows 上同样能装。

## 2. 每天怎么用

```bash
uv sync                 # 第一次：安装依赖（Python 3.12）
cp .env.example .env    # 填 Alpaca 密钥（5 分钟数据）；没有也能跑，只是少了日内数据
uv run qqq daily        # 收盘后（美东 16:15 以后）运行一次
uv run qqq app          # 打开前端看结果；页面上的「生成预测」按钮等同 qqq daily
```

`qqq daily` 做的事：下载数据 → 复盘已到目标日的旧预测 → 本周还没训练就重训（回测 + 正式训练，约 20–25 分钟，
模型存到 `results/models/<截止日>/bundle.pkl`，不入库）→ 预测 → 存档到 `results/live/<预测日>/`（不可修改）。
本周已训练过时只需 1 分钟左右。

## 3. 这一轮（P4.5–P4.7）做了什么

按时间顺序，详细证据都在 DECISIONS.md：

1. **前端改版**：分组导航（看预测 / 研究 / 运行），页面先给结论卡片再给图。
2. **加大网络容量的对照**：更宽、更深都更差，保持 32→16。
3. **HAR 波动模型**：波动误差 0.335 → 0.326，主模型改为 `mlp_har`。
4. **模型结构卡片**（`qqq model-card`，前端「模型里有什么」）：每个输入、每个神经元的作用和占比。
5. **方向攻关实验**：预先登记的 7 个候选，确认期（2019–2023）没有一个打败「永远猜涨」，保留集没有打开。
   候选模型代码已删除，结果在 `results/direction_study.json`，前端成绩单页可看。
6. **扇面中线加入历史漂移规律**（隔夜跳空、星期几等，收缩估计）、典型走法（示意）。
7. **改为每天预测、每周重训**（用户要求）：
   - 训练样本改为日度：每个交易日一行，标签 = 当天收盘 → 目标日收盘；新特征 `days_left`；日历特征改为「目标期内是否有」。
   - 目标日只用交易所规则日历推算（`calendar.target_ends`）。
   - 切分的 embargo / 验证集按 5 行 = 1 周换算；**方向命中率只看「周五 → 下周五」互不重叠的自然周**（`dir_hit_wk`）。
   - 波动按 sqrt(剩余天数/5) 换算成 5 天等效再学（`models/base.py: horizon_scale`），否则 HAR 分不清 1 天和 5 天。
   - 删除了周中更新（被每天预测取代）、旧存档（一次性例外，已登记）、旧训练记录。
8. **神经元开关比例调参**（预先登记）：L1 = 0.2 时只开着约 1/3 的输入层神经元，选择期最好，
   但确认期整周命中率只**追平**永远猜涨（58.8% 对 58.8%），按规则不采用，保留现行配置 (L1 0.05, 剪枝 0.1)。
9. 修复 `.gitignore`：原来的 `data/` 把 `src/qqqnn/data/` 也忽略了，这个包之前从没上传过，现在补上。

## 4. 关键数字（2013–2023 样本外，日度样本，现行配置）

| 指标 | 主模型 | 对比 |
|---|---|---|
| 整周方向命中率（573 个周五 → 下周五） | 56.5% | 永远猜涨 59.0% → **方向没有预测力** |
| 波动误差（对数，越小越好） | 0.509 | 简单外推 0.580、梯度提升树 0.511 |
| 完整一周的波动误差 | 0.334 | 周度样本时 0.331 |
| 大跌预警 AUC | 0.729 | 0.5 = 瞎猜 |

结论：**波动和大跌预警有用，方向判断没用**。用户的目标「方向命中率稳定 59–61%、必须比永远猜涨高」目前没有达到，
两次预先登记的实验都没通过。不要靠这个模型判断涨跌。

## 5. 待办与可以接着做的

- **是否改用调参冠军 (L1 0.2, 剪枝 0.1)**：它在两段时间里大跌预警和 Brier 都略好，方向追平基准。
  这属于看过结果后的新决定，要先在 DECISIONS.md 登记理由，再改 `configs/model.yaml` 的 `mlp.gates`，再跑 `qqq backtest`。
- **P5**：冠军/挑战者影子模式、漂移检测（见 METHODOLOGY 路线图）。
- **实盘记录**：从第一份成功的每日预测开始积累（交接时还没有），`results/live/`。攒够几十个整周后看「往期记录」页的实盘命中率和区间覆盖率。
- 每年年底补充下一年的 FOMC、CPI、休市日历（`configs/events/`）。
- `fan/intraday.py` 里有 pandas 的 `DatetimeIndex.weekday` 弃用警告，将来升级 pandas 前改成 `day_of_week`。
- 旧的 `experiments.csv` 行是周度样本，和 2026-12-10 之后的日度行不可比（日度行有 `dir_hit_wk` 列）。

## 6. 一定要遵守的

- 铁律见 `CLAUDE.md`：不用未来信息、不打乱时间、保留集（2024 起）只能打开一次且要先登记、预测存档不可改、改模型要回测并登记。
- **仓库是公开的**：密钥只放 `.env`，提交前搜一下有没有密钥。
- 每次改动后 `uv run pytest` 和 `uv run ruff check .` 必须全部通过。
- 改了 `src/` 或 `app/ui.py` 要重启前端。

## 7. 目录速览

```
src/qqqnn/pipeline.py     所有流程：run_backtest、train_bundle（每周重训）、run_daily（每天预测）、run_gate_tuning、前端汇总
src/qqqnn/live.py         每天的存档与复盘
src/qqqnn/data/calendar.py 交易日历、目标日（target_ends）
src/qqqnn/targets.py      make_targets（周度）、make_targets_daily（日度）
src/qqqnn/models/         nn.py（神经网络+闸门）、har.py（主模型）、base.py（horizon_scale）、online.py（逐周实验，只用于视频）
app/pages/forecast.py     「预测」页：按天选，同一周之前的预测画成淡黄线
results/                  experiments.csv、direction_study.json、gate_tuning.json、live/（入库）；runs/、models/、videos/（不入库）
```
