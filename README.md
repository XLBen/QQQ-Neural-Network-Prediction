# QQQ 神经网络预测

每周五收盘后，用历史数据训练的神经网络预测 QQQ **下一周**的走势：

- 下周上涨概率、下周波动率、下周大跌（跌幅超过 3%）概率
- 一张「虚化」的 **5 分钟分时概率扇面图**：越模糊的地方，代表模型越不确定
- 每周复盘预测与实际的偏差，并据此自我校准（ACI 自适应扇面宽度）

配套一个 Streamlit 前端，可以实时查看训练过程、回测评分、本周预测与实际走势的叠加对比。

> 本项目是研究和学习用途，不构成任何投资建议。

## 快速开始

```bash
uv sync                 # 安装依赖（Python 3.12）
cp .env.example .env    # 可选：填入 Alpaca 密钥（P3 阶段才需要）
uv run qqq fetch        # 下载数据到 data/raw/
uv run qqq weekly       # 训练并生成本周预测
uv run qqq app          # 打开前端
```

前端的「本周预测」页上也有按钮，周末点一下即可加入新一周数据并预测下一周。

## 文档

- [docs/METHODOLOGY.md](docs/METHODOLOGY.md)：方法论，说明为什么这样设计
- [docs/DECISIONS.md](docs/DECISIONS.md)：决策日志
- [CLAUDE.md](CLAUDE.md)：修改本项目时必须遵守的规则（对人同样适用）
