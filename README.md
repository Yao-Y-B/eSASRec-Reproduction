# eSASRec 论文复现

复现 [RecSys 2025 论文 eSASRec](https://doi.org/10.1145/3705328.3759317) 的部分主实验。使用[作者代码](https://github.com/blondered/transformer_benchmark/tree/2b039927ceb4c7654131d7ac7c43ea124b49d240)和[作者预切分数据](https://disk.yandex.ru/d/v7yUTbJXYvd0kA)，独立复核 Top-10 推荐顺序和五项指标。

**接手租卡请先读 [AutoDL 两台机器操作说明](docs/autodl.md)**，再看 [9 次训练清单](jobs.csv) 和 [离线预算计算表](docs/budget.html)（下载后用浏览器打开）。全部训练放在云端。脚本不会租机、开关实例或扣款，开机后需先在平台设置定时关机。

## 目前进度

| 范围 | 已核验 | 论文自训配置 | 交接重点 |
|---|---:|---:|---|
| BeerAdvocate 时间切分 | 13 | 15 | 在同一张卡上重跑两模型各 3 个种子 |
| Kion 时间切分 | 2 | 15 | eSASRec 从头重训，保留原先 55 轮的阶段读数 |
| ML-20M 时间切分 | 1 | 15 | 补齐 SASRec+SS 和 eSASRec |
| Amazon 三个子集留一 | 6 | 12 | 已完成两种层配置和维度对照 |
| MovieLens 留一 | 2 | 12 | 已完成 ML-1M 核心对照 |
| **总计** | **24** | **69** | 若本轮 3 组主实验均通过验收，则为 27/69 |

另有 12 组补充实验。Kion 的 eSASRec 在第 55 轮因预算停止，第 40 轮最优，后续 15 轮未满早停耐心值 50。阶段 NDCG@10 为 0.168035，未计入 24 组。尚未对齐 HSTU 与 FuXi-α 等外部模型。论文计数按表 2、4、5 中每个模型和评估设置各一组。

## 快速开始

在任意有 Python 3.12 的机器上，先检查交接内容。下列命令仅需标准库，不会训练或下载数据。

~~~bash
git clone https://github.com/Yao-Y-B/eSASRec-Reproduction.git
cd eSASRec-Reproduction
python -B scripts/self_test.py
python scripts/handoff.py plan
~~~

上次单卡价 2.18 元/小时。新计划用一台双卡甲机跑 Kion 和 ML-20M 基线，一台单卡乙机跑 ML-20M eSASRec。甲机先完成主实验的卡顺序跑 6 次 BeerAdvocate。计划开机上限分别为 8 和 9.5 小时，按上轮价格共 55.59 元。ML-20M 速度来自估算，实际可用时间以平台和早停记录为准。

## 结果索引

- [论文 69 组逐项覆盖情况](analysis/coverage.md) 和 [论文与实测对照表](analysis/paper_comparison.csv)。空的 `run` 表示该组没有完整结果，`stage_` 为阶段读数。
- [37 条脱敏运行摘要](analysis/verified_runs.csv) 由每次独立复算记录生成，含 24 个主结果、12 个补充结果、1 个阶段结果。`fit_seconds` 是单进程拟合耗时，多个任务并行时不应直接相加估算租金。
- [数据切分核查](analysis/split_checks.csv)、[掩码实验](analysis/mask_diagnostic.csv)、[历史长度分组](analysis/by_history.csv)、[Amazon 维度对照](analysis/amazon_dimensions.csv)。
- [参考环境](references/cloud_versions.json)、[三份数据校验值](references/splits.json) 和 [论文数值摘录](references/paper_tables.csv)。

BeerAdvocate 同一测试集上，SASRec+SS 与 eSASRec 的 NDCG@10 分别为 0.03856 和 0.06260，Coverage@10 分别为 0.80% 和 7.93%。主对照同时改变层结构与键填充掩码。该结果来自单个种子，不能直接推断其他数据集上的效果。

## 文件边界

本仓库只收录交接代码、配置清单和聚合统计。作者实现固定在提交 `2b039927ceb4c7654131d7ac7c43ea124b49d240`，准备脚本将其独立克隆到 `upstream/`，遵循其 [Apache-2.0 许可](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/LICENSE)。使用数据前请核对原数据集的适用条件。原始数据、权重、逐用户推荐、个人信息、登录信息、课程报告和幻灯片均不随仓库发布。请保留 `.gitignore`，不要强制提交训练目录或云主机的完整日志。
