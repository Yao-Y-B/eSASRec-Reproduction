# eSASRec 论文实验覆盖与复核记录

表 2、表 4 和表 5 的作者自训结果共 69 组。每种模型在每种评测条件下计一组。已复核 24 组，其中云端新增 20 组。另做 12 组对照，涉及掩码、模型类、早停、硬件和嵌入维度。复核指训练和评价记录通过检查，指标与论文的偏差见[逐组数据](paper_comparison.csv)。

| 论文表格 | 已复核 | 主仓库剩余 | 外部适配 | 共计 |
|---|---:|---:|---:|---:|
| 表 2 时间切分 | 16 | 23 | 6 | 45 |
| 表 4 Amazon 留一 | 6 | 0 | 6 | 12 |
| 表 5 MovieLens 留一 | 2 | 4 | 6 | 12 |
| 合计 | 24 | 27 | 18 | 69 |

因预算提前结束的训练按已完成轮次中验证最优的权重评估，以下结果为阶段读数。

- Kion-C-32-01 累计 55 轮，最优第 40 轮，NDCG@10 0.168035，覆盖率 26.923%。

论文见[主表与附录](https://arxiv.org/pdf/2508.06450#page=4)。表内链接对应固定版本的实验配置。

## 数据切分核验

三份 statistics.csv 的用户数、物品数、交互数与平均序列长度均与论文表 1 一致。原始过滤过程未重复执行。按作者预切分文件逐行检查的结果见[切分检查表](split_checks.csv)。以下差额等于表 1 交互数减去训练、测试行数之和。

| 数据集 | 测试首日 | 训练行数 | 测试行数 | 差额 | 测试用户 |
|---|---|---:|---:|---:|---:|
| beeradvocate_r | 2011-11-13 | 1452011 | 41892 | 5066 | 3295 |
| kion_r | 2021-08-09 | 4344877 | 520778 | 244252 | 151574 |
| ml_20m | 2015-01-31 | 19820002 | 54522 | 125739 | 1944 |

三套时间切分的训练时间严格早于测试。八套切分的测试用户和物品均在训练中出现过，训练与测试没有重复的用户物品对。留一评测的 ML-1M、ML-20M 分别有 2,544 和 28,533 位用户的两侧末次事件同一时间，沿用作者划分。Amazon 的时间字段为顺序编码。

## 结果解读

BeerAdvocate 的 13 组公开配置已复核。NDCG@10 相对原表的绝对偏差不超过 5% 的有 8 组，两项同时满足的有 5 组。5% 仅用于描述复现偏差，并非论文设定的通过标准。其他配置的结果如实保留。

Amazon 逐用户留一的主结果按 YAML 指定的 256 维训练，另附 [64 维对照](amazon_dimensions.csv)。下一轮应优先补足 Kion 的早停训练并检查偏差，再按剩余主仓库配置和两类外部模型扩展。

### 表 2　BeerAdvocate，60 天，NDCG@10 与 Coverage@10

| 编号 | 模型或变体 | 状态 | 配置或来源 | 重点 |
|---|---|---|---|---|
| T2-BA-01 | 七天热门榜 | 已复核 | [baselines · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/beeradvocate_r/baselines.yaml) | BA-P-NA-01，NDCG 0.057532（+0.06%），覆盖率 0.140% |
| T2-BA-02 | 原始 SASRec | 已复核 | [baselines · 第 2 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/beeradvocate_r/baselines.yaml) | BA-A-32-01，NDCG 0.027204（+22.54%），覆盖率 0.859% |
| T2-BA-03 | HSTU | 外部适配 | [官方模型](https://github.com/meta-recsys/generative-recommenders) | 先核对切分、规模、评分和候选集 |
| T2-BA-04 | FuXi-α | 外部适配 | [官方模型](https://github.com/USTC-StarTeam/FuXi-alpha) | 先核对切分、规模、评分和候选集 |
| T2-BA-05 | SASRec+SS | 已复核 | [layer_and_losses · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/beeradvocate_r/layer_and_losses.yaml) | BA-B-32-01，NDCG 0.038564（+1.22%），覆盖率 0.796% |
| T2-BA-06 | eSASRec | 已复核 | [layer_and_losses · 第 2 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/beeradvocate_r/layer_and_losses.yaml) | BA-C-32-01，NDCG 0.062600（-3.69%），覆盖率 7.934% |
| T2-BA-07 | LiGR + gBCE | 已复核 | [layer_and_losses · 第 3 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/beeradvocate_r/layer_and_losses.yaml) | BA-D-32-01，NDCG 0.065795（+4.60%），覆盖率 6.741% |
| T2-BA-08 | 混合负采样 | 已复核 | [negatives · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/beeradvocate_r/negatives.yaml) | BA-Mixed-32-01，NDCG 0.057519（-5.08%），覆盖率 7.975% |
| T2-BA-09 | 混合负采样 + LogQ | 已复核 | [negatives · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/beeradvocate_r/negatives.yaml) | BA-LogQ-32-01，NDCG 0.066740（-3.27%），覆盖率 2.613% |
| T2-BA-10 | 批内负采样 | 已复核 | [negatives · 第 2 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/beeradvocate_r/negatives.yaml) | BA-InBatch-32-01，NDCG 0.052180（+68.32%），覆盖率 3.490% |
| T2-BA-11 | DenseAA + SS | 已复核 | [training_obj · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/beeradvocate_r/training_obj.yaml) | BA-DenseAA-32-01，NDCG 0.061726（-2.79%），覆盖率 3.676% |
| T2-BA-12 | AllAction + SS | 已复核 | [training_obj · 第 2 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/beeradvocate_r/training_obj.yaml) | BA-AllAction-32-01，NDCG 0.030953（+3.18%），覆盖率 0.203% |
| T2-BA-13 | NextAction + SS | 已复核 | [training_obj · 第 3 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/beeradvocate_r/training_obj.yaml) | BA-NextAction-32-01，NDCG 0.035784（-15.40%），覆盖率 0.601% |
| T2-BA-14 | BERT4Rec + SS | 已复核 | [training_obj · 第 4 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/beeradvocate_r/training_obj.yaml) | BA-BERT4Rec-32-01，NDCG 0.058010（+3.40%），覆盖率 5.561% |
| T2-BA-15 | DenseAA + gBCE | 已复核 | [mixing · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/beeradvocate_r/mixing.yaml) | BA-DenseGBCE-32-01，NDCG 0.060680（+5.35%），覆盖率 4.765% |

### 表 2　Kion，14 天，NDCG@10 与 Coverage@10

| 编号 | 模型或变体 | 状态 | 配置或来源 | 重点 |
|---|---|---|---|---|
| T2-KI-01 | 七天热门榜 | 已复核 | [baselines · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/kion_r/baselines.yaml) | Kion-P-NA-01，NDCG 0.142019（+0.01%），覆盖率 0.345% |
| T2-KI-02 | 原始 SASRec | 待扩展 | [baselines · 第 2 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/kion_r/baselines.yaml) | BCE，1 个负例 |
| T2-KI-03 | HSTU | 外部适配 | [官方模型](https://github.com/meta-recsys/generative-recommenders) | 先核对切分、规模、评分和候选集 |
| T2-KI-04 | FuXi-α | 外部适配 | [官方模型](https://github.com/USTC-StarTeam/FuXi-alpha) | 先核对切分、规模、评分和候选集 |
| T2-KI-05 | SASRec+SS | 已复核 | [layer_and_losses · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/kion_r/layer_and_losses.yaml) | Kion-B-32-01，NDCG 0.150360（+0.44%），覆盖率 2.968% |
| T2-KI-06 | eSASRec | 预算内部分训练 | [layer_and_losses · 第 2 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/kion_r/layer_and_losses.yaml) | Kion-C-32-01，第 40 轮权重，训练至第 55 轮，阶段 NDCG 0.168035，覆盖率 26.923% |
| T2-KI-07 | LiGR + gBCE | 待扩展 | [layer_and_losses · 第 3 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/kion_r/layer_and_losses.yaml) | 温度 0.75 |
| T2-KI-08 | 混合负采样 | 待扩展 | [negatives · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/kion_r/negatives.yaml) | 比例 0.6，关闭 LogQ |
| T2-KI-09 | 混合负采样 + LogQ | 待扩展 | [negatives · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/kion_r/negatives.yaml) | 比例 0.6，开启 LogQ |
| T2-KI-10 | 批内负采样 | 待扩展 | [negatives · 第 2 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/kion_r/negatives.yaml) | 关闭 LogQ |
| T2-KI-11 | DenseAA + SS | 待扩展 | [training_obj · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/kion_r/training_obj.yaml) | DenseAA-7-days+LiGR+SS |
| T2-KI-12 | AllAction + SS | 待扩展 | [training_obj · 第 2 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/kion_r/training_obj.yaml) | AllAction-14-days+LiGR+SS |
| T2-KI-13 | NextAction + SS | 待扩展 | [training_obj · 第 3 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/kion_r/training_obj.yaml) | NextAction+LiGR+SS |
| T2-KI-14 | BERT4Rec + SS | 待扩展 | [training_obj · 第 4 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/kion_r/training_obj.yaml) | 核对双向注意力与掩码目标 |
| T2-KI-15 | DenseAA + gBCE | 待扩展 | [mixing · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/kion_r/mixing.yaml) | DenseAA-30-days+LiGR+gBCE-0.75 |

### 表 2　ML-20M，60 天，NDCG@10 与 Coverage@10

| 编号 | 模型或变体 | 状态 | 配置或来源 | 重点 |
|---|---|---|---|---|
| T2-ML-01 | 七天热门榜 | 已复核 | [baselines · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/ml_20m/baselines.yaml) | ML20-P-NA-01，NDCG 0.167116（+0.01%），覆盖率 0.617% |
| T2-ML-02 | 原始 SASRec | 待扩展 | [baselines · 第 2 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/ml_20m/baselines.yaml) | BCE，1 个负例 |
| T2-ML-03 | HSTU | 外部适配 | [官方模型](https://github.com/meta-recsys/generative-recommenders) | 先核对切分、规模、评分和候选集 |
| T2-ML-04 | FuXi-α | 外部适配 | [官方模型](https://github.com/USTC-StarTeam/FuXi-alpha) | 先核对切分、规模、评分和候选集 |
| T2-ML-05 | SASRec+SS | 待扩展 | [layer_and_losses · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/ml_20m/layer_and_losses.yaml) | 检查标准层类名大小写 |
| T2-ML-06 | eSASRec | 待扩展 | [layer_and_losses · 第 2 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/ml_20m/layer_and_losses.yaml) | 核对键填充掩码 |
| T2-ML-07 | LiGR + gBCE | 待扩展 | [layer_and_losses · 第 3 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/ml_20m/layer_and_losses.yaml) | 温度 0.75 |
| T2-ML-08 | 混合负采样 | 待扩展 | [negatives · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/ml_20m/negatives.yaml) | 比例 0.6，关闭 LogQ |
| T2-ML-09 | 混合负采样 + LogQ | 待扩展 | [negatives · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/ml_20m/negatives.yaml) | 比例 0.6，开启 LogQ |
| T2-ML-10 | 批内负采样 | 待扩展 | [negatives · 第 2 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/ml_20m/negatives.yaml) | 关闭 LogQ |
| T2-ML-11 | DenseAA + SS | 待扩展 | [training_obj · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/ml_20m/training_obj.yaml) | DenseAA-30-days+LiGR+SS |
| T2-ML-12 | AllAction + SS | 待扩展 | [training_obj · 第 2 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/ml_20m/training_obj.yaml) | AllAction-60-days-Causal+LiGR+SS |
| T2-ML-13 | NextAction + SS | 待扩展 | [training_obj · 第 3 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/ml_20m/training_obj.yaml) | NextAction-causal+LiGR+SS |
| T2-ML-14 | BERT4Rec + SS | 待扩展 | [training_obj · 第 4 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/ml_20m/training_obj.yaml) | 核对双向注意力与掩码目标 |
| T2-ML-15 | DenseAA + gBCE | 待扩展 | [mixing · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/ml_20m/mixing.yaml) | DenseAA-30-days+LiGR+gBCE-0.75 |

### 表 4　Beauty，Recall@10 与 NDCG@10

| 编号 | 模型或变体 | 状态 | 配置或来源 | 重点 |
|---|---|---|---|---|
| T4-BE-01 | HSTU | 外部适配 | [官方模型](https://github.com/meta-recsys/generative-recommenders) | 按用户留一，核对验证用户、标签与同时间戳排序 |
| T4-BE-02 | FuXi-α | 外部适配 | [官方模型](https://github.com/USTC-StarTeam/FuXi-alpha) | 按用户留一，核对验证用户、标签与同时间戳排序 |
| T4-BE-03 | SASRec+SS | 已复核 | [s3_vanilla · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/loo/s3_vanilla.yaml) | Beauty-B-32-01，NDCG 0.049068（-7.42%），Recall 0.081350 |
| T4-BE-04 | eSASRec | 已复核 | [s3_beauty_ligr · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/loo/s3_beauty_ligr.yaml) | Beauty-C-32-01，NDCG 0.044176（-15.05%），Recall 0.078481 |

### 表 4　Sports，Recall@10 与 NDCG@10

| 编号 | 模型或变体 | 状态 | 配置或来源 | 重点 |
|---|---|---|---|---|
| T4-SP-01 | HSTU | 外部适配 | [官方模型](https://github.com/meta-recsys/generative-recommenders) | 按用户留一，核对验证用户、标签与同时间戳排序 |
| T4-SP-02 | FuXi-α | 外部适配 | [官方模型](https://github.com/USTC-StarTeam/FuXi-alpha) | 按用户留一，核对验证用户、标签与同时间戳排序 |
| T4-SP-03 | SASRec+SS | 已复核 | [s3_vanilla · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/loo/s3_vanilla.yaml) | Sports-B-32-01，NDCG 0.029284（-5.54%），Recall 0.049748 |
| T4-SP-04 | eSASRec | 已复核 | [s3_sports_ligr · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/loo/s3_sports_ligr.yaml) | Sports-C-32-01，NDCG 0.028427（-11.17%），Recall 0.050817 |

### 表 4　Toys，Recall@10 与 NDCG@10

| 编号 | 模型或变体 | 状态 | 配置或来源 | 重点 |
|---|---|---|---|---|
| T4-TO-01 | HSTU | 外部适配 | [官方模型](https://github.com/meta-recsys/generative-recommenders) | 按用户留一，核对验证用户、标签与同时间戳排序 |
| T4-TO-02 | FuXi-α | 外部适配 | [官方模型](https://github.com/USTC-StarTeam/FuXi-alpha) | 按用户留一，核对验证用户、标签与同时间戳排序 |
| T4-TO-03 | SASRec+SS | 已复核 | [s3_vanilla · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/loo/s3_vanilla.yaml) | Toys-B-32-01，NDCG 0.055179（-4.86%），Recall 0.087581 |
| T4-TO-04 | eSASRec | 已复核 | [s3_toys_ligr · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/loo/s3_toys_ligr.yaml) | Toys-C-32-01，NDCG 0.048701（-9.81%），Recall 0.082623 |

### 表 5　ML-1M，Recall@10 与 NDCG@10

| 编号 | 模型或变体 | 状态 | 配置或来源 | 重点 |
|---|---|---|---|---|
| T5-M1-01 | HSTU | 外部适配 | [官方模型](https://github.com/meta-recsys/generative-recommenders) | 按用户留一，核对验证用户、标签与同时间戳排序 |
| T5-M1-02 | FuXi-α | 外部适配 | [官方模型](https://github.com/USTC-StarTeam/FuXi-alpha) | 按用户留一，核对验证用户、标签与同时间戳排序 |
| T5-M1-03 | SASRec+SS | 已复核 | [ml_1m · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/loo/ml_1m.yaml) | ML1-B-32-01，NDCG 0.168078（+0.05%），Recall 0.296125 |
| T5-M1-04 | eSASRec | 已复核 | [ml_1m · 第 2 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/loo/ml_1m.yaml) | ML1-C-32-01，NDCG 0.179480（+1.40%），Recall 0.314011 |

### 表 5　ML-20M，Recall@10 与 NDCG@10

| 编号 | 模型或变体 | 状态 | 配置或来源 | 重点 |
|---|---|---|---|---|
| T5-M20-01 | HSTU | 外部适配 | [官方模型](https://github.com/meta-recsys/generative-recommenders) | 按用户留一，核对验证用户、标签与同时间戳排序 |
| T5-M20-02 | FuXi-α | 外部适配 | [官方模型](https://github.com/USTC-StarTeam/FuXi-alpha) | 按用户留一，核对验证用户、标签与同时间戳排序 |
| T5-M20-03 | SASRec+SS | 待扩展 | [ml_20m · 第 1 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/loo/ml_20m.yaml) | 按用户留一，核对验证用户、标签与同时间戳排序 |
| T5-M20-04 | eSASRec | 待扩展 | [ml_20m · 第 3 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/loo/ml_20m.yaml) | 按用户留一，核对验证用户、标签与同时间戳排序 |

### 表 5　ML-20M-Large，8 层，Recall@10 与 NDCG@10

| 编号 | 模型或变体 | 状态 | 配置或来源 | 重点 |
|---|---|---|---|---|
| T5-L8-01 | HSTU | 外部适配 | [官方模型](https://github.com/meta-recsys/generative-recommenders) | 8 层配置，优先试跑峰值显存 |
| T5-L8-02 | FuXi-α | 外部适配 | [官方模型](https://github.com/USTC-StarTeam/FuXi-alpha) | 8 层配置，优先试跑峰值显存 |
| T5-L8-03 | SASRec+SS | 待扩展 | [ml_20m · 第 2 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/loo/ml_20m.yaml) | 8 层配置，优先试跑峰值显存 |
| T5-L8-04 | eSASRec | 待扩展 | [ml_20m · 第 4 项](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/loo/ml_20m.yaml) | 8 层配置，优先试跑峰值显存 |

## 另行记录的范围

- [本机主结果](./comparison.csv)和[关闭掩码的补充组](./mask_diagnostic.csv)保留在原目录。补充组不作为第二个随机种子。
- 表 1 已核对三个数据集的统计及切分边界。表 3 记录训练设置，若要重做超参数选择，还需另外执行搜索及模型专属参数调试。
- 图 1 使用 Beauty 留一结果和引用的文献数据。图 2 使用 Kion 上的质量与覆盖率，需核对图中所用候选集。仅引用他人论文的数值单独标注来源。
- [负采样配置](https://github.com/blondered/transformer_benchmark/blob/2b039927ceb4c7654131d7ac7c43ea124b49d240/configs/paper/beeradvocate_r/negatives.yaml)在三套主实验上各有 10 种参数组合，每套有 3 种列入表 2。若全跑这些配置，合计再增加 21 组，不计入 69。
- 作者在论文第 4.2 节说明曾省略部分效果下降的组合，未披露的探索试验无法凭公开结果逐项还原。
- [作者列出的配套仓库](https://anonymous.4open.science/r/hstu_benchmark-4530)本次检查跳转后返回 404。可读的[HSTU](https://github.com/meta-recsys/generative-recommenders)和[FuXi-α](https://github.com/USTC-StarTeam/FuXi-alpha)原始实现仍需适配本论文的切分与评估。
