# AutoDL 接力操作说明

目标是三组完整的时间切分对照，加上三对跨种子重复。两台机器共三张 RTX 4090（每张 24 GB），每个训练进程使用一张卡。云端运行，无需本地 GPU。建议先在电脑上读完第 1～3 节再租卡。

## 1. 核对租金和最晚关机时间

| 实例 | 任务 | 按上轮价格 | 开机上限 | 最多租金 |
|---|---|---:|---:|---:|
| 甲机 A，双卡 | 卡 0 重训 Kion-C，卡 1 跑 ML20-B。先完成的卡再顺序跑 BA 三对重复 | 4.36 元/小时 | 8 小时 | 34.88 元 |
| 乙机 B，单卡 | 卡 0 跑 ML20-C | 2.18 元/小时 | 9.5 小时 | 20.71 元 |

同一时间起算，两台最多 55.59 元，按 60 元上限留 4.41 元余量。开机配置、下载和回传也计费。若单价改变，先下载 [预算计算表](budget.html) 重新核算。ML-20M 仅有热门榜实测，神经网络耗时尚待校准。7～10 小时为排期目标。

**开机时立刻设置两台实例各自的定时关机。** 按首台开机时刻统一计算，例如果上午 8 点开始，甲机最晚 16 点关机，乙机最晚 17 点 30 分关机。脚本的 `--off` 仅在每轮结束时判断是否需要提前约 30 分钟停止训练，不能代替平台定时关机。完成后立即关机并在控制台核对状态。参考 [计费规则](https://www.autodl.com/docs/price/) 和 [关机说明](https://www.autodl.com/docs/save_money/)。

## 2. 两台都做一次的环境准备

建议 Ubuntu 22.04，Python 3.12，PyTorch 2.6.0 CUDA 12.4，RecTools 0.13.0，PyTorch Lightning 2.5.1。使用空的新目录。若机器无法连接 GitHub 或作者数据站，先从能访问的机器准备副本，避免在付费时段反复下载。不要把租机密码或密钥贴到 GitHub。

~~~bash
cd /root/autodl-tmp
git clone https://github.com/Yao-Y-B/eSASRec-Reproduction.git
cd eSASRec-Reproduction
python --version
python -B scripts/self_test.py
python scripts/handoff.py plan
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-repro.txt
python -m pip check
python -c "import torch,rectools,pytorch_lightning; print(torch.__version__,torch.cuda.device_count()); assert torch.cuda.is_available()"
~~~

核对甲机可见 2 张卡、乙机可见 1 张卡。重连后要重新进入项目目录、执行 `source .venv/bin/activate`。如使用已配好的独立环境，可以略过创建与安装，先核对 [参考版本](../references/cloud_versions.json) 和 `pip check`。

## 3. 准备代码与数据

两台机器在各自的仓库根目录执行对应的一条命令。脚本克隆固定版本的上游代码，检查压缩包与六份目标文件的 SHA-256，仅解压所需的训练和测试 CSV。

~~~bash
# 仅甲机，下载 Kion、ML-20M、BeerAdvocate
python scripts/prepare.py A
~~~
~~~bash
# 仅乙机，只下载 ML-20M
python scripts/prepare.py B
~~~

下载受限时，从[作者公开目录](https://disk.yandex.ru/d/v7yUTbJXYvd0kA)获取原始 ZIP 文件。甲机需要 `kion_r.zip`、`ml_20m.zip` 和 `beeradvocate_r.zip`，乙机只需 `ml_20m.zip`。组内已有相同压缩包且符合数据使用条件时，可直接放在项目下的 `data_audit/`，保留文件名，重新执行准备命令。仅验证缓存用 `python scripts/prepare.py A --verify-only`。校验失败请重新获取对应文件，勿跳过检查。

若上游克隆受限，可从已有固定提交的工作区执行 `git -C upstream bundle create ../author.bundle --all`，在云端项目根目录执行下列命令后再运行准备脚本。仅使用来源可信的作者仓库副本。

~~~bash
git clone author.bundle upstream
git -C upstream checkout --detach 2b039927ceb4c7654131d7ac7c43ea124b49d240
~~~

## 4. 启动与监控

先确认平台定时关机。以下命令会读取你设置的**绝对关机时刻**，使用 UTC+8 和 24 小时制，跨午夜时记得修改日期。每台只执行相应的一段。首次启动后检查是否正常写入日志，避免空转。

~~~bash
# 甲机
read -rp '甲机关机时刻 YYYY-MM-DDTHH:MM  ' OFF
nohup python -u scripts/handoff.py run A --off "$OFF" > logs/host-A.log 2>&1 &
tail -f logs/host-A.log
~~~

~~~bash
# 乙机
read -rp '乙机关机时刻 YYYY-MM-DDTHH:MM  ' OFF
nohup python -u scripts/handoff.py run B --off "$OFF" > logs/host-B.log 2>&1 &
tail -f logs/host-B.log
~~~

`Ctrl+C` 退出日志查看。可用 `nvidia-smi` 检查进程。训练明细见 `runs/<编号>/run.log` 和 `epochs.csv`，启动及重载错误见 `logs/<编号>.log`。用 `python scripts/handoff.py summary` 查看本机验证进度。只有一台机器的输出时，另一台任务会显示 pending。

**时间检查**　用前三轮秒数中位数乘以剩余轮数，再预留 30 分钟验证和回传。Kion-C 上次均值为每轮 215 秒。ML20-B、ML20-C 暂估 208 秒和 253 秒。参考 95、80、80 轮，实际均最多 100 轮，验证损失连续 50 轮未改善则早停。若某个主实验超时，该结果单列，优先保留已完成的主对照。甲机剩余训练窗口不足 20 分钟时不再启动下一对。单个任务的耗时仍可能越过估算。

**实验编号**　[清单](../jobs.csv) 中 B 为 SASRec+SS，C 为 eSASRec。Kion-C-32-01 在第 55 轮中断，仅保存第 40 轮最佳权重，因此新任务 Kion-C-32-02 从头训练。BA 使用种子 32、42、52，依次训练两模型。统一批量 128、学习率 0.001、负样本数 256，BA 耐心值 10。保存每组实际 YAML。手动单组训练可用 `plan` 打印的参数，需另行运行第 5 节的两条验证命令并控制使用时长。

**异常后重试**　先确认旧进程已退出。已验证的完整结果会跳过。阶段结果、失败和未完成目录均不覆盖。先查看出错原因，若仅验证中断，补跑下面的重载与复核。需要重新训练时在 `jobs.csv` 中增大对应 `attempt`，保持数据、种子和模型不变。勿用 `python -O`，勿自行缩短耐心值来凑完整组数。

## 5. 验收和回传

调度器在每次训练后自动调用以下两个脚本。单独补做验证时，将示例编号改成自己的任务，并选一张空闲卡。只加载自己或可信来源训练的检查点。

~~~bash
CUDA_VISIBLE_DEVICES=0 python scripts/paper_verify.py Kion-C-32-02
python scripts/paper_metrics.py Kion-C-32-02
python scripts/handoff.py summary
~~~

- `verified` 代表正常结束、`budget_stop=false`、重载后 Top-10 顺序一致，NDCG、Coverage、Recall、Precision、HR 的独立复算误差均小于 1e-10。`partial` 不计入正式完成数。
- 保存 `config.yaml`、`epochs.csv`、`status.json`、`results.csv`、`metric_check.json`、`reloaded.json` 与最优权重。先回传已完成的文件，避免最后几分钟集中传输。推荐列表、权重和日志仅在授权范围内私下交接。
- 在各自的项目目录打包，以下示例同时适用于甲、乙机，分别输入 A 或 B。打包前核对剩余磁盘与回传时间。导出包包含逐用户列表，**请勿上传至公开仓库**。

~~~bash
read -rp '实例编号 A 或 B  ' HOST
if [[ "$HOST" == A || "$HOST" == B ]]; then
  mkdir -p exports
  tar -czf "exports/$HOST.tar.gz" runs logs jobs.csv
  (cd exports && sha256sum "$HOST.tar.gz" > "$HOST.sha256")
fi
~~~

下载 `exports/` 下对应的两个文件，在接收端用 `sha256sum -c A.sha256` 或 `sha256sum -c B.sha256` 验证。核对文件后提前关机，确认两台实例均结束计费。需要合并时，在独立目录核对两机的运行编号互不冲突，按 `runs/<编号>/` 合并并在相同版本项目中执行 `python scripts/handoff.py summary`。仅合并完整配对的种子，报告每个种子的差值、均值和样本标准差。历史 `analysis/` 为上轮快照，后续结果另存。

## 6. 后续扩展

新任务先完成三组核心对照。若后续继续做留一实验，可在已准备好的甲机项目中另行执行 `python scripts/fetch_splits.py s3_beauty s3_toys s3_sports ml_1m ml_20m`，需要完整八套切分才可用 `scripts/split_checks.py` 重算切分表。该脚本会更新本地的 `analysis/split_checks.csv`。HSTU 与 FuXi-α 的适配仍未完成。
