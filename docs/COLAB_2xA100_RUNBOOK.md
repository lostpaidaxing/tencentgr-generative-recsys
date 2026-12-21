# 双卡 NVIDIA A100 训练、压测、二期验证与冻结盲测复现操作手册

[实验代号与终测/时延总表](EXPERIMENT_CODEBOOK.md) · [项目首页](../README.md) · [一期实测](CLOUD_500K_RESULTS.md) · [二期实测](PHASE2.md) · [终测报告](BLIND_TEST.md)

一期两条召回路线可以独立训练。卡 A 负责稠密召回，卡 B 负责生成召回，二者只在选择候选库和汇合推理结果时交换文件。两台独立单卡 Linux 实例和一台双卡主机都可以使用这套流程。二期改用单个顺序执行的实验账本，最终盲测则单独锁定两期权重与推理代码。

脚本负责运行计算，不会申请或释放实例，也不会上传数据、挂载存储。启动计费前，先确认两端能取得同一份私有数据包及其校验文件，持久目录支持原子替换，且已安排结果回传。若只需了解已完成实验的指标，可以直接阅读上方报告，无须开卡。

## 1. 本地打包与完整性验证

先按[数据底座说明](DATA_PIPELINE.md)生成冻结数组，并准备[语义码表和前缀树](TOKENIZER_CSID.md)。还需要在设置好下文的本地 Python 环境后运行 `python -m recsys_gr.ranker.index`，为按用户划分的验证训练组 V-A 导出全组索引。与其分离的验证评估组 V-B 用于比较召回质量和确定融合配置。

首轮双库校准（D2）使用 `full`。若只想复现 20 万库，可选 `fast200k`，该包不能校准或锁定 50 万库。下表是历史训练快照的实测记录，时间包括数据压缩与最终代码封包，另行校验和上传耗时未计入。代码变化后，请以新包清单和摘要为准。

| 包 | 目录规模 | 输入字节 | ZIP 字节 | 文件数 | 本地打包秒数 |
|---|---|---:|---:|---:|---:|
| `work/colab/fast200k.zip` | 20 万 | 5,518,291,215 | 3,660,402,856 | 140 | 155.9 |
| `work/colab/full.zip` | 20 万及 50 万 | 7,701,872,916 | 5,527,273,293 | 186 | 273.7 |

ZIP64 里的 `BUNDLE.json` 逐文件记录字节数和 SHA-256。包内保留 top81/top82、校准特征、事件、偏好表、V-A 索引、语义标识（SID）和前缀树（Trie），排除原始 Parquet、全表 emb81/emb82、其他实验输出及本机环境。

Windows 的[本地环境设置](MODEL_AND_EVAL_SPEC.md)定义了解释器变量 `$py` 与缓存目录。完成准备后，在同一个 PowerShell 会话中从仓库根目录运行以下命令。循环会重建两个包，若只需要其中一个，可以缩短列表。只有代码变化时，构建命令可加 `--refresh-code`。数据资产的长度或时间戳发生变化时应完整重建。

```powershell
foreach ($s in 'fast200k','full') {
    & $py scripts/colab/bundle_for_colab.py --profile $s
    if ($LASTEXITCODE) { throw "build failed" }
    & $py scripts/colab/bundle_for_colab.py --verify "work/colab/$s.zip"
    if ($LASTEXITCODE) { throw "verification failed" }
    $sha=(Get-FileHash -LiteralPath "work/colab/$s.zip" -Algorithm SHA256).Hash.ToLowerInvariant()
    Set-Content -LiteralPath "work/colab/$s.zip.sha256" -Encoding ascii -NoNewline -Value "$sha  $s.zip"
}
```

将所选 ZIP 及其同名摘要一起放到获准使用的私有持久存储。两个摘要的相对路径分别为 `work/colab/fast200k.zip.sha256` 和 `work/colab/full.zip.sha256`。外部摘要保护传输的整包，在解压目录运行的校验命令会重新读取 ZIP，逐项检查归档内的文件。

## 2. 初始化两端环境

以下命令在各自的 Bash 终端中运行。先将环境变量 `SHARE` 设为已挂载的私有存储目录，确认其中有 `full.zip` 和 `full.zip.sha256`。若选用小包，下面三个涉及文件名的命令都改用 `fast200k`。`JOB` 用于高速本地磁盘上的独立解压目录，`PERSIST` 用于保留断连后仍需读取的检查点和结果。新实验换新目录，恢复同一实验时继续使用原目录。独立实例不能共享目录时，按下文同步相对路径。

双机各自在终端设置 `CUDA_VISIBLE_DEVICES=0`。同机双卡时，A 使用 0，B 使用 1，并为两个进程分配不同的本地工作目录，避免临时文件重名。下面以卡 A 为例，卡 B 在同机时先修改设备编号和 `JOB`。若使用 Notebook，新的 `%%bash` 单元不会继承上一次的 shell 变量，需要重新导出，也可在内核通过 `os.environ` 设置。

```bash
unset GR_OUT GR_REPORT
export CUDA_VISIBLE_DEVICES=0
set -euo pipefail
export SHARE="${SHARE:?Set SHARE to the private storage directory}"
export PERSIST="$SHARE/run01"
export JOB="$HOME/gr"
mkdir -p "$PERSIST" "$JOB"
cd "$SHARE"
sha256sum -c full.zip.sha256
python -m zipfile -e full.zip "$JOB"
cd "$JOB"
python scripts/colab/bundle_for_colab.py --verify "$SHARE/full.zip"
python - <<'PY'
import sys, torch
print(sys.version, torch.__version__, torch.version.cuda)
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print(torch.cuda.get_device_name(),torch.cuda.mem_get_info())
PY
```

项目基准为 Python 3.12，依赖版本见 [pyproject.toml](../pyproject.toml)。保留运行时中可用的 CUDA PyTorch，其他依赖缺失时在高速盘独立环境中补齐。Windows CPU 虚拟环境不能直接复制到 Linux。

在 B 端将以下 `ROLE=A` 改为 `ROLE=B`。加载 `runtime.sh` 后，临时文件和缓存按角色进入 `work/runtime`。两个 `plan` 命令只打印矩阵，可在任一终端核对任务数量。

```bash
cd "$JOB"
export ROLE=A
source scripts/colab/runtime.sh
python -c 'import numpy, numba, scipy, pyarrow, requests, torch, recsys_gr.generative.training, recsys_gr.ranker.training'
bash scripts/colab/card_a_dense_ranker.sh plan
bash scripts/colab/card_b_gen_dpo.sh plan
```

## 3. 一期第一阶段，在相同步数下锁定候选库

下面成对出现的命令分别在 A、B 两个终端执行，每个终端只运行自己的那一行。每阶段都从解压根目录启动。

```bash
bash scripts/colab/card_a_dense_ranker.sh calibrate
bash scripts/colab/card_b_gen_dpo.sh calibrate
```

每端对包内可用的候选库各跑 500 个优化步，稳态步时舍弃最初 20 步。检查 `$PERSIST/official` 下的 `calibration_A.json`、`calibration_B.json` 和各库对应的 `*.benchmark.json`，确认包版本、卡型、软件版本、耗时与显存。若两端存储不互通，先把 B 的校准文件同步到 A，保留原文件名。

只有卡 A 执行锁库命令。任一端校准总时长超过 900 秒，默认拒绝锁库。脚本在两档测量结束后才检查时间，不能据此自动停止计费。核对长耗时原因和预算后可在 `lock` 后追加 `--accept-slow`。若 50 万库因显存不足而中断，保留失败日志，在新目录中用较小批量或两端相同的 `fast200k` 包重新校准。

```bash
bash scripts/colab/card_a_dense_ranker.sh lock
```

默认主模型 6,000 步，续训 1,000 步，每批 256 位用户，累积 2 次再更新。`--steps`、`--continue-steps`、`--batch` 和 `--accum` 可改，但从校准到融合必须一致。

脚本用两路基准步时分别乘以矩阵步数，再把两端的 GPU 小时相加。默认按估计值的 4 倍加 12 卡时预留，总预算为 92 卡时，每张卡的已分配峰值必须低于 30 GiB。可通过 `--budget-hours` 和 `--memory-gib` 调整门槛。扩模、偏好分支和全量回放没有逐项测速，因此预留值不能保证实际花费的上限。

从符合条件的库中选择最大者，写入 `locked.json`。将它原样同步给 B，检查候选数、压缩包摘要和训练预算后再开始训练。正式 50 万库的参考结果见[锁库记录](../reports/cloud_500k/locked.json)。

## 4. 一期第二阶段，独立训练与断点恢复

```bash
bash scripts/colab/card_a_dense_ranker.sh train
bash scripts/colab/card_b_gen_dpo.sh train
```

| 角色 | 任务 | 实验覆盖范围 |
|---|---:|---|
| A | 11 | 基础稠密模型 B1 三种子、传统骨干 Legacy、困难负例 HN、行为输入 B2，以及 2/4/8 层与 256/512 维的规模对照。四层 256 维复用 B1 |
| B | 33 | 纯内容 G0、按人数注入协同的 G2、增加跨群筛选的 G2m、连续门控 G3 各三种子，另含零门控 G1、Legacy、特征 81 对照 B81、30 轮 EMA82、G0/G3 等步交叉熵与首分叉偏好训练、G3 五组消融 |

种子为 42、123、2026。双卡入口按固定总步数训练，使用末步权重。独立的 `generative.matrix` 对交叉熵（CE）训练周期性验证并按 V-B 早停，后续分支从最佳 CE 权重出发，各自训练相同步数并取末步。已早停的 CE 检查点不能用 `--resume` 延长训练。复现实验时，应分开报告两种入口。

首分叉偏好优化（Prefix-DPO）采用同秒 30 分钟短观察版本，仅作探索。按第 95 百分位随访时长筛选的严格版本留作诊断。计算交互效应时先在用户内平均各训练种子的差值。[困难曝光审计](../reports/generative_hard_audit.json)显示两档库均没有可替换负例，因此 `hard` 分支只能检查实现一致性。

### 断连时如何判断应该从哪里继续

1. 默认每 250 步原子更新持久目录里的检查点，间隔可用 `--interval` 调整。先确认旧进程已退出，再解压同一份包、恢复原有 `PERSIST` 并重新运行对应的 `train`。同一角色不能有两个进程同时写入。
2. 编排器从检查点读取已完成的优化步。完成的模型复用原权重，已有 V-B 报表的模型摘要匹配时才复用报表。中断时尚未保存的部分可能重算。
3. B 端的 30 轮 EMA 量化模型需要额外保护。`B/ema` 中应有 SID、模型权重、训练 JSON 和 `hashes.json`。恢复时先核对前三份文件再重建 Trie。若已有生成检查点但缺少 EMA 清单，应恢复原 `B/ema`，避免新码表与旧权重错配。EMA30 的 V-B 导出批量上限为 4。

### 两端如何汇合

编排器按 V-B 全量 HR@50 从种子 42 的 B1/B2 和纯 CE 的 G0/G3 中各选一路，平局按遍历顺序决定。G3-prefix 只进入探索结果。V-B 参与选路，因而有选择偏差。两端需保持相同推理精度，`ranker.export` 与 `generative.export` 都在缓存中记录精度、批量、设备和 PyTorch 版本。旧缓存缺少字段时只能依靠原始日志核对。

若两端不共享存储，按以下清单从 B 向 A 复制文件，路径相对于各自的 `$PERSIST/official`。传完后核对摘要再运行融合。

| 需同步的 B 端文件 | 用途 |
|---|---|
| `B_ready.json` | 确认入选检查点、权重摘要和实验列表 |
| `gen_va.npz`、`gen_vb.npz` | 供融合精排 M4 读取冻结的生成候选 |
| `B/` 下由 `B_ready.json` 指定的 `.pt` | 供服务回放 M5 实际运行生成器 |
| `B/<实验名>/suite.json`、`B/<实验名>/hits.npz` | 汇总全部 33 项生成实验及其逐请求命中 |

卡 A 本地应同时具备 `A_ready.json`、`dense_va.npz`、`dense_vb.npz`、入选的稠密权重和 11 组结果。若计划继续二期，先额外保存三种子 G0 和 B2-42 等后续依赖，再释放已完成工作且数据已持久化的 B 端实例。

## 5. 一期第三阶段，训练融合模型并冻结服务版本

以下命令只在卡 A 上运行。

```bash
bash scripts/colab/card_a_dense_ranker.sh fusion
```

默认使用 V-A 全部合格组拟合特征统计量，在 V-B 搜索加权倒数排名融合（RRF）的权重。线性模型、多层感知机（MLP）和目标注意力网络（DIN）共享 V-A 统计量。如果 V-A 双路并集完全没有正例，`ranker_status.json` 会记录 `rrf_only`，只输出两条单路及 RRF，编排在压测前停止。此时不能沿用旧精排权重。状态为 `ready` 后，服务才会按状态文件核对模型摘要。消融参数见[模型规范](MODEL_AND_EVAL_SPEC.md)。

| 验收文件 | 应检查的内容 |
|---|---|
| `vb/suite.md`、`vb/cases.md` | 核对全量与库内指标、并集捕获率和脱敏前的案例 |
| `matrix/suite.json` | 核对 44 项召回与 6 行融合回放，后者含两行单路复用 |
| `bench.json`、`pareto.json` | 核对六种故障、四档束宽的生成 HR@50 和对应双路链路时延 |
| `release.json`、`freeze.json` | 核对目录、Trie、入选模型与精排权重的版本绑定，按清单逐文件复算 SHA-256 |

正式压测 E1 对束宽 20、50、100、200 分别测量批量 1 与 64，各预热 200 次、计时 2,000 次。六类故障采用模拟冷用户和显式故障注入，未验证网络、异步取消或线上服务等级。小样本试跑中，束宽 25 时单独依靠生成路只得到 36–38 个有效项。候选不足 50 时保留 −1 缺位，不从热榜补位，也不能把 −1 当作广告索引。

若断连前已经写出 `release.json`，重新运行 `fusion` 将跳过拟合并复验权重。完成冻结后，原目录禁止继续训练。将结果同步到持久存储，复核摘要后释放实例，并在平台确认无活动会话及新增计费。

## 6. 二期验证使用独立的顺序账本

二期需要 50 万库、含二期代码的快照和一期冻结权重。将一期结果保留为只读输入，另设新的 `PERSIST`。下面示例假定两端结果已按原结构归档，生成起点为一期的 `B/g0-42.pt`。若只有 A 端的融合输入，先从 B 端归档取回缺失的权重。

```bash
cd "$JOB"
export FIRST="$PERSIST/official"
export PERSIST="$SHARE/run02_phase2"
export G0_42="$FIRST/B/g0-42.pt"
test -s "$G0_42"
bash scripts/colab/phase2.sh plan
bash scripts/colab/phase2.sh run --help
```

[二期入口](../scripts/colab/phase2.py)只接受开发与验证任务。`plan` 打印阶段和预算，不会自动训练。`run` 每次提交一个任务，`close` 在所需产物齐备后关闭当前阶段。账本位于 `$PERSIST/phase2/ledger.json`，同一目录通过 `active.lock` 限制并发写入。

每次提交前都要从平台获取本轮累计实耗 `ACTUAL_CU` 和当前每小时费率 `RATE_CU_H`，再按本项预计用量设置正数 `RESERVE_CU`。三者分别对应 `--actual`、`--rate` 和 `--reserve`。以下只示范首个任务，不能把第一次的计量值沿用到后续任务。

```bash
bash scripts/colab/phase2.sh run --job constant --seed 42 --init "$G0_42" \
  --actual "$ACTUAL_CU" --rate "$RATE_CU_H" --reserve "$RESERVE_CU"
```

预留额除以费率决定任务超时。脚本取账本累计值与平台实耗中的较大者，再加本次预留，同时检查阶段限额、120 CU 计划和 140 CU 硬上限。四阶段合计 114 CU，账本另留 6 CU。正常退出按耗时和费率结算，意外中断可能保留预占额。遇到 `reserved`、`stopped` 或重复命令拒绝时，先核对活动进程、账单和已写出的文件，避免重复计费。

| 阶段与限额 | 依次运行的任务 | 何时进入下一步 |
|---|---|---|
| 0 · 18 CU | 从同一 G0-42 起点运行 `constant`、`cosine` | 核对 6k、7k、9k、12k 探针。`close` 检查开发请求摘要，按 12k 的 HR@50 选择日程 |
| 1 · 36 CU | `continue` 补齐其他种子，`oracle` 核算池上限，`verify` 训练校验器 | 先完成种子 42 的上限核算。若据此停止，关闭阶段时用 `--oracle-stop` 记录原因，后续不再叠加校验器 |
| 2 · 36 CU | `behavior` 从头训练行为输入版，`behavior-cont` 续训，`compare` 与等步 G0 比较 | 输入端和时间外校验均有正向差值才运行 `combine`。有生成路独占命中时再运行 `fusion` 和 `timing` |
| 3 · 24 CU | `anchors` 构造束外邻域，`pilot` 试跑 100 步，再做 `ce`、`aligned`、`no-anchor`、`prefix` 及 `p3-eval` | 先检查曝光 GAUC，再依次检查 HR@50、HR@100、HR@10 非劣界限。未通过就停止扩种 |

用 `bash scripts/colab/phase2.sh close` 关闭已完成的阶段。后续任务通过 `--evidence` 传入实测证据 JSON，差值用 0 至 1 的率值表示。`--total 16000` 要求末段增量超过 0.0005 且区间下限为正。本次锁定 12k。默认 `--protocol temporal` 在早半窗 V-A 训练、晚半窗 V-B 验证，`--pool Cfull` 展开最终束中的全部叶，`--pool-cache` 可复用匹配的池缓存。

`compare` 的 `--init` 与 `--other` 分别接续训后的行为版和同种子基线。`fusion` 与 `timing` 读取本账本登记的 `Vb.pt` 和 `--dense` 指定的稠密模型，计时还需用 `--other` 指向生成该池的权重。`p3-eval` 比较的是 `aligned` 和 `ce` 两个已训练分支，二者必须同起点、等步数。具体方法与实测停止原因见[生成训练指南](M3_TRAINING.md)和[二期报告](PHASE2.md)。

## 7. 冻结盲测与普通验证如何隔离

已发布的[终测](BLIND_TEST.md)通过[统一评测入口](../src/recsys_gr/eval/blind.py)一次比较两期冻结方案，没有另外运行一期的 `final` 命令。公开的[注册摘要](../reports/cloud_500k/blind/preregistration.json)已脱敏，不能代替私有输入目录。若具备对应快照，可将 `INPUTS` 指向含 `test_preregistration.json` 和按清单命名的 25 份 `.pt` 文件的目录，`VB_SMOKE` 指向尚不存在的输出目录，先运行以下验证。

```bash
cd "$JOB"
export PYTHONPATH="$PWD/src"
python -m recsys_gr.eval.blind "$INPUTS" "$VB_SMOKE" --device cuda
```

默认只回放 V-B 的 32 条检索请求，仍会核对权重、候选库与时间切点。正式盲测另需显式 `--unlock-final-test`、支持 BF16 的 CUDA 环境、逐项匹配的源文件摘要，以及绑定清单 SHA-256 的 `approval.json`。入口在唯一输入目录独占创建 `blind.lock`，并向全新目录输出。锁的作用范围只限该输入目录，跨副本的一次性约束还依赖统一存储和审计。已完成的盲测应直接核对归档，不应删除锁或另建副本重复计算。

## 8. 本地小样本能验证哪些环节

`work/dry2/vb/suite.md` 与 `work/dry2/vb/cases.md` 使用 V-A、V-B 各前 8,192 行。[独立复核](../reports/generative_e2e_review.json)中的共召提位案例包含未点击候选，不能当作新增命中。

若只想检查脚本衔接，可用新的 `PERSIST`，在一期各阶段命令追加 `--smoke --device cpu --limit 1536 --replay-batch 64`，执行到 `fusion` 为止。历史演练的 `work/rehearsal/smoke/matrix/suite.md` 使用 1,536 条请求和缩短的训练预算，V-B 零命中，只能验证接口。

Windows CPU 环境已验证 Git Bash 脚本、FP32、BF16、恢复、版本锁和六类故障。CPU BF16 下的 RMSNorm 会回退到非融合实现。Linux/CUDA 训练和双库显存结果见[云端报告](CLOUD_500K_RESULTS.md)。首次使用新存储时，应先用小文件验证跨端同步和原子替换。
