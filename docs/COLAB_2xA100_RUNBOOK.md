# 双 A100 操作手册

适用两个独立单卡 Linux 进程，也可以在一台双卡机器上各绑定一张卡。代码不会申请机器、上传数据或挂载云盘。开卡前先把所选 ZIP 和同名 .sha256 放在获准使用的私有持久存储。两端必须使用同一包，且能访问同一个结果目录或按下文同步文件。

[50 万库实验报告](CLOUD_500K_RESULTS.md)记录本次校准与训练。下表是历史训练快照的打包记录，重新打包时以新清单和摘要为准。

## 本地验收与体积

| 包 | 目录规模 | 输入字节 | ZIP 字节 | 文件数 | 本地打包秒数 |
|---|---|---:|---:|---:|---:|
| `work/colab/fast200k.zip` | 20 万 | 5,518,291,215 | 3,660,402,856 | 140 | 155.9 |
| `work/colab/full.zip` | 20 万及 50 万 | 7,701,872,916 | 5,527,273,293 | 186 | 273.7 |

首轮双库 D2 使用 full。fast200k 只能校准和锁定 20 万。表中秒数为实测数据压缩加最终代码封包，另行计算的校验和上传时间未计入。ZIP64 内置 BUNDLE.json，记录每项的 SHA-256 和字节数。排除原始 Parquet、全表 emb81/emb82、其他实验输出与本机环境。保留 top81/top82、校准特征、事件、偏好表、V-A 索引、SID 与 Trie。两个完整性文件为 `work/colab/fast200k.zip.sha256` 和 `work/colab/full.zip.sha256`。

本地 Windows 先执行[接口文档](MODEL_AND_EVAL_SPEC.md)中的环境变量段。以下命令供重建使用，现有包已校验。代码更新可加 `--refresh-code`，数据资产时间戳或长度变化时要重建。重新打包后按新包更新外部摘要。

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

## 两端初始化

在各自的 Linux Bash 中执行。示例假设私有目录已挂载，路径按实际挂载点设置。在 Notebook 中每次使用 `%%bash` 都要重新导出环境变量，可在 Python 内核用 `os.environ` 持久设置 PERSIST。每次新实验选择新的 PERSIST。重连继续原实验时沿用旧目录。

```bash
set -euo pipefail
export SHARE=/mnt/shared/gr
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

项目基准为 Python 3.12，依赖版本见 pyproject.toml。保留运行时可用的 CUDA PyTorch。若项目依赖缺失，先在本地高速盘的独立环境中装齐，再跑预检。不要把 Windows CPU 环境复制到 Linux。

```bash
cd "$JOB"
export ROLE=A
source scripts/colab/runtime.sh
python -c 'import numpy, numba, scipy, pyarrow, requests, torch, recsys_gr.generative.training, recsys_gr.ranker.training'
bash scripts/colab/card_a_dense_ranker.sh plan
bash scripts/colab/card_b_gen_dpo.sh plan
```

数据在运行时本地磁盘解压，缓存和临时文件由入口脚本放入 work/runtime。两台机器分别设 CUDA_VISIBLE_DEVICES=0。同机时 A 设 0、B 设 1，单独终端执行，避免同卡争用。若设置过 GR_OUT 或 GR_REPORT，启动前清除这些覆盖，确保读取解压目录。

## 第一阶段　双库校准

A、B 同时开始。下列代码块每行在对应终端中运行。每个阶段工作目录均为解压根目录。

```bash
bash scripts/colab/card_a_dense_ranker.sh calibrate
bash scripts/colab/card_b_gen_dpo.sh calibrate
```

两端分别对可用库跑 500 个优化器步，稳态统计舍弃前 20 步。查看 PERSIST/official 下的 calibration_A.json、calibration_B.json 以及各库 benchmark.json，核对卡型、版本、耗时及峰值。任何一端超过 900 秒，默认拒绝锁库，复核后可以在 lock 命令追加 `--accept-slow`。此闸门在两档测量结束后检查，不会中途终止计费。若 50 万 OOM，先保留失败日志，再用较小 batch 或同一 fast200k 包在新目录重新校准。

```bash
bash scripts/colab/card_a_dense_ranker.sh lock
```

默认每个主模型 6,000 步，续训 1,000 步，batch 256，累积 2。可用 `--steps --continue-steps --batch --accum` 修改，必须全程一致。总训练卡时粗估为两端各自的基准步时乘矩阵步数后相加。默认预留为估算的 4 倍加 12 卡时，预算 92 卡时，每卡已分配峰值须小于 30 GiB。通过的库中选最大者，写 locked.json。以上为本轮编排假设，支持用 `--budget-hours` 和 `--memory-gib` 调整。D2 没有逐项实测 S1 大模型、偏好分支和全量回放成本，不能把预留值当作上限。正式长跑前先确认实际余额和显存。

## 第二阶段　独立训练与断点恢复

```bash
bash scripts/colab/card_a_dense_ranker.sh train
bash scripts/colab/card_b_gen_dpo.sh train
```

A 共 11 项，含 B1 三种子、Legacy、HN、B2 与 2/4/8 层 × 256/512 维，4×256 复用 B1。B 共 33 项，含 G0/G2/G2m/G3 三种子、G1、Legacy、B81 和 EMA82 30 轮、G0/G3 的等步 CE 与 Prefix-DPO、G3 五组偏好消融。种子为 42、123、2026。同秒 30 分钟短观察仅作探索，严格 P95 留作诊断。配对的交互效应按用户平均种子后计算。[困难曝光审计](../reports/generative_hard_audit.json)显示，两档库均没有可替换负例。当前 hard 分支只做一致性核验，不可作为独立的困难负例效果对照。

跨实例回放请在两端使用相同的推理精度。ranker.export 和 generative.export 均记录候选推理精度、批量、设备和 PyTorch 版本。旧缓存缺少这些字段时只能靠原始日志核对。双卡脚本使用固定总步数和末步权重。独立 generative.matrix 对 CE 周期性验证并按 V-B 早停，续训以最佳 CE 检查点为起点，各对照强制等步且取末步。两个入口的结果分开报告。已早停的 CE 检查点不能再用 --resume 延长训练。

每 250 步默认原子更新持久目录检查点，`--interval` 可调整。断连后重新解压同一包、绑定同一目录并重跑对应 train。未完成模型从已保存的优化器步继续，完成的模型复用检查点和匹配的 V-B 报表。EMA 30 轮完成后在 B/ema 保留 SID、模型权重、训练 JSON 和 hashes.json。恢复先核对三份文件再重建 Trie。若已有 M3 检查点但缺少 EMA 清单，需恢复原 B/ema。EMA30 的 V-B 导出批量上限为 4。单轮中断可能重算当前阶段。不要在同一角色下启动两个写进程。

M4 的输入按 V-B Full HR@50 从种子 42 的 B1/B2 以及纯 CE 的 G0/G3 中分别选择，平局按遍历顺序。G3-prefix 仅进入探索结果。V-B 兼作选择集，其结果有选择偏差。若两端盘不互通，在 A 锁库前同步 B 的 calibration_B.json 到 A，锁库后把 locked.json 发到 B。汇合时向 A 同步 B_ready.json、gen_va.npz、gen_vb.npz、B 中选中的 .pt，以及 B 各实验子目录的 suite.json 和 hits.npz，保持相对路径。只做 M4 离线训练需要 B 的两份候选，M5 服务回放还需要生成模型。文件未同步完成前不要运行融合。

## 第三阶段　融合、压测与冻结

```bash
bash scripts/colab/card_a_dense_ranker.sh fusion
```

默认全组 V-A 拟合，V-B 搜索 RRF。线性、MLP 与 DIN 共用 V-A 统计量。若 V-A 并集完全没有正例，ranker_status.json 标记 rrf_only，只输出两条单路和 RRF 结果。编排在压测前停止，旧权重不再可用。训练完成后状态为 ready，服务按状态文件核对权重摘要。配置消融见[接口文档](MODEL_AND_EVAL_SPEC.md)。

检查 vb/suite.md、vb/cases.md、matrix/suite.json、bench.json、pareto.json 和 freeze.json。E1 使用束宽 20、50、100、200，横向比较生成路 HR 与相应整链路延迟。正式压测 batch 1 和 64 各预热 200 次、测量 2,000 次。六类故障覆盖模拟冷用户和注入式超时，未验证真实网络、异步取消或线上 SLA。W=25 的单生成路实测仅 36–38 个有效项。单路合法候选不足 50 时按 -1 保留缺位，不做热榜补位，不能把 -1 作广告索引。

断连后若已有 release.json，fusion 跳过重新拟合并复验权重。冻结完成后禁止在原目录继续训练。建议从干净检出生成分发包，避免将本地工具打包。

## 二期验证与终局盲测

在新的 PERSIST 下使用 `bash scripts/colab/phase2.sh plan` 查看验证阶段。二期阶段入口只接受验证任务，详情见[训练说明](M3_TRAINING.md)。

本次终测使用[统一冻结评测入口](../src/recsys_gr/eval/blind.py)，未单独运行一期的 final 命令。默认只运行 V-B 小样本。正式评测核对注册清单、权重、源文件与审批摘要，在输入目录独占创建标记，输出至全新目录。标记只保护同一份输入目录，跨副本的一次性执行还依赖外部存储与审计约束。已发布的[终测结果](BLIND_TEST.md)可直接复核，无需再次运行盲测。

## 本地证据与边界

- `work/dry2/vb/suite.md`与`work/dry2/vb/cases.md`使用 V-A、V-B 各前 8,192 行，附件含[独立复核](../reports/generative_e2e_review.json)。共召提位例是未点击候选，不能作为命中提升证据。
- `work/rehearsal/smoke/matrix/suite.md`使用 1,536 条请求，CPU 模式下缩短校准和训练，V-B 零命中，仅验证接口。复现时各阶段加 `--smoke --device cpu --limit 1536 --replay-batch 64`，使用新的 PERSIST，停在 fusion。
- 本地 Windows CPU 已验证 Git Bash 脚本、FP32、BF16、恢复、版本锁和六类故障。CPU BF16 的 RMSNorm 会回退到非融合实现。Linux/CUDA 训练与双库显存校准见[云端实验报告](CLOUD_500K_RESULTS.md)。使用新存储时先验证文件同步与原子替换。
