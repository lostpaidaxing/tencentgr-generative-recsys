# M3 训练、恢复与候选导出

[分词与模型](TOKENIZER_CSID.md) · [实验矩阵](../src/recsys_gr/generative/matrix.py) · [训练器](../src/recsys_gr/generative/training.py) · [导出器](../src/recsys_gr/generative/export.py) · [共享缓存契约](../src/recsys_gr/ranker/cache.py)

## 1　开跑前的选择

本地已完成 CPU 训练、BF16 反传、恢复和联调。以下 GPU 命令用于复现，均在解压根目录运行。两张卡各开一个独立进程，A 负责稠密召回与融合，B 负责 M3。每个进程只使用一张卡，按各自可见设备选择 cuda。两边使用相同的目录规模与 catalog 哈希。不要在同一目录同时启动单独的矩阵驱动和双卡调度器。

- 正式比较 G0、G2、G2m、G3 使用 42、123、2026 三个训练种子，码本固定。G1 验证零门控重拟合，G-Legacy 用 G0 码表、两层传统因果编码器与两层 Transformer 解码器，基线使用首个种子。
- T-Cmp 加入 b81 和 ema82_30。b81 已随包提供，ema82_30 须先按 [M2 第 8 节](TOKENIZER_CSID.md) 训练注册。ema82 用于复现本地五轮检查。T-Cmp 关注换码对检索和碰撞的影响。
- P95 同秒共同集低于预设门槛。严格版仅作技术诊断，30 分钟短观察窗口内的所有对齐结果都是探索性结果。保留 G0/G3 纯 CE 主表，不用探索分支的最好结果替代主表。

两种入口的选模口径要分开记录。独立矩阵驱动对 CE 做周期性 V-B 早停，以最佳检查点启动续训。双卡编排脚本按固定预算训练，以末步权重评测。融合的生成路只在 g0-42 和 g3-42 两个纯 CE 模型中选择。短观察期对齐仅在独立实验表中报告。

## 2　校准与训练

下列为 Linux 单独调用示例。先把 PERSIST 指向已挂载的持久目录。目录中保留每个阶段的最新与最佳检查点。示例中的 128 用户与 5,000 步用于展示接口，正式值由两卡测量和预算确定。

```bash
export PYTHONPATH="$PWD/src"
: "${PERSIST:?Set PERSIST to mounted storage}"
mkdir -p "$PERSIST/m3"
python -m recsys_gr.generative.training --device cuda --amp bf16 --n 200000 --group g0 --seed 42 --batch 128 --benchmark-steps 500
python -m recsys_gr.generative.matrix --root "$PERSIST/matrix" --n 200000 --stage all --short-observation --compare --steps 5000 --continue-steps 500 --every 500
```

第一条 Python 命令只做校准，结果在 work/m3 下的 *.benchmark.json。全量包另对 500000 做同口径校准。500 次优化步舍弃前 20 步，计时边界在 CUDA 同步后，包含数据组装、传输和反向更新。samples_per_sec 按训练用户，groups_per_sec 按可达目标组，estimated_epoch_minutes 按有效训练用户遍历一遍估计。max_memory_allocated_gib 为 PyTorch 峰值分配，不能替代设备总显存或缓存保留量。训练中含评估和写盘的耗时不可直接作为校准值。

第二条命令默认仅打印计划。加 `--run` 逐项执行，加 `--hard` 才增加冗余的困难负例对照。只运行 CE 时使用 `--stage ce`，可去掉 `--short-observation`。已有目标路径时拒绝覆盖。单独恢复用下面的训练器，矩阵命令与双卡脚本各有输出目录和进度管理，避免混用。

```bash
ck="$PERSIST/m3/g3_42.pt"
cfg=(--device cuda --amp bf16 --n 200000 --group g3 --seed 42 --batch 128 --accum 1 --steps 5000 --warmup 50 --eval-every 500 --eval-limit 0 --eval-batch 32 --patience 3 --save-every 100 --output "$ck")
python -m recsys_gr.generative.training "${cfg[@]}"
# 中断重连后只执行下面这条，沿用上方变量
# python -m recsys_gr.generative.training "${cfg[@]}" --resume "$ck"
```

- CE 在 V-B 按 W=100、全分母 HR@50 选模。每 500 步评估一次，连续三次无提升停止。示例中的最佳权重为 g3_42.best.pt，最新状态为 g3_42.pt。默认 CLI 的 eval-every 为 0，固定预算训练须在阶段末单独回放。若用 eval-limit 做小样本调试，不可用该结果做正式选模。
- 优化器为 AdamW，学习率默认 0.0003，线性预热后保持不变，梯度范数裁剪至 1，非有限梯度报错。BF16 用于自动混合精度，路径 log-softmax 用 FP32。显存紧张时可将 128×1 改为 64×2，配对阶段同时将每微批 pair-batch 从 32 改成 16。每步 CE 按实际可达组数合并，配对损失对各微批平均。不同显存规格先测再定批量。
- `--init` 从同库、同组、同种子的 CE 权重开始新阶段，重建优化器。配对模型冻结参考，CE-eq 和偏好优化共享 CE 数据流。 `--resume` 恢复本阶段的权重、优化器、调度器、阶段步数、数据游标、分层采样池、参考模型、统计与早停状态，以及 Python、NumPy、PyTorch CPU 和 CUDA 随机状态。两项互斥。steps 为本阶段总步数，必须大于已存步数。中断损失上限取决于保存间隔和持久盘实际同步进度。保留同一设备类型、软件版本与参数，不能保证不同 GPU 内核逐位一致。

### 2.1　断线重连与文件定位

同阶段恢复会检查训练和验证批量、设备类型及随机状态。CUDA 训练按进程内可见顺序保存各卡的随机状态，恢复时还会校验可见卡数与选用的逻辑卡号。旧检查点若没有单独保存逻辑卡号，沿用设备参数中的索引，未指定索引时按 0 处理。建议在启动 Python 前用 `CUDA_VISIBLE_DEVICES` 为每个进程指定一张 GPU，进程内使用 `--device cuda`。逻辑卡号无法证明物理设备、驱动或内核实现相同。

CE 已达到早停阈值时，`--resume` 会在第一步更新前报错，增加总步数也不会重启。若要开展偏好实验，使用选定的 CE 检查点作为 `--init`，指定新的输出路径和续训模式。固定预算的 ce-eq、prefix 等续训分支不受 CE 早停限制。

| 用途 | 参数 | 文件与写入时机 |
|---|---|---|
| 独立测速 | `--benchmark-steps 500 --output /mnt/run/B_200000.pt` | 计时结束后写 `/mnt/run/B_200000.benchmark.json`，再保存同目录的 `B_200000.pt` |
| 双卡脚本测速 | B 侧 calibrate | `$PERSIST/official/B_N.benchmark.json` 和 `B_N.pt`，其中 N 为 200000 或 500000。smoke 目录独立 |
| 正式训练 | `--output /mnt/run/g0.pt --save-every 250` | 每 250 个优化步及阶段结束时原子替换 `g0.pt`。启用周期验证且指标改善时另存 `g0.best.pt` |
| 原阶段恢复 | `--resume /mnt/run/g0.pt --output /mnt/run/g0.pt` | 保留原有超参、评估设置与总步数预算，只补跑剩余步数 |

测速与训练使用不同的输出路径。测速模式不能同时传入 resume、周期验证或周期保存。测速 JSON 通过替换输出路径最后的 `.pt` 后缀命名。直接调用训练器时若省略 output，默认文件名包含步数，改变总步数会改变默认路径。

## 3　对齐组

```bash
python -m recsys_gr.generative.training --n 200000 --group g3 --seed 42 --device cuda --amp bf16 --batch 128 --pair-batch 32 --mode prefix --variant pairs --init "$PERSIST/m3/g3_42.best.pt" --steps 500 --save-every 100 --output "$PERSIST/m3/g3_42_prefix.pt"
```

同一 CE 起点分别跑 ce-eq 与 prefix，在 G0 和 G3 上各重复，组成 2×2。续训各臂运行相同步数，用末步作比较。即使开启诊断评估，续训也不会因早停缩短预算。分两层报告同种子的 HR 差与差中差。默认 pairs_p95 为严格观察期，pairs 为 30 分钟。默认只用同秒训练对，显式指定 prior 才加入前置样本。

| 参数 | 配对项 | 解释 |
|---|---|---|
| ce-eq | 无 | 等步对照 |
| prefix | softplus(−β(Δθ−Δref)) | 仅比较同前缀下第一个分叉码 |
| full | 同上 | 正负分别沿自身路径累计三步差 |
| simpo | softplus(m−βΔθ/3) | 无参考，按三步均值 |
| margin | max(0,m−Δθ) | 无参考，使用三步总差 |
| hard | prefix | 同秒合法曝光中取 z64 余弦最接近正样本者 |

Δ 为正负 log 概率之差，默认 β=0.1、m=0.5、配对项权重 0.1。每 32 对取粗层 24、细层 8。默认按训练交集细层真实比例 p 合并为 (1−p)×粗层均值+p×细层均值，`--fine-boost` 将 p 固定为 0.25。偏好分支两侧关闭 dropout，策略端保留梯度，随后恢复 CE 的训练模式。日志中的 win_sum 表示目标函数 margin 为正的累计次数，平分记半，不是评测胜率。

[困难负例审计](../reports/generative_hard_audit.json) 发现 20 万与 50 万库的短观察共同同秒对分别为 73,040、95,151，严格版为 6,248、10,641。排除库外、用户训练期点击过的物品和任一码表未分叉项后，四组中可选负例超过一个的行数全部为零。hard 与原始行完全相同，重复训练不能识别负例选择带来的收益。

## 4　导出 M4 候选

```bash
python -m recsys_gr.generative.export --checkpoint "$PERSIST/m3/g3_42.best.pt" --split va_all_requests --output "$PERSIST/m3/gen_va.npz" --device cuda --amp bf16 --width 100 --batch 32
python -m recsys_gr.generative.export --checkpoint "$PERSIST/m3/g3_42.best.pt" --split vb --output "$PERSIST/m3/gen_vb.npz" --device cuda --amp bf16 --width 100 --batch 32
```

va_all_requests、va_all、va 统一为 va，全组 491,096 条。va_last 为原有每用户末组，246,444 条。vb 为 246,977 条。默认 limit=0 取全部。Test 默认锁定，只有最终验收显式解锁后才可运行。当前未做 Test 推理。

| NPZ 字段 | 数据布局 | 约定 |
|---|---|---|
| uid、req_idx | int32[Q] | 用户映射 ID、绝对历史排他上界，联合定位请求 |
| slots、valid | int32、bool [Q,100] | 目录槽位从 0 起，空位 −1 与 false |
| scores、path_logp | float32 [Q,100] | 路径加叶内条件 log 概率、路径 log 概率，空位 −∞ |
| leaf_size | int32[Q,100] | CSR 叶长，空位 0 |
| meta | JSON 字符串 | split、n、group、width、catalog_hash、trie_hash、model_hash、request_hash，以及逐数组 SHA-256 的 source_hashes |
| meta.inference | JSON 对象 | amp（off 统一写作 fp32）、batch、device、torch。旧缓存可能缺少此对象，此时精度未知 |

M4 通过 load_cache 检查请求行、候选顺序、类型、唯一性、空位和摘要。相同 checkpoint 分别导出 va 和 vb。导出、融合和服务回放须固定相同推理精度，已声明的精度冲突会被拒绝。精度对照请另存缓存并比较候选交集。叶内消歧会影响最终顺序。宽度很小时可能少于 50 个有效候选，禁止将 −1 当作实际 slot 访问。

## 5　本地回归与云端验收

| 检验 | 结果 |
|---|---|
| [CPU 500 步](../reports/generative_cpu500.json) | 20 万 G0、FP32、批量 2、3 线程。稳态 480 步，88.84 ms/步，22.51 用户/秒，115.63 组/秒。GPU 峰值为空 |
| [训练与恢复](../reports/generative_dryrun.json) | 全部本地实验入口完成小步前反传。CE 和 Prefix-DPO 的 2 步连续运行与 1+1 步恢复，CPU BF16 权重最大差均为 0。V-A 与 V-B 各 256 请求通过缓存回读 |
| [早停边界和精度记录](../reports/generative_resume_guard.json) | 真实第 2 步早停检查点恢复时额外更新 0 次。G0 和 Legacy 在 FP32 与 BF16 下各取 13 条 V-B 请求，批量 8，双导出器七列摘要和元数据一致。CUDA 卡数及索引拒绝逻辑使用模拟设备测试 |
| [分层统计回归](../tests/test_generative_sprint.py) | 偏好监控计数、损失与 margin 在关闭自动混合精度的 FP32 分支归约。CPU BF16 下三层各 513 个胜例，统计值均精确为 513，目标函数梯度保留 |
| [端到端复核](../reports/generative_e2e_review.json) | 两个拆分各 8,192 行，无交叉用户。V-B 双路并集命中 39，Dense、Gen、RRF、线性、MLP、DIN 分别命中 31、1、31、30、20、35。与缓存及 M6 输出一致 |
| [双导出器对拍](../reports/generative_cache_parity.json) | 单独导出器与 ranker.export 在 50 万 G3、20 万 G0、Legacy、EMA 四个检查点各回放 8 条 V-B 请求，W=100，CPU BF16。每组 800 个有效槽位，逐数组哈希和元数据完全一致 |
| [包清单](../reports/generative_bundle_review.json) | 核对两个 ZIP 的大小写、脚本换行与 SHA-256，检查两套规模的 SID、Trie、共同偏好对、PCA 和历史输入。用完整包解压的数据与本地代码隔离加载 16 组 Trie 和 4 套 EMA 输入，50 万 G3 跑通 BF16 单步训练与 8 条 V-A 导出 |
| 故障注入 | B=4 CPU BF16，精排超时回 RRF，生成超时或空路径回稠密，稠密故障回生成，无历史或双路故障回热榜。W=25 时单生成路径实际为 36–38 个有效项 |

以上均为工程验收，模型仅小步训练。CPU BF16 运行中 PyTorch 提示 RMSNorm 输入与权重的类型不同，自动使用非融合实现。两路 500 步校准和正式检索效果见[云端结果](CLOUD_500K_RESULTS.md)。服务故障注入与延迟仍须按部署环境单独验收。

## 二期可复现实验入口

使用 [phase2 编排](../scripts/colab/phase2.py)的独立目录进行验证。先运行以下命令查看阶段、种子和预算。训练需要一期冻结数据、基线权重和当前的实际费用输入。阶段完成后才可进入下一阶段。启动前的预算检查只约束给定的费用估算。

```bash
export PYTHONPATH="$PWD/src"
python scripts/colab/pipeline.py phase2 plan
python -m recsys_gr.generative.training --help
python -m recsys_gr.generative.anchors --help
python -m recsys_gr.ranker.verification --help
```

1. G0 的 6k 权重通过 `--init` 初始化续训，`--base-step 6000` 核对来源。附加 6k 步是新训练阶段。意外中断时使用同一阶段的断点恢复模式，保留优化器、调度器和随机状态。开发探针记录 6k、7k、9k 和 12k。
2. G0-B 在两个阶段都传入 `--behavior`。形状为 [批量, 时间, 64] 的协同输入经零初始化投影加入历史特征，输出码表固定。生成器读出最后一个可用锚点的查询和最多 31 个因果历史状态。
3. `verifier_pool` 按最终束路径键关联叶分数。C100 只保留前 100 个物品，C+ 在已出现的叶内补齐，Cfull 展开全部束路径。跨块评分前在完整池上统计特征，空槽不得作为训练负例。
4. `--mode anchored` 读取离线参考邻域，核验偏好行、参考权重和码表绑定。邻域由冻结束确定，覆盖同两码及仅同首码的其他合法叶。每对最多 16 个锚点，连同正负例并行评分。推理不运行参考模型。

具体参数与评测分母见[实验报告](PHASE2.md)和[执行记录](../reports/cloud_500k/phase2/jobs.json)。
