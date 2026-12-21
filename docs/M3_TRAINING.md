# M3 生成式召回训练、断点恢复、偏好对齐与候选导出指南

[项目首页](../README.md) · [实验代号与终测/时延总表](EXPERIMENT_CODEBOOK.md) · [分词与模型架构](TOKENIZER_CSID.md) · [双卡复现手册](COLAB_2xA100_RUNBOOK.md) · [二期实验](PHASE2.md)

一条训练曲线在 6,000 步以后继续上升，并不能说明新加的偏好目标有效。只要再训练 1,000 步，原来的交叉熵也可能改善。同样，一次断线后如果只恢复权重，模型接下来看到的用户、负例和学习率都可能改变。M3 的训练流程因此围绕两个问题组织，**比较时怎样只改变想研究的因素，中断时怎样继续原来的实验**。

本文的命令在 Linux 仓库根目录或数据包解压根目录运行，默认已有[基础快照](DATA_PIPELINE.md)、相应候选库的[语义 ID（SID）与前缀树（Trie）](TOKENIZER_CSID.md)，以及匹配 CUDA 的 PyTorch。正式评测使用训练结束时冻结的 50 万广告目录。下文保留 20 万库的小批量示例，方便独立检查接口，两种规模的检查点不能混用。

## 1　先决定用哪一步权重做比较

召回器只在训练窗学习。验证窗按用户分成两半，`V-A` 向下游融合精排提供训练列表，`V-B` 用来验证召回质量和选择模型。独立盲测窗 `Test` 默认锁定，不参加训练、早停或矩阵调度。

| 入口 | 适用场景 | 权重选择规则 |
|---|---|---|
| [单任务训练器](../src/recsys_gr/generative/training.py) | 单独训练、校准吞吐，或恢复一次中断的运行 | 默认 `--eval-every 0`，完成固定步数。启用周期验证后，初始交叉熵（CE）训练可按 V-B 早停。 |
| [独立实验矩阵](../src/recsys_gr/generative/matrix.py) | 在同一目录规模下比较模型族与种子 | 周期评估初始 CE，以 `.best.pt` 为各续训分支的共同起点。续训只比较相同步数后的末步权重。 |
| [一期双卡编排](../scripts/colab/pipeline.py) | 复现已发布的一期正式成绩 | 初始 CE 固定 6,000 步，续训固定 1,000 步，均评估末步权重。融合的生成路只在纯 CE 的 `g0-42` 和 `g3-42` 中选择。 |

正式双卡实验让 A 卡运行稠密召回和融合，B 卡运行生成召回。两者是独立单卡进程，必须使用相同的候选规模和目录摘要。建议启动 Python 前为每个进程设置 `CUDA_VISIBLE_DEVICES`，进程内统一用 `--device cuda`。独立矩阵与双卡编排请分开输出，以免进度文件相互覆盖。

**主实验固定码表，只改变生成模型的训练种子。** 纯内容码表 G0、人数门控 G2、增加双群资格门槛的 G2m、进一步按跨群一致性加权的 G3 分别用 42、123、2026 训练。G1 是零门控重拟合检查，G-Legacy 在 G0 码表上改用两层传统因果编码器与两层 Transformer 解码器。后两者只跑首个种子。分词器对照 `b81` 改用 32 维上游协同向量，`ema82_30` 使用训练 30 轮的学习式码本，须按[分词器指南](TOKENIZER_CSID.md)先注册。`ema82` 仅对应本地五轮检查。

## 2　从 500 步吞吐校准到单任务训练

### 2.1　先确认可用批量和输出目录

把 `PERSIST` 设为已挂载、可写且能跨运行保存的目录。以下第一条 Python 命令实际执行 500 个优化步，第二条默认只打印实验计划。示例中的 128 用户与 5,000 步用于演示独立入口。

```bash
export PYTHONPATH="$PWD/src"
: "${PERSIST:?Set PERSIST to mounted storage}"
mkdir -p "$PERSIST/m3"
python -m recsys_gr.generative.training --device cuda --amp bf16 --n 200000 --group g0 --seed 42 --batch 128 --benchmark-steps 500
python -m recsys_gr.generative.matrix --root "$PERSIST/matrix" --n 200000 --stage all --short-observation --compare --steps 5000 --continue-steps 500 --every 500
```

测速以 CUDA 同步划定边界，从 500 步中去掉前 20 步热身，保留数据组装、传输、前反向与参数更新。默认报告写到 `work/m3/*.benchmark.json`。`samples_per_sec` 数的是用户，`groups_per_sec` 数的是可达点击组。同一用户可贡献多组，所以不能用组吞吐直接推算遍历全部用户的时间。`estimated_epoch_minutes` 按有效用户估算，`max_memory_allocated_gib` 只计 PyTorch 峰值分配量，不能当作设备总占用。

正式[生成路双库校准](../reports/cloud_500k/calibration_B.json)在 A100-SXM4-80GB 上使用 BF16、每微批 256 位用户、梯度累积 2 次。扩库后，V-B 可达率提高 6.66 个百分点，而实测每步仅多约 4 毫秒。下表是训练计时，不能用来估算单请求服务延迟。

| 候选库 | 稳态步时 | 用户吞吐 | 峰值分配显存 |
|---|---:|---:|---:|
| [20 万](../reports/cloud_500k/B_200000.benchmark.json) | 111.62 ms | 4,587 人/秒 | 3.45 GiB |
| [50 万](../reports/cloud_500k/B_500000.benchmark.json) | 115.52 ms | 4,432 人/秒 | 4.06 GiB |

确认计划后，给矩阵入口加 `--run` 才逐项执行。只跑 CE 用 `--stage ce`，可去掉 `--short-observation`。执行偏好对照需明确接受短随访方案，加入 `--hard` 才会额外运行困难负例诊断。若目标或对应最佳检查点已存在，矩阵会拒绝覆盖，此时应直接恢复被中断的单任务，或选择全新目录。

### 2.2　训练按组归一化的交叉熵

一个点击时间组可能包含多个可达广告。若将每个目标当成一次独立请求，多点击组就会获得更高权重。记 $\mathcal R$ 为当前批次有库内目标的组，$Y_r$ 为组 $r$ 中可达的去重正例，$s_{i\ell}$ 为物品 $i$ 的第 $\ell$ 个码字，$H_r$ 为严格早于目标组的历史。训练对每个广告的三步取平均，再对组内目标和请求组依次取平均。

$$
\mathcal L_{\mathrm{groupCE}}=
-\frac{1}{|\mathcal R|}\sum_{r\in\mathcal R}
\frac{1}{|Y_r|}\sum_{i\in Y_r}
\frac{1}{3}\sum_{\ell=1}^{3}
\log\pi_\theta(s_{i\ell}\mid H_r,s_{i,<\ell}).
$$

训练流按用户洗牌，一次取出每名用户的全部可达训练组。AdamW 默认学习率为 0.0003，可指定线性预热，默认预热后保持恒定。每步将梯度范数裁剪到 1，遇到非有限梯度立即报错。自动混合精度使用 BF16，词表对数概率保留 FP32。

下面用 G3 演示周期验证。先运行未注释的训练命令，只有在中断重连后才执行最后一行。

```bash
ck="$PERSIST/m3/g3_42.pt"
cfg=(--device cuda --amp bf16 --n 200000 --group g3 --seed 42 --batch 128 --accum 1 --steps 5000 --warmup 50 --eval-every 500 --eval-limit 0 --eval-batch 32 --patience 3 --save-every 100 --output "$ck")
python -m recsys_gr.generative.training "${cfg[@]}"
# 中断重连后只执行下面这条，沿用上方变量
# python -m recsys_gr.generative.training "${cfg[@]}" --resume "$ck"
```

该配置每 500 步在完整 V-B 上以束宽 $W=100$ 计算全分母 HR@50。连续三次未改善就停止，最佳权重写到 `g3_42.best.pt`，最新状态留在 `g3_42.pt`。调试时可用 `--eval-limit` 截取部分请求，不能用这组结果替换全量选模。固定步数的正式训练在阶段末单独回放。

若显存不足，可在**新实验开始前**把 `128×1` 改成 `64×2`，偏好阶段同时将每微批 `--pair-batch` 从 32 调到 16。累积时 CE 按每微批实际可达组数加权，偏好损失按微批平均。有效批量相同不保证随机流或浮点归约顺序相同，不能在精确恢复时临时更改。

## 3　断线后怎样接回同一次训练

`--init` 和 `--resume` 互斥。选择依据是想从同一权重开始**新实验**，还是继续**未完成的原实验**。

| 问题 | 新分支 `--init` | 原阶段恢复 `--resume` |
|---|---|---|
| 读哪个文件 | 同目录规模、同组、同种子且架构与 Trie 相符的 CE 或等步 CE 权重 | 本阶段最近一次完整写入的检查点 |
| 步数怎么计算 | 源阶段起点加已完成步数得到新起点，`--steps` 只计新增预算 | `--steps` 是原阶段的总预算，必须大于已保存步数。已完成 2,500 步、预算 6,000 步时只补 3,500 步。 |
| 优化器和数据流 | 重新创建优化器和调度器，配对分支以相同起点与种子获得相同 CE 用户流 | 恢复优化器、调度器、数据游标、偏好分层采样状态、参考权重、累计统计、最佳值与连续未改善次数 |
| 写到哪里 | 新路径，禁止覆盖起始参考 | 通常沿用原输出路径，原子替换最近状态 |

**恢复时还要还原随机数生成器（RNG）。** 检查点包括 Python、NumPy、PyTorch CPU 和 CUDA 随机状态。CUDA 按进程内可见顺序存各卡状态，加载前检查设备类型、可见卡数与逻辑卡号。旧检查点若没有单列逻辑卡号，使用设备参数中的索引，未指定时按 0 处理。即使这些检查通过，不同物理卡、驱动和内核仍可能出现浮点差异。

[恢复检查](../src/recsys_gr/generative/training.py)还会核对训练和验证批量、精度、梯度累积、学习率、偏好设置与早停配置。采用余弦退火的阶段不能改变总步数，否则同一步的学习率会变化。CE 一旦达到早停阈值，恢复会在首次参数更新前拒绝运行，追加预算也不会重启。若希望比较后训练目标，应转用已选定的 CE 文件创建独立分支。

| 用途 | 参数示例 | 文件与写入时机 |
|---|---|---|
| 独立测速 | `--benchmark-steps 500 --output "$PERSIST/m3/B_200000.pt"` | 计时结束后写同目录的 `B_200000.benchmark.json`，再保存 `B_200000.pt`。 |
| 双卡脚本测速 | B 侧 `calibrate` | 在 `$PERSIST/official/` 下生成 `B_N.benchmark.json` 和 `B_N.pt`，N 取 200000 或 500000。冒烟运行使用独立目录。 |
| 周期保存 | `--output "$PERSIST/m3/g0.pt" --save-every 250` | 每 250 个优化步及阶段末替换 `g0.pt`，启用周期评估时另存改善后的 `g0.best.pt`。 |
| 续跑原阶段 | `--resume "$PERSIST/m3/g0.pt" --output "$PERSIST/m3/g0.pt"` | 其余配置沿用原命令，只补剩余预算。 |

测速不能和恢复、周期验证或周期保存同时启用。若省略 `--output`，默认文件名包含步数，变更预算后文件名也会变。保存间隔只决定本地写入频率，远端中断后能找回哪一步还取决于持久目录的实际同步进度。

## 4　六种续训模式如何做等步比较

### 4.1　先确定正负路径从哪里开始不同

从同一初始 CE 权重分出纯交叉熵续训（`ce-eq`）和直接偏好优化（`prefix`）两支，在 G0、G3 上各做一次，形成 $2\times2$ 对照。各支使用相同步数和 CE 用户流，均以末步比较，周期诊断不会缩短续训预算。下面的命令沿用第 2 节的最佳检查点，仅演示其中一支。

```bash
python -m recsys_gr.generative.training --n 200000 --group g3 --seed 42 --device cuda --amp bf16 --batch 128 --pair-batch 32 --mode prefix --variant pairs --init "$PERSIST/m3/g3_42.best.pt" --steps 500 --save-every 100 --output "$PERSIST/m3/g3_42_prefix.pt"
```

[偏好样本](DATA_PIPELINE.md)默认使用严格随访 `pairs_p95`，显式传入 `--variant pairs` 才选择 30 分钟版本。训练默认只取同秒行，`--prior` 才会允许前置曝光补样。严格同秒共同集在两库都不足预定的 5 万对，且严格 V-B 没有合格对，故本文短观察实验只作探索性比较。

令 $\ell^*$ 为正负 SID 首次不同的位置，$d_{\theta,\ell}$ 为策略沿正、负各自真实前缀计算的第 $\ell$ 步对数概率差。首分叉差 $F_\theta=d_{\theta,\ell^*}$ 比较的是相同上下文和相同前缀下的两个码字，完整路径差 $D_\theta=\sum_{\ell=1}^3d_{\theta,\ell}$ 还包括分叉后不同前缀上的预测。下标 0 表示冻结的起始模型，$b(x)=\log(1+\exp x)$ 表示 softplus。正负完全同叶的样本不进入偏好项。

| `--mode` | 单对损失 $d$ | 与对照相比改变了什么 |
|---|---|---|
| `ce-eq` | $0$ | 只增加原目标的训练步数，衡量继续训练本身的改善。 |
| `prefix` | $b(-\beta(F_\theta-F_0))$ | 只在首个分叉码比较相对冻结参考的变化。 |
| `full` | $b(-\beta(D_\theta-D_0))$ | 保留参考校正，改用三步累计差。 |
| `simpo` | $b(m-\beta D_\theta/3)$ | 不用参考，按平均每码的对数概率差施加间隔。 |
| `margin` | $\max(0,m-D_\theta)$ | 不用参考，只惩罚三步总差尚未达到间隔的对。 |
| `hard` | 与 `prefix` 相同 | 尝试用 64 维内容余弦最接近正例的同秒合法曝光替换负例，不能启用 `--prior`。 |

### 4.2　让细层得到足够样本，又保持原始分布

每微批 32 对中固定抽 24 对首层分叉与 8 对第二或第三层分叉，故 `--pair-batch` 至少为 4 且必须能被 4 整除。若直接取均值，就会把细层权重放大到 25%。为保持总体目标，[损失函数](../src/recsys_gr/generative/objective.py)按细层真实占比 $p$ 合并两组均值。

$$
\mathcal L=\mathcal L_{\mathrm{groupCE}}+\lambda_p\big[(1-p)\bar d_1+p\bar d_{2,3}\big].
$$

一期默认 $\beta=0.1$、$m=0.5$、$\lambda_p=0.1$，50 万短随访训练集取 $p=8167/95151$。只有 `--fine-boost` 消融把目标中的 $p$ 固定为 0.25。参考模型单独冻结，配对分支在两侧都关闭 dropout，策略保留梯度，结束后恢复 CE 训练模式。这样初始权重相同时不会因随机失活引入虚假的偏好差。

按层累计的 `win_sum` 记录目标函数间隔为正的次数，平分计半。不同模式的间隔定义不同，不能将其当成真实曝光评测的胜率。[困难负例审计](../reports/generative_hard_audit.json)在 20 万、50 万库分别检查了短随访 73,040、95,151 对和严格随访 6,248、10,641 对。排除库外项、用户训练期已点击广告以及任一码表不可分的行后，四组均没有第二个合法负例。`hard` 与原始行相同，不能据此识别更换负例的效果。

### 4.3　等步后还能观察到多少增益

[一期三种子配对实验](../reports/cloud_500k/summary_44_runs.json)先在每位用户内分别计算 `prefix` 与 `ce-eq` 的三种子平均命中率并相减，再比较两张码表的差值。表中单位为百分点，采用 10,000 次用户簇配对重采样计算 95% 置信区间。

| V-B 比较 | 平均差 | 95% 区间 |
|---|---:|---:|
| G0 上的首分叉优化相对等步 CE | −0.0090 | [−0.0169, −0.0008] |
| G3 上的首分叉优化相对等步 CE | −0.0028 | [−0.0108, +0.0051] |
| 两者的差中差，G3 减 G0 | +0.0062 | [−0.0051, +0.0174] |

首分叉优化在 G0 上略低于等步 CE，差中差区间也跨过零。现有结果没有支持协同码表能稳定放大偏好训练收益，因此主融合保留纯 CE 路线。

## 5　把同一份生成权重交给 M4 融合精排

[生成路导出器](../src/recsys_gr/generative/export.py)先校验检查点与 Trie，再对每条请求计算束内路径和叶内条件分数，按最终物品分取前 100。训练精排和评估精排必须来自同一份生成器权重。下例使用同一检查点分别生成两份缓存。

```bash
python -m recsys_gr.generative.export --checkpoint "$PERSIST/m3/g3_42.best.pt" --split va_all_requests --output "$PERSIST/m3/gen_va.npz" --device cuda --amp bf16 --width 100 --batch 32
python -m recsys_gr.generative.export --checkpoint "$PERSIST/m3/g3_42.best.pt" --split vb --output "$PERSIST/m3/gen_vb.npz" --device cuda --amp bf16 --width 100 --batch 32
```

`va_all_requests`、`va_all`、`va` 都指 V-A 的 491,096 个合格组，`va_last` 仅有每用户末组的 246,444 条，不能直接替代全组训练列表。`vb` 包含 246,977 条请求，默认 `--limit 0` 全取。Test 只由[预注册终测流程](BLIND_TEST.md)访问，日常重建无需解锁。

| NPZ 字段 | 数据布局 | 约定 |
|---|---|---|
| uid、req_idx | int32[Q] | 用户映射 ID、绝对历史排他上界，联合定位请求 |
| slots、valid | int32、bool [Q,100] | 目录槽位从 0 起，空位 −1 与 false |
| scores、path_logp | float32 [Q,100] | 路径加叶内条件 log 概率、路径 log 概率，空位 −∞ |
| leaf_size | int32[Q,100] | CSR 叶长，空位 0 |
| meta | JSON 字符串 | split、n、group、width、catalog_hash、trie_hash、model_hash、request_hash，以及逐数组 SHA-256 的 source_hashes |
| meta.inference | JSON 对象 | amp（off 统一写作 fp32）、batch、device、torch。旧缓存可能缺少此对象，此时精度未知 |

[共享缓存读取器](../src/recsys_gr/ranker/cache.py)检查请求顺序、候选类型、唯一性、空位和摘要。模型文件的 SHA-256 在导出前后各算一次，防止导出中途权重被覆盖。束宽很小时，合法项甚至可能少于 50 个，读取槽位前必须用 `valid` 掩码排除 −1。导出、融合和服务回放须固定推理精度，已声明的精度冲突会被拒绝。若要研究精度影响，应另存缓存并比较候选交集。

## 6　二期如何复现续训、全叶校验和邻域锚定

一期留下两个问题。生成器多训练几千步是否仍在改善？如果真实路径已经进入搜索束，截断到 100 件时又丢掉了多少目标？[二期编排](../scripts/colab/phase2.py)先查收敛，再比较候选池和协同信号位置，最后单独测试偏好约束。四类任务合计 27 项成功执行记录，详见[参数与权重清单](../reports/cloud_500k/phase2/jobs.json)。

```bash
export PYTHONPATH="$PWD/src"
python scripts/colab/pipeline.py phase2 plan
python -m recsys_gr.generative.training --help
python -m recsys_gr.generative.anchors --help
python -m recsys_gr.ranker.verification --help
```

### 6.1　从同一份 6k 权重分叉到 12k

正式编排把输出放在独立的 `$PERSIST/phase2` 下。下例演示新账本的第一项任务。先把 `G0_6K` 指向一期 50 万库种子 42 的纯 CE 权重，按实际计费填入 `ACTUAL_CU`（二期累计已用）、`RESERVE_CU`（本次预留）和 `RATE_CU_H`（小时费率）。每次运行前都要刷新这些值。

```bash
python scripts/colab/pipeline.py phase2 run --job constant --seed 42 \
  --init "$G0_6K" --total 12000 --device cuda \
  --actual "$ACTUAL_CU" --reserve "$RESERVE_CU" --rate "$RATE_CU_H"
```

将任务名改为 `cosine` 可从相同权重走余弦退火。底层训练器实际收到 `--mode ce-eq --init "$G0_6K" --base-step 6000 --steps 6000 --lr 0.0003`。`--min-ratio 1` 保持恒定学习率，`--min-ratio 0.1` 将末步降至 0.00003。这里编排层的 `--total` 是累计步数，训练器的 `--steps` 是新阶段预算，不能把二者都填成 12000。

`--probe-steps 6000 7000 9000 12000` 按累计步数记录负对数似然、路径存活、物品命中和热度分桶。**周期验证的 `--eval-limit 0` 表示完整 V-B，收敛探针在相同参数下只取 4,096 条开发请求。** 两支都完成后执行 `python scripts/colab/pipeline.py phase2 close`，编排器核对请求摘要并按 12k 探针的物品 HR@50 选择日程。本次选定恒定学习率。16k 要有额外配对证据才可延长，不能从盲测反选训练长度。

阶段账本按顺序检查依赖、上游文件摘要与预算，计划上限 120 CU，另设 140 CU 硬保护。预算检查依赖调用者提供的实耗和费率，不能代替平台账单。下两节给出模块级复现命令，便于单独验证接口。它们不写编排账本，请使用独立输出目录，正式阶段仍由 `phase2 run` 和 `close` 管理。

### 6.2　固定生成路径，比较历史输入与全叶候选

历史增强组 `G0-B` 在初始训练与续训两阶段都传 `--group g0 --behavior`。每个历史事件额外读取 64 维门控协同向量，库外与填充补零，经过零初始化的 64→256 投影加入事件特征。输出 SID 不变，所以这项对照只改变历史端。`behavior-cont` 必须接同种子 `behavior` 检查点，不能从普通 G0 中途打开这个开关。

候选端则冻结生成器，用 `verifier_pool` 取最后一个有效状态作为查询，并右对齐输出最近 31 个有效历史状态。对同一束宽 $W=100$，`C100` 保留联合分最高的 100 件物品，`C+` 补齐这 100 件所在的叶，`Cfull` 则展开全部入束叶，均衡码表最多 800 件。池内上限统计只回答目标是否存在，重排器能否把它推入前 50 还要另测。

下面以选定的 12k 权重为例。第一条校验命令在末尾传入空的 `--models`，只核算候选池。第二条用新输出目录训练默认的四种校验器。替换 `--pool` 时也要同时更换输出目录。

```bash
g12="$PERSIST/phase2/constant-42.pt"
out="$PERSIST/m3/phase2-replay"
mkdir -p "$out"
python -m recsys_gr.ranker.verification --checkpoint "$g12" --output "$out/oracle-full" \
  --device cuda --amp bf16 --seed 42 --pool Cfull --protocol temporal --models
python -m recsys_gr.ranker.verification --checkpoint "$g12" --output "$out/verify-full" \
  --device cuda --amp bf16 --seed 42 --pool Cfull --protocol temporal
```

[校验器](../src/recsys_gr/ranker/verification.py)的 `temporal` 协议用验证窗中点 $T_v$ 隔开训练与评测，在早半窗 237,023 条 V-A 请求上训练，在晚半窗 163,331 条 V-B 请求上比较。分块打分前先按完整池统计特征，空槽不当负例。仅用离散码的原型、加入内容的 `V0`、再加入行为的 `Vb` 和参数量匹配的局部激活模型 `MatchedDIN` 必须在相同池与相同切片下比较，不能直接和完整 V-B 排名。

### 6.3　在偏好训练时保护束外相邻路径

对单个训练样本，首分叉损失只约束一对广告的相对次序。为了检查模型在提高正负差距的同时是否扰动了周围路径，[离线锚点构建器](../src/recsys_gr/generative/anchors.py)用冻结的 12k G0 在训练同秒共同集上解码 16 条参考路径。先排除束内叶、同秒已知正例与配对负例所在叶，再从束外分别取 8 个共享前两码的叶和 8 个只共享首码的叶。某组不足时从另一组补齐，按完整叶键去重，避免同叶别名重复计权。

每对最多含 16 个邻居。训练时对正负例和这些邻居共用一次历史编码，将最多 18 条路径的前两个码字并行解码。设 $q_0$ 和 $q_\theta$ 为冻结参考与当前策略在有效邻居集合上对三步累计分做 softmax 得到的分布，$\mathcal E$ 为至少有两个有效邻居的样本集合。二期锚定目标为

$$
\mathcal L_{\rm anchored}=\mathcal L_{\rm groupCE}
+0.3\big[(1-p)\bar d_1+p\bar d_{2,3}\big]
+0.1\,\underset{r\in\mathcal E}{\operatorname{mean}}\,
D_{\rm KL}(q_{0,r}\Vert q_{\theta,r}).
$$

有效邻居少于两个时只跳过相对熵（KL）项。如果整批都不合格，KL 贡献为零。该约束保护邻居之间的相对分布，无法固定整个邻域占据的总概率。参考分数离线保存，部署时不额外运行参考生成器。

```bash
python -m recsys_gr.generative.anchors "$g12" "$out/anchors.npz" \
  --device cuda --amp bf16 --batch 64 --seed 42
python -m recsys_gr.generative.training --n 500000 --group g0 --seed 42 \
  --device cuda --amp bf16 --batch 256 --accum 2 --mode anchored \
  --init "$g12" --base-step 12000 --steps 2000 --lr 0.00003 \
  --variant pairs --pair-batch 32 --weight 0.3 --anchor-weight 0.1 \
  --anchor-cache "$out/anchors.npz" --save-every 250 --output "$out/aligned.pt"
```

锚点缓存必须使用新文件名。读入时核对参考权重、样本行、SID、Trie、候选顺序、精度和种子，恢复时还会核对缓存文件摘要。`anchored` 只接受纯 G0、短随访同秒对，不能同时启用行为输入、前置样本或细层增强。将 `--anchor-weight` 设为 0 可做无 KL 对照，另起 `ce-eq` 分支时去掉锚点专用参数，并保持相同起点、学习率与 2,000 步预算。

[种子 42 的正式配对结果](../reports/cloud_500k/phase2/alignment.json)中，锚定组相对等步 CE 的曝光分组 AUC（GAUC）变化为 −0.0941 个百分点，95% 区间为 [−0.5031, +0.3136]。第一项判据没有通过，实验按计划停止增加种子。该比较同时改变偏好权重和邻域约束，不能据此单独断言 KL 有效或无效。

## 7　如何读本地回归结果

下面的测试分别验证梯度、恢复、文件契约和降级路径。小步联调只需能稳定重现同一请求的结果，正式检索质量和 A100 时延应查[一期报告](CLOUD_500K_RESULTS.md)与[二期报告](PHASE2.md)。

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

CPU BF16 运行时，PyTorch 在 RMSNorm 输入与权重类型不同时会提示切换到非融合实现。上述零差结果仅覆盖记录中的软件和设备组合。重新部署时仍应在目标设备上检查推理精度、候选顺序、峰值显存和服务延迟。
