# TencentGR-1M · 稠密检索与生成式召回如何互补？

给定用户过去的曝光和点击，如何从 **50 万条广告**中找出下一次可能点击的 50 条？本项目用同一份历史做两种检索。稠密路计算用户与每条广告的向量相似度，生成路预测广告的三级语义 ID，再从对应的候选中找出具体广告。两路各取 100 条，合并去重后由 DIN + DCN-v2 精排。

**在按时间留出的 411,372 条盲测请求上，双路精排比最强稠密单路多命中 4,537 条。** HR@50 从 2.1579% 提升至 **3.2608%**，相对提升 **51.1%**。这是完整系统的离线对照，包含新增召回路与精排器的共同贡献。

[盲测结果](docs/BLIND_TEST.md) · [双路融合与压测](docs/CLOUD_500K_RESULTS.md) · [协同信号消融](docs/PHASE2.md) · [代码导航](#代码导航) · [复现步骤](#复现)

## 系统架构

同一条被点击的广告，稠密路排第 70，生成路排第 3。两路合并后，按名次加权的 RRF 把它排在第 32，DIN + DCN-v2 把它排在第 1。[查看这条验证集请求的回放](reports/cloud_500k/fusion/vb/cases.md#双路共同候选进入精排前-50-且名次高于两条单路)

[![一期双路召回架构。蓝色分支做全库向量检索，橙色分支生成三级语义 ID。两路各取前 100，合并去重后精排出前 50。金色菱形标出同一条广告的名次。](docs/architecture.svg)](docs/architecture.svg)

图中的行为序列、向量和树路径为示意，名次来自同一条 V-B 请求。二期另测了生成路内部的候选校验器 **MatchedDIN**，它在双路合并前工作。图中的 **DIN + DCN-v2** 负责合并后的最终排序。

### 从一次请求读懂代码

1. [构造请求](src/recsys_gr/data/samples.py)　把同一秒的点击作为一组目标，模型只能看到这组点击之前的历史。[数据流水线](docs/DATA_PIPELINE.md)
2. [稠密检索](src/recsys_gr/dense/model.py) 与 [生成检索](src/recsys_gr/generative/search.py)　对照 `exact_topk` 和 `retrieve`，看全库打分与受前缀树约束的束搜索如何各自选出 100 条候选。
3. [合并与精排](src/recsys_gr/ranker/model.py)　从 `merge` 跟到 `Ranker`，结合[真实请求回放](reports/cloud_500k/fusion/vb/cases.md)，观察单路排名靠后的广告如何进入最终前 50。
4. [评测](src/recsys_gr/eval/blind_metrics.py)　分别统计候选池是否包含目标、最终列表是否命中，区分召回遗漏和排序损失。[指标定义](docs/MODEL_AND_EVAL_SPEC.md)

## 独立时间窗盲测

HR@50 表示前 50 条中至少包含一个点击目标的请求比例。仅 25.2851% 的测试请求有目标落在冻结广告库内，所有请求均计入分母。评测前锁定了 25 份权重和 31 组方案。下表给出按用户配对重采样 10,000 次得到的 95% 置信区间。

| 问题 | Test HR@50 | 差值及用户配对 95% 区间（百分点） |
|---|---|---|
| 历史端加行为向量，12k G0 → G0-B，三种子主检验 | 1.7156% → 1.7011% | −0.0145 [−0.0290, +0.0002] |
| 相同全叶池，内容校验 V0 → 协同校验 Vb | 1.9275% → 2.0354% | +0.1079 [+0.0895, +0.1259] |
| 稠密 B2 → 一期双路 DIN + DCN-v2 | 2.1579% → **3.2608%** | +1.1029 [+1.0638, +1.1423] |
| 一期双路 DIN → 二期双路 DIN | 3.2608% → 2.9117% | −0.3491 [−0.3826, −0.3158] |

**输入端的收益未在盲测中得到确认。** 三种子 G0-B 对 G0 是唯一预注册主检验，区间跨过零。候选端 Vb 相比 V0 的增益则出现在固定生成器、同一候选池的单种子对照中。

**候选并集扩大，最终命中却减少。** 二期双路 Top-100 并集多覆盖 628 个请求，DIN 排回 50 位后反而少命中 1,436 个。两期精排训练窗口不同，无法隔离生成器、校验器和训练数据变化的影响。除主检验外，这些比较均为探索性分析。

[完整盲测与中断续算说明](docs/BLIND_TEST.md) · [预注册摘要](reports/cloud_500k/blind/preregistration.json) · [31 组结果与配对区间](reports/cloud_500k/blind/metrics.json)

## 一期验证结果

[44 项召回实验](reports/cloud_500k/summary_44_runs.json) · [融合与压测数据](reports/cloud_500k/fusion/) · [原始实验设计](生成式推荐项目计划书.md)

**双路召回加 DIN + DCN-v2 精排在 V-B 上达到 7.6331% HR@50。** 相比最强单路 B2-42，HR@50 提高 2.367 个百分点（相对提升 44.95%），NDCG@10 从 1.0379% 升至 2.3207%（相对提升 123.6%）。相比加权 RRF，HR@50 提高 2.1982 个百分点。[六种方法的指标与配对置信区间](reports/cloud_500k/fusion/vb/suite.md)均基于同一批验证请求。

V-B 共 246,977 个请求，库外目标保留在分母，候选库覆盖率 43.30%。两路 Top-100 并集命中 21,975 个请求（8.8976%），精排后的 Top-50 保留其中的 85.79%。V-B 同时用于选模。独立时间窗的结果见[预注册终测](docs/BLIND_TEST.md)。

项目以 89,432,986 条清洗后事件和 50 万冻结候选为基础，完成 44 项 A100 召回实验（179,000 个优化步），另做融合训练、四档束宽压测与六类故障注入。

### 验证集对照

| 问题 | V-B 全量 HR@50 | 结论 |
|---|---|---|
| 行为向量能否改善 HSTU？ | B1 4.8328% → B2 **5.2661%** | 种子 42 净增 1,070 次命中，配对 95% 区间为 +0.3660 至 +0.4988 个百分点 |
| 加深模型是否持续有效？ | 512 维的 2 / 4 / 8 层分别为 4.8454% / 5.1017% / 4.9778% | 固定 6,000 步，四层最高 |
| 行为一致性门控能否改善分词？ | 三种子均值 G0 3.8662%，G2m 3.6829%，G3 3.6886% | G3 未超过纯内容 G0，相对同资格对照 G2m 的差值区间包含零 |
| 偏好对齐能否超过等步续训？ | G0 的 CE-eq 4.0457%，Prefix-DPO 4.0367% | 三种子均值未提升。G3 上也未观察到稳定增益 |
| 双路如何合成 Top-50？ | RRF 5.4349%，线性 5.5965%，MLP 5.7556%，DIN + DCN-v2 **7.6331%** | 相比 RRF 净增 5,429 次命中，配对 95% 区间为 +2.1277 至 +2.2622 个百分点 |

**精排的收益主要来自单路排名靠后的候选。** B2-42 与 G0-42 各取 Top-100，去重后排回 50 位。在两路原始 Top-50 均未命中的请求中，DIN 命中 4,058 条，RRF 命中 196 条，差额占总净增的 71.1%。[查看分组统计](reports/cloud_500k/fusion/paired_hits.json)和[回放案例](reports/cloud_500k/fusion/vb/cases.md)。

束宽 100、单请求、BF16 时，双路召回至精排的 A100 单机回放 P50 / P95 / P99 为 **29.72 / 30.87 / 32.71 ms**。批量 64 时，束宽 50 和 100 的吞吐分别为 1,814.3 和 1,687.9 请求/秒。计时不含网络和排队。详见[四档束宽对比](reports/cloud_500k/fusion/pareto.json)和[六类故障回退结果](reports/cloud_500k/fusion/bench.json)。

## 二期验证结果

行为信息在不同位置产生了不同效果。头部广告写入行为信号后，共用前两码的概率达到纯内容码表的 2.09 倍。二期保留纯内容地址，分别测试历史输入和物品打分。

| 改动 | V-B HR@50 | 对照范围 |
|---|---|---|
| G0 → G0-B，给历史加入连续协同 | 4.3599% → 4.4598% | 三种子，12k 步，全 V-B |
| V0 → Vb，给候选加入连续协同 | 3.5137% → 3.7770% | 固定 G0 全叶池，种子 42，晚半窗 |
| Vb → MatchedDIN，替换目标注意力 | 3.7770% → 3.9092% | 同一池、同一切片，参数量相差不到 1% |
| 等步 CE → 锚定首分叉偏好 | 4.6604% → 4.6502% | 全 V-B，曝光胜率未通过扩种条件 |

全 V-B 和晚半窗分别有 246,977 和 163,331 个请求。后者的库内可达率更低，两表只在各自的同一批请求上比较。详见[四项诊断、27 项任务及负结果](docs/PHASE2.md)和[统计文件](reports/cloud_500k/phase2/)。

## 代码导航

| 模块 | 输入与主要处理 | 输出 |
|---|---|---|
| [M0 数据](src/recsys_gr/data/) | 用户曝光和点击序列、匿名属性、两路预训练向量。按全局时间切分，校准内容空间，排除延迟点击伪负例 | 列存历史、评测请求、冻结库、分群留一统计、偏好对 |
| [M1 稠密召回](src/recsys_gr/dense/) | HSTU 编码因果历史，采样 Softmax 用 LogQ 纠偏 | 用户表示与全库精确检索 Top-100 |
| [M2 语义 ID](src/recsys_gr/tokenizer/) | [均衡残差量化与 C-SID](docs/TOKENIZER_CSID.md)，对照 EMA RQ-VAE | 三层 SID、前缀掩码与叶倒排表 |
| [M3 生成召回](src/recsys_gr/generative/) | HSTU、带锚点掩码的交叉注意力、[Prefix-DPO](docs/M3_TRAINING.md)、Trie 约束束搜索 | 叶内消歧后的 Top-100、路径分数与叶大小 |
| [M4 融合](src/recsys_gr/ranker/) | V-A 训练，双路去重，RRF、线性、MLP、目标注意力与 DCN-v2 对照 | 最终 Top-50 |
| [M5 / M6 评测](src/recsys_gr/eval/) | [请求与指标契约](docs/MODEL_AND_EVAL_SPEC.md)、配对统计、延迟与降级测试 | 召回指标、分桶与服务回放报告 |
| [候选校验](src/recsys_gr/ranker/verifier.py) | 冻结历史、分层 ID、内容及行为向量，按叶展开后分块评分 | 物品级校验分、叶内与跨叶分解 |
| [冻结评估](src/recsys_gr/eval/blind.py) | 预注册模型与时间切分、候选池、配对统计 | 各组指标、上限与置信区间 |

## 复现

本地使用 Python 3.12。下面的 Bash 命令从仓库根目录执行。Windows 环境设置见[数据指南](docs/DATA_PIPELINE.md)。PyTorch 单独安装，GPU 环境保留与 CUDA 匹配的版本。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
export PYTHONPATH="$PWD/src"
python -m pytest -q
bash scripts/colab/card_a_dense_ranker.sh plan
bash scripts/colab/card_b_gen_dpo.sh plan
python scripts/colab/pipeline.py phase2 plan
```

查看报告、列出训练矩阵和运行独立测试都无需 GPU。完整数据环境下通过 144 项测试。缺少真实数据时，依赖本地快照的测试会跳过。以下步骤会下载 [TencentGR-1M](https://huggingface.co/datasets/TAAC2025/TencentGR-1M) 的核心子集并重建派生文件，建议在独立副本中执行。运行前请核对数据集使用条件和磁盘空间。

```bash
python prepare.py tencent --jobs 5
python -m recsys_gr.ranker.index
python -m recsys_gr.tokenizer.build --steps 8 --seed 42 --leaf-cap 8
python -m recsys_gr.tokenizer.ema --epochs 5 --batch 2048
python -m recsys_gr.tokenizer.ema --epochs 5 --batch 2048 --slow
python -m recsys_gr.tokenizer.report
python -m recsys_gr.tokenizer.compare --variant b81
python -m pytest -q
python scripts/colab/bundle_for_colab.py --profile full
python scripts/colab/bundle_for_colab.py --verify work/colab/full.zip
```

按[双卡手册](docs/COLAB_2xA100_RUNBOOK.md)生成外部摘要，在两个单卡进程分别校准，锁定共同目录后训练。分发包中只放训练必需文件，重新打包的字节数和摘要可能不同。仓库保留[源码](src/recsys_gr/)、[测试](tests/)、[原始数据清单](reports/files.json)、[派生数据校验](reports/validation.json)和汇总结果。用户日志、逐请求预测、模型权重和训练包均不公开。
