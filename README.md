# TencentGR-1M：工业级双路异构广告召回、全叶连续协同校验与融合精排系统

**在百万用户、8,943 万条真实曝光/点击事件与 50 万活跃广告候选库上，系统构建并严格检验「Meta HSTU 稠密向量检索」与「分层语义 ID 生成式检索」的跨范式互补机制、行为协同信号的注入位置，以及双路融合精排的质量与时延（一期 A100 单请求回放 P50 为 29.72 ms）。**

[![Dataset](https://img.shields.io/badge/Dataset-TAAC2025%2FTencentGR--1M-0A66C2)](https://huggingface.co/datasets/TAAC2025/TencentGR-1M)
[![Scale](https://img.shields.io/badge/Scale-89.4M_Events_%C2%B7_500K_Ads-1E293B)](docs/DATA_PIPELINE.md)
[![Blind Test](https://img.shields.io/badge/Blind_Test_%28411K_Reqs%29-3.26%25_HR%4050_%28%2B51.1%25_vs_Dense%29-059669)](docs/BLIND_TEST.md)
[![A100 Latency](https://img.shields.io/badge/A100_BF16_Latency-B1_P50_29.7ms_%C2%B7_B64_1688_QPS-D97706)](docs/EXPERIMENT_CODEBOOK.md#latency)
[![Tests](https://img.shields.io/badge/Pytest-144_Passed-4338CA)](tests/)

> **快速导航**：[**📖 实验代号词典与全组合终测/时延总表（必读入口）**](docs/EXPERIMENT_CODEBOOK.md) · [**终极盲测报告 (`Test`)**](docs/BLIND_TEST.md) · [**一期 50 万库双路融合与压测**](docs/CLOUD_500K_RESULTS.md) · [**二期协同信号位置消融与全叶校验**](docs/PHASE2.md) · [**数据底座 (`M0`)**](docs/DATA_PIPELINE.md) · [**分词器与 C-SID (`M2`)**](docs/TOKENIZER_CSID.md) · [**生成训练 (`M3`)**](docs/M3_TRAINING.md) · [**模型与评测规范 (`M1/M4/M6`)**](docs/MODEL_AND_EVAL_SPEC.md) · [**双卡 A100 复现手册**](docs/COLAB_2xA100_RUNBOOK.md)

---

## 一、 项目解决什么问题？核心发现是什么？

在真实的工业广告推荐场景（`TAAC2025/TencentGR-1M`，含 90.2% 曝光未点击与 9.8% 点击双反馈）中，给定用户在决策时刻 $t$ 之前的交互序列（$L \le 100$），系统需要在数十毫秒内从 **500,000 条活跃广告**中召回并精排返回 **Top-50** 推荐结果。

围绕这一真实工业问题，本项目通过 **一期 44 组召回 + 融合压测实验**、**4 项数据中心机制诊断**、**二期 27 项实验任务**以及 **411,372 条未来独立时间窗一次性预注册盲测（`Test`）**，回答了三个问题。下文的 HR@50 表示前 50 名至少命中一个点击目标的请求占比，pp 表示百分点。

1. **稠密检索和生成检索能互补多少？**
   - 在 `246,977` 条验证集（`V-B`）请求上，尽管生成式语义 ID 召回单路（`G0-42`，`HR@50 = 3.89%`）低于门控协同稠密召回（`B2-42`，`5.27%`），但**生成路在前 50 名中独自命中了 `3,161` 条请求**，双路 Top-100 并集上限达 `8.90%`。
   - 经 `DIN + DCN-v2` 目标交叉注意力重排至 Top-50 后，`V-B HR@50` 跃升至 **`7.6331%`**（较最强稠密单路相对提升 **`+44.95%`**，`NDCG@10` 提升 **`+123.6%`**，捕获双路并集上限的 **`85.79%`**）；在预注册的 **`411,372` 条未来独立盲测集 `Test`** 上，`HR@50` 从稠密单路的 `2.1579%` 提升至 **`3.2608%`**（相对提升 **`+51.1%`**，净增 **`4,537` 条命中请求**）。
   - **精排的收益主要来自候选列表后半段。** 两路前 50 名都没命中的请求中，加权倒数名次融合（RRF）从第 51 至 100 名找回了 `196` 条，`DIN + DCN-v2` 找回了 **`4,058` 条**。两者相差 3,862 条，占精排相对 RRF 净增命中的 **`71.1%`**。
2. **行为协同信号放在哪个位置更有效？**
   - ❌ **离散语义 ID 码表（`C-SID G3`）**。与纯内容码表 `G0` 相比，在训练期至少有 51 位不同用户点击过的广告中，随机抽两条共享前两层前缀的概率升至 **`2.09 倍`**。`G3` 在 `V-B` 和 `Test` 的整体命中率均低约 `0.18 pp`。前缀拥挤是值得追查的线索，现有实验尚未隔离其因果贡献。
   - ⚠️ **放进生成器历史输入侧（`G0-B`）在验证期有效**：保留纯内容 `G0` 码表、将连续协同向量加在生成器历史事件输入端，在近期 `V-B` 上三个种子的平均提升为 `+0.0999 pp`（95% CI `[+0.0744, +0.1266]`），但在后续时间窗的盲测集 `Test` 上未被确认（`-0.0145 pp`, CI 跨零）。
   - ✅ **全叶展开后的候选校验（`Vb` / `MatchedDIN`）**。保留束宽 `W=100` 命中叶的全部广告（`Cfull`），`Test` 池内可命中上限从 `2.4197%` 升至 `3.0953%`。在这个池中，参考 [N-best Verifier](https://arxiv.org/abs/2612.27573) 实现的 `NBV-proto` 给同叶广告相同的分数。引入物品级内容向量 $z_i$ 和门控协同向量 $g_i\hat{c}_i$ 后，`Vb` 的 HR@50 达 **`2.0354%`**。采用局部历史激活的 `MatchedDIN` 达 **`2.1409%`**，比原始 `joint` 打分相对提高 `21.0%`。它在晚半窗 `V-B` 高于稠密路 `B2`（3.91% 对 3.66%），在 `Test` 上与 `B2` 的差异未达到统计显著。
3. **同秒曝光偏好能否带来额外收益？**
   - 一期 `G0` 在 6,000 步后再训练 1,000 步纯交叉熵（`ce-eq`），`V-B` 三种子均值已提升约 `0.18 pp`。与各自的等步基线相比，一期首分叉 `Prefix-DPO` 和二期将偏好项权重从 0.1 提至 0.3、加入束外邻域 KL 约束的 `Anchored Prefix-PO` 均未在验证期同时改善检索命中率和曝光内 GAUC。盲测只纳入了一期偏好对照。

---

## 二、 系统总体架构与真实请求追踪

[![TencentGR-1M 双路异构召回、全叶连续协同校验与多阶段融合精排系统架构](docs/architecture.svg)](docs/architecture.svg)

> 图中生成路用 HSTU 编码历史，再由交叉注意力解码器预测语义码。二期可选的物品级校验器同时支持叶内消歧与跨叶重排。 `+51.1%` 与 `29.7 ms` 对应一期融合方案，分别来自盲测 HR@50 对照与 A100 离线回放。二期串联 `Vb` 的完整链路 P50 为 `68.16 ms`。

> **真实请求回放示例**（详见 [`reports/cloud_500k/fusion/vb/cases.md`](reports/cloud_500k/fusion/vb/cases.md)）：同一条被用户真实点击的目标广告，在 **M1 稠密路（`B2`）** 仅排在 **第 70 名**（若只用单路 Top-50 会直接漏召），而在 **M3 生成路（`G0`）** 排在 **第 3 名**；双路合并去重后，**固定权重的 RRF** 将其排在 **第 32 名**，最终 **M4 `DIN + DCN-v2` 融合精排** 结合用户历史目标交叉注意力与共召特征将其精准推上 **第 1 名**。

---

## 三、 核心实验结果总览

> 完整代号释义（`V-A / V-B / Tv / Test`、`B1 / B2`、`G0 / G2 / G2m / G3 / G0-B`、`V0 / Vb / MatchedDIN`）及全部 31 组盲测分桶与时延明细，请查阅 **[《实验划分、模型代号词典与全组合终测/时延总表》](docs/EXPERIMENT_CODEBOOK.md)**。

### 3.1 跨阶段标志性组合性能对比（50 万冻结活跃广告库）

> `Test` 唯一确认性主检验为 12k `G0-B` 相对 `G0` 的三种子平均 HR@50 差。其他对照均作探索性解读。表中配对差值直接由未舍入数据计算。

| 实验主线与对比组合 | 验证集 `V-B` `HR@50` | 独立盲测集 `Test` `HR@50` (`411,372` 请求) | 配对检验差值与 `95% CI`（盲测 `Test` 口径） | 核心技术结论 |
|---|---:|---:|---:|---|
| **M1 稠密骨干升级**：`SASRec (Legacy)` → `Meta HSTU (B1)` | `4.6988%` → `4.8328%` | `1.8523%` → `1.9343%` | `+0.0819 pp [+0.0476, +0.1160]` | 本配置下 HSTU 的整体 HR@50 更高 |
| **M1 连续协同物品塔**：`B1 (无协同向量)` → **`B2 (门控协同)`** | `4.8328%` → **`5.2661%`** | `1.9343%` → **`2.1579%`** | **`+0.2236 pp [+0.1869, +0.2601]`** | 连续输入侧注入协同大幅提升中频与整体召回 |
| **M2 分词器抗坍缩**：`30 轮 EMA RQ-VAE` → **`G0 均衡残差量化`** | `1.3997%` → **`3.8854%`** | — → `1.6909%` (6k) | 非空叶由 `6.66 万` 增至 **`34.29 万`**（单叶上限 `8`） | 本次训练中均衡量化保留了更多非空叶 |
| **M2 离散码表注入协同**：`G0 (纯内容)` → `C-SID G3 (码表门控)` | `3.8662%` → `3.6886%` (三种子均值) | `1.6909%` → `1.5079%` (6k) | **`-0.1830 pp [-0.2166, -0.1500]`** | 头部共前缀率升至 `2.09×`，中频与头部表现分化 |
| **M3 历史输入侧连续协同**：`12k G0` → `12k G0-B` (3 种子主检验) | `4.3599%` → **`4.4598%`** | `1.7156%` → `1.7011%` | `-0.0145 pp [-0.0290, +0.0002]`（`V-B +0.10pp`，盲测未确认） | 验证期收益未在盲测确认 |
| **二期全叶候选校验（同池）**：`joint` → `NBV-proto` → `V0` → **`Vb`** | `3.16% → 3.19% → 3.51% →` **`3.78%`** (晚半窗) | `1.7692% → 1.7223% → 1.9275% →` **`2.0354%`** | `Vb − V0`: **`+0.1079 pp [+0.0895, +0.1259]`**<br>`Vb − joint`: **`+0.2662 pp [+0.2392, +0.2929]`** | 叶内消歧和跨叶重排分别有效，两项增益不能直接相加 |
| **二期局部激活校验器**：`Vb` → **`MatchedDIN`（纯内容码表）** | `3.7770%` → **`3.9092%`** (反超同窗 `B2 3.66%`) | `2.0354%` → **`2.1409%`** (`NDCG@10 0.5519%`) | `MatchedDIN − Vb`: **`+0.1055 pp [+0.0858, +0.1257]`**<br>`MatchedDIN − B2`: `-0.0170 pp [-0.0625, +0.0277]` | 盲测差值区间包含零，仍无法断言两种方法等效 |
| **双路融合固定权重基线**：一期 `base_RRF` → 二期 **`enhanced_RRF`** | `5.4349%` (全 V-B) | `2.2328%` → **`2.3932%`** | **`+0.1604 pp [+0.1279, +0.1935]`**（并集多覆盖 `628` 条） | 两组使用不同的生成路，稠密路权重分别为 0.8 和 0.5 |
| **全系统终局融合精排**：最强单路 `Dense B2` → **`双路 + M4 DIN+DCN-v2`** | `5.2661%` → **`7.6331%`** (`+44.95%`) | `2.1579%` → **`3.2608%`** (`+51.1%`) | **`+1.1029 pp [+1.0638, +1.1423]`**（盲测多中 `4,537` 条） | 一期融合精排的盲测 HR@50 最高 |

尽管二期并集多覆盖了 628 条请求，`enhanced_din` 的盲测 HR@50 却从一期 `base_din` 的 3.2608% 降至 2.9117%，少命中 1,436 条。训练时间窗与候选源均发生变化，不能把差异单独归因于校验器。

### 3.2 离线回放的服务时延、吞吐与容灾指标（NVIDIA A100-40GB, BF16 实测）

- **主力配置（`W = 100`，双路召回 + 叶内消歧 + `M4 DIN+DCN-v2` 精排全链路）**：
  - **单请求低时延模式（`Batch = 1`）**：**`P50 = 29.72 ms` / `P95 = 30.87 ms` / `P99 = 32.71 ms`**（特征组装 `0.78 ms` + 稠密 HSTU `11.02 ms` + 生成束解码 `12.02 ms` + 叶消歧 `1.09 ms` + 融合精排 `4.80 ms`），峰值显存仅 **`2.31 GiB`**。
  - **高吞吐批处理模式（`Batch = 64`）**：系统吞吐达 **`1,687.9 QPS`**（`P95 = 39.52 ms`，峰值显存 **`2.53 GiB`**）；切至 `W = 50` 时吞吐达 **`1,814.3 QPS`**。
  - **二期全叶展开（`Cfull`）开销**：从截断 100 条改为展开 `W = 100` 全部叶成员（最多 800 条）的单请求 P50 增加 **`1.25 ms`**（`13.41 ms → 14.66 ms`）。 这只包括展开开销，加入 `Vb` 后生成路 P50 为 51.74 ms。
  - **六类故障自动降级**：`精排超时 → RRF`、`生成超时/空路径 → 稠密路`、`稠密异常 → 生成路`、`冷启动空历史/双路故障 → 静态热榜` 全部通过注入回放检验。

---

## 四、 工程代码导航：从一条请求读懂 `M0 ~ M6`

[src/recsys_gr/](src/recsys_gr/) 按数据、召回、排序和评测组织。建议从 M0 的请求时间边界开始，沿表中入口追踪候选与分数如何传递。

| 模块目录 | 核心职责与关键算法实现 | 主要源码入口 | 配套深度技术文档 |
|---|---|---|---|
| **`M0` 数据底座** | 流式清洗 9,022 万原始日志、全局 $T_1/T_2$ 切分、收缩/软白化 PCA 校准、A/B 独立分群留一协同门控 $g_i\hat{c}_i$、延迟点击伪负例净化与紧凑 `memmap` 列存 | [`data/__main__.py`](src/recsys_gr/data/__main__.py) · [`data/calibrate.py`](src/recsys_gr/data/calibrate.py) · [`data/csid.py`](src/recsys_gr/data/csid.py) · [`data/samples.py`](src/recsys_gr/data/samples.py) | [`docs/DATA_PIPELINE.md`](docs/DATA_PIPELINE.md) |
| **`M1` 稠密序列召回** | 共享门控物品塔（`B1/B2`）、4 层 Meta HSTU 因果编码器（点积 SiLU + 相对位置/对数时间偏置）、LogQ 纠偏混合负采样与分块精确 MIPS 检索 | [`dense/model.py`](src/recsys_gr/dense/model.py) · [`dense/training.py`](src/recsys_gr/dense/training.py) · [`dense/baselines_b0.py`](src/recsys_gr/dense/baselines_b0.py) | [`docs/MODEL_AND_EVAL_SPEC.md`](docs/MODEL_AND_EVAL_SPEC.md) |
| **`M2` 语义 ID 分词器** | 容量均衡残差 K-Means（`L1 ≤ 16384, L2 ≤ 64, Leaf ≤ 8`）、C-SID 五级门控（`G0~G3`）、EMA RQ-VAE 死码重启对照、GPU CSR 前缀树索引与热度熵诊断 | [`tokenizer/balanced.py`](src/recsys_gr/tokenizer/balanced.py) · [`tokenizer/ema.py`](src/recsys_gr/tokenizer/ema.py) · [`tokenizer/diagnostics.py`](src/recsys_gr/tokenizer/diagnostics.py) | [`docs/TOKENIZER_CSID.md`](docs/TOKENIZER_CSID.md) |
| **`M3` 生成式 SID 召回** | HSTU 编码器（含二期 `G0-B` 连续行为残差）、锚点截断 Lazy Cross-Attention 解码器、按层张量化 Trie 束搜索、全叶展开 `Cfull`、Prefix-DPO 与束外邻域 KL 对齐 | [`generative/model.py`](src/recsys_gr/generative/model.py) · [`generative/search.py`](src/recsys_gr/generative/search.py) · [`generative/objective.py`](src/recsys_gr/generative/objective.py) · [`generative/anchors.py`](src/recsys_gr/generative/anchors.py) | [`docs/M3_TRAINING.md`](docs/M3_TRAINING.md) |
| **`M4` 校验与融合精排** | 二期全叶物品级连续协同校验器（`FrozenVerifier` `V0/Vb` 与 `MatchedDIN`、`Tv` 早晚半窗防穿越训练）；一期双路合并 16 维特征、`RRF` 与 `DIN + DCN-v2` 精排 | [`ranker/verifier.py`](src/recsys_gr/ranker/verifier.py) · [`ranker/verification.py`](src/recsys_gr/ranker/verification.py) · [`ranker/model.py`](src/recsys_gr/ranker/model.py) · [`ranker/training.py`](src/recsys_gr/ranker/training.py) | [`docs/PHASE2.md`](docs/PHASE2.md) · [`docs/CLOUD_500K_RESULTS.md`](docs/CLOUD_500K_RESULTS.md) |
| **`M5 / M6` 压测与盲测** | 10,000 次整用户簇配对 Bootstrap 推断、频段与跨用户转移记忆切片、分阶段 CUDA 同步计时、6 类故障降级回放与 31 臂预注册一次性盲测引擎 | [`eval/metrics.py`](src/recsys_gr/eval/metrics.py) · [`eval/serving_bench.py`](src/recsys_gr/eval/serving_bench.py) · [`eval/blind.py`](src/recsys_gr/eval/blind.py) · [`scripts/colab/`](scripts/colab/) | [`docs/BLIND_TEST.md`](docs/BLIND_TEST.md) · [`docs/COLAB_2xA100_RUNBOOK.md`](docs/COLAB_2xA100_RUNBOOK.md) |

---

## 五、 环境配置与完整复现步骤

### 5.1 快速克隆与无 GPU 单元测试 / 实验计划核验

本项目基准环境为 **Python 3.12**。克隆仓库后无需下载 12 GB 原始数据或配置 GPU，即可在本地直接运行单元测试套件、查看全套脱敏实验报表（[`reports/cloud_500k/`](reports/cloud_500k/)）以及检阅一期与二期训练编排矩阵：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

export PYTHONPATH="$PWD/src"
python -m pytest -q

# 查看一期双卡训练矩阵与二期分阶段门控计划（只读打印，不启动训练）
bash scripts/colab/card_a_dense_ranker.sh plan
bash scripts/colab/card_b_gen_dpo.sh plan
python scripts/colab/pipeline.py phase2 plan
```

> *注：在具备完整本地冻结数据快照的环境中，全套 `144` 项单元与集成测试将全部执行通过（`144 passed`）；未下载原始数据时，依赖本地大文件的快照校验用例会自动标记跳过。Windows PowerShell 环境变量配置详见 [`docs/DATA_PIPELINE.md`](docs/DATA_PIPELINE.md)。*

### 5.2 从原始 `TencentGR-1M` 重建特征底座、分词器与云端分发包

如需从零重跑完整数据流水线（按需拉取核心子集约 `12.24 GB`，无需下载 137 GB 全量多模态扩展包），请在预留至少 `35 GB` 磁盘空间的目录中依次执行：

```bash
# 1. 下载 TencentGR-1M 核心分片并完成清洗、时间切分、PCA 白化、C-SID 统计与防穿越校验
python prepare.py tencent --jobs 5
python -m recsys_gr.ranker.index

# 2. 构建 200K / 500K 容量均衡残差 K-Means 码表 (G0~G3)、本地 EMA RQ-VAE 对照与 CSR 前缀树
python -m recsys_gr.tokenizer.build --steps 8 --seed 42 --leaf-cap 8
python -m recsys_gr.tokenizer.ema --epochs 5 --batch 2048
python -m recsys_gr.tokenizer.ema --epochs 5 --batch 2048 --slow
python -m recsys_gr.tokenizer.report
python -m recsys_gr.tokenizer.compare --variant b81

# 3. 运行全量 144 项防穿越与契约回归测试，并打包双卡 A100 训练分发归档
python -m pytest -q
python scripts/colab/bundle_for_colab.py --profile full
python scripts/colab/bundle_for_colab.py --verify work/colab/full.zip
```

随后可参照 **[《双卡 A100 校准、训练与评测复现手册》](docs/COLAB_2xA100_RUNBOOK.md)** 在 GPU 环境中依次复现一期 44 组召回与融合压测实验、二期连续协同校验实验以及预注册冻结评估。 公开仓库提供评测代码和汇总结果。若要重新评估，请先自行训练、生成本次权重及其预注册清单。原始冻结权重与逐请求缓存未公开。

---

## 六、 仓库资产说明与开源合规声明

- **数据来源与许可**：原始数据集来自 2025 腾讯广告算法大赛官方发布的 [`TAAC2025/TencentGR-1M`](https://huggingface.co/datasets/TAAC2025/TencentGR-1M)（遵循 CC BY 4.0 协议，详见 [arXiv:2604.04976](https://arxiv.org/abs/2604.04976)）。
- **公开与非公开边界**：本仓库完整开源全部数据处理、分词量化、双路召回、全叶协同校验、融合精排与统计压测源码（[`src/recsys_gr/`](src/recsys_gr/)）、144 项自动化测试（[`tests/`](tests/)）、架构图表与全部实验的汇总统计 JSON（[`reports/`](reports/)）。为遵守数据使用规范与存储体量限制，仓库不分发原始用户序列日志、逐请求预测明细与大模型二进制权重文件。
