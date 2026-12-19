# TencentGR-1M 生成式广告推荐与双路召回

同一条广告点击序列，分别用 HSTU 直接检索物品，或生成三层语义 ID 再查找物品。项目研究一个具体问题：行为信息加在稠密物品表示里、离散分词阶段或生成偏好损失里，哪种方式最有效？

[44 项实验报告](docs/CLOUD_500K_RESULTS.md) · [机器可读汇总](reports/cloud_500k/summary_44_runs.json) · [数据审计](docs/DATA_PIPELINE.md) · [双卡复现](docs/COLAB_2xA100_RUNBOOK.md) · [实验设计](生成式推荐项目计划书.md)

**89,432,986 条清洗后事件，50 万冻结候选，44 项 A100 实验，179,000 个优化步。** 所有结果来自 V-B 的 246,977 个请求。库外请求保留在分母，候选覆盖率 43.30%。M4 融合精排和服务压测待合入，最终 Test 未解锁。

## 实验发现

| 问题 | V-B 全量 HR@50 | 结论 |
|---|---|---|
| 行为向量能否改善 HSTU？ | B1 4.8328% → B2 **5.2661%** | 种子 42 净增 1,070 次命中，配对 95% 区间为 +0.3660 至 +0.4988 个百分点 |
| 加深模型是否持续有效？ | 512 维的 2 / 4 / 8 层分别为 4.8454% / 5.1017% / 4.9778% | 固定 6,000 步，四层最高 |
| 行为一致性门控能否改善分词？ | 三种子均值 G0 3.8662%，G2m 3.6829%，G3 3.6886% | G3 未超过纯内容 G0，相对同资格对照 G2m 的差值区间包含零 |
| 偏好对齐能否超过等步续训？ | G0 的 CE-eq 4.0457%，Prefix-DPO 4.0367% | 三种子均值未提升。G3 上也未观察到稳定增益 |

入选的 B2-42 与 G0-42 各自返回 50 项。生成路单独命中了稠密路漏掉的 **3,161 个请求**。这部分互补性值得做精排实验，实际合并后的 Top-50 收益仍要通过回放验证。

## 代码导航

| 模块 | 输入与主要处理 | 输出 |
|---|---|---|
| [M0 数据](src/recsys_gr/data/) | 用户曝光和点击序列、匿名属性、两路预训练向量。按全局时间切分，校准内容空间，排除延迟点击伪负例 | 列存历史、评测请求、冻结库、分群留一统计、偏好对 |
| [M1 稠密召回](src/recsys_gr/dense/) | HSTU 编码因果历史，采样 Softmax 用 LogQ 纠偏 | 用户表示与全库精确检索 Top-100 |
| [M2 语义 ID](src/recsys_gr/tokenizer/) | [均衡残差量化与 C-SID](docs/TOKENIZER_CSID.md)，对照 EMA RQ-VAE | 三层 SID、前缀掩码与叶倒排表 |
| [M3 生成召回](src/recsys_gr/generative/) | HSTU、带锚点掩码的交叉注意力、[Prefix-DPO](docs/M3_TRAINING.md)、Trie 约束束搜索 | 叶内消歧后的 Top-100、路径分数与叶大小 |
| [M4 融合](src/recsys_gr/ranker/) | V-A 训练，双路去重，RRF、线性、MLP、目标注意力与 DCN-v2 对照 | 最终 Top-50 |
| [M5 / M6 评测](src/recsys_gr/eval/) | [请求与指标契约](docs/MODEL_AND_EVAL_SPEC.md)、配对统计、延迟与降级测试 | 召回指标、分桶与服务回放报告 |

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
```

查看报告、列出训练矩阵和运行独立测试都无需 GPU。干净检出时 93 项通过，14 项依赖真实数据的回归测试跳过。完整数据环境下 107 项全部通过。以下步骤会下载 [TencentGR-1M](https://huggingface.co/datasets/TAAC2025/TencentGR-1M) 的核心子集并重建派生文件，建议在独立副本中执行。运行前请核对数据集使用条件和磁盘空间。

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
