# M1 稠密召回与 M6 评测接口

适用 D1 冻结快照。所有命令从项目根目录执行。数据合同见 [D1 说明](DATA_PIPELINE.md)，指标见 [V-B 实测](../reports/b0_vb_baselines.json)，正式对照见 [50 万库实验](CLOUD_500K_RESULTS.md)。

## 环境与复现

本地回归使用 Python 3.12 和 torch 2.16.0+cpu。云端使用支持 CUDA 和 BF16 的 PyTorch，双库实测见[校准记录](CLOUD_500K_RESULTS.md)。所有路径按 项目根目录解析。

```powershell
# 在仓库根目录执行
$env:TEMP="$PWD\work\tmp"
$env:TMP=$env:TEMP
$env:PIP_CACHE_DIR="$PWD\work\pip"
$env:HF_HOME="$PWD\work\hf"
$env:HF_HUB_CACHE="$env:HF_HOME\hub"
$env:NUMBA_CACHE_DIR="$PWD\work\numba"
$env:TORCH_HOME="$PWD\work\torch"
$env:TORCHINDUCTOR_CACHE_DIR="$PWD\work\inductor"
$env:XDG_CACHE_HOME="$PWD\work\cache"
$env:PYTHONPATH="$PWD\src"
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OMP_NUM_THREADS='4'
$env:OPENBLAS_NUM_THREADS='3'
New-Item -ItemType Directory -Force $env:TEMP,$env:PIP_CACHE_DIR,$env:HF_HUB_CACHE,$env:NUMBA_CACHE_DIR,$env:TORCH_HOME | Out-Null
$py='.\.venv\Scripts\python.exe'
# 仅在新建的 CPU 环境缺包时安装
# & $py -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
& $py -m pytest -q --basetemp=work/tmp/pytest-dense
& $py -m ruff check .
& $py -m ruff format --check .
& $py -m recsys_gr.dense.baselines_b0
& $py -m recsys_gr.dense.training --n 500000 --variant B1 --device cpu --batch 8 --steps 2
```

B0 只刷新 reports/b0_vb_baselines.json。D1 的 .npy 经 arr 只读映射。测试不触发 prepare、verify 或数据阶段写入。缺数据时会跳过依赖快照的集成用例，不能据此判定 D1 验收通过。

在有 CUDA 的项目副本中用相同缓存约束和对应 Python 解释器执行以下模块。示例使用 50 万库，校准后再锁主库。批量按用户计，`--steps` 是累计优化器步数，0 表示跑满 `--epochs`。`--accum` 个微批共享一次负采样，按有效组数加权。`--save` 保存完整检查点，`--output` 可指定唯一文件名，`--save-every` 控制保存间隔。`--resume` 还原模型、AdamW、学习率、训练游标、CPU 和当前 CUDA 随机状态，按种子与轮次重建用户顺序。校准使用完整 D1 库和训练用户，不能直接作为 L1 子库测量。

```powershell
& $py -m recsys_gr.dense.training --device cuda --n 500000 --variant B1 --batch 512 --steps 500 --save
& $py -m recsys_gr.dense.validation work/dense/B1_500000_42_500.pt --device cuda --batch 256
```

validation 只回放 V-B，在标准输出给 JSON。--limit 仅截取前若干请求和偏好对做接口检查。不得将其结果混入正式表。训练输出的 ms/step 包括首批和输入准备，500 步校准另报去掉前 20 步的稳态均值，CUDA 峰值分别记录 allocated 和 reserved bytes。检查点绑定目录哈希，服务发布清单进一步绑定两路权重、Trie 和精排。双卡步骤见[操作手册](COLAB_2xA100_RUNBOOK.md)。

**偏好观察期**　B1-HN 默认 `--pair-source pairs` 使用 30 分钟短观察对照。传入 `--pair-source pairs_p95` 可单独测严格版。两种模式只纳入同秒对，排除同训练窗内任何点击过的负例，日志与检查点配置记录实际随访秒数及合格组数。严格版保存名含附加的 `_p95`。V-B 的偏好指标始终使用 30 分钟同秒对并标明来源。严格 P95 下 V-B 无可用对，无法计算同口径偏好胜率。B1-HN 不需要两码本异叶交集，训练组数与 Prefix-DPO 不同。

## M1

- `TrainingData.batch(users)` 输入用户行号，训练请求按用户连续。对用户最后训练组之前的物理历史做一次右填充，输出 RID、动作、相邻时间桶、秒时间戳 [B,L] 以及用户批内行号、锚点 [G]、正例 [G,P] 和可选曝光 [G]。锚点为 end − ptr[u] − 1，G 只含至少一个库内正例的组，全批不可达则跳过。训练不会调用 V-B 或 Test 的监督。D1 全量 6,690,422 组及 6,702,600 个目标，20 万/50 万分别可训 4,810,713/5,627,040 组，库外目标 1,885,108/1,066,687 个。
- `FeatureStore` 只用非负 RID 查表，slot 超出库或为负统一为 UNK。历史库外内容和属性保留。CPU 按需读，CUDA 预载静态表。候选接口以 slot 查 catalog 后回到 RID，-1 填充先安全映射并在损失中屏蔽。B2 拼入 g × c，库外为零。13 个字段共用 2^19 个普通哈希桶和 13 个独立缺失桶。物品输入宽 297 或 361，经两层 SiLU MLP 与 L2 归一化得 256 维。
- `HSTUEncoder(dim=256, heads=4, layers=4, max_len=100, dropout=0.1)` 接受 x[B,L,d]、ts[B,L] 整数秒、valid[B,L] 布尔，返回逐位置状态。每层 Pre-LN，SiLU 后拆 UVQK，相对位置和历史时间差分头加偏置，下三角含对角，固定除以 max_len，按 U 和 LN(AV) 门控后投影残差。目标时间不作输入。M3 使用独立实例并另行截断 decoder 的键。B1-Legacy 使用两层 Pre-LN SASRec、学习位置与因果 Softmax，输入和目标合同相同。
- `SampledSoftmaxLogQLoss` 每步共享 1,024 次有放回抽样。q = 0.9 × (f+1)/(Σf+N) + 0.1/N，直接取 logq_N。正例点积除 0.07，负例另减 log(Mq)。丢弃整组真值碰撞，不重抽，重复负例保留重数。每个库内正例单独与同一负例总质量比较，先组内再跨组平均。无偏性限于抽样的负例配分和，取对数后的损失不保证无偏。B1-HN 每组至多取 pairs_N 的首条训练同秒曝光，确定性计一次，无 LogQ，抽中该项时去掉随机副本。两库 D1 主偏好对均不使用邻近补样。
- `FeatureStore.index` 按 slot 顺序分块编码，默认 FP16。validation 明确使用 FP32。exact_topk 分块穷举内积并全局归并，默认返回 [B,100] 分数和槽位，完全同分时顺序由 torch.topk 决定。

## M4 与 M5

- `python -m recsys_gr.ranker.index` 只在 ranker 子目录生成 V-A 全组辅助索引，按同秒首事件截断历史。默认 va 共 491,096 组，va_last 取冻结末组 246,444 条。V-B 为 246,977 个末组请求。
- 缓存键为 uid 与全局历史右开端点 req_idx。Top-100 的 slots、scores、valid 分别为 int32、float32、bool，填充 -1、负无穷、False。生成路另带 path_logp 和 leaf_size。meta 保存数组摘要、请求摘要、分割、候选库、模型、Trie、组名和束宽。候选在请求内按分数降序且不重复，V-A 与 V-B 要求同一对冻结模型。
- `ranker.export` 的两路缓存通过 `meta.inference` 记录 amp、batch、device 和 torch 版本。off 与 fp32 统一记为 fp32。已声明精度的候选必须与另一条已声明的路、精排和服务回放一致。缺失标记的历史缓存仍可读取，无法从检查点或存储类型反推出当时的推理精度。重现实验请保留原始批量、设备和软件版本。生成路复用 `generative.export.loader` 及 Predictor 的 Trie 与目录张量，Legacy 由检查点中的 legacy 位区分，SID 组名仍为 g0。
- 每路四列依次为原始分、倒数名次、在路标记、请求内标准分。其余八列为共召标记、叶大小 log1p、门控 g、训练点击人数 log1p、训练曝光人数 log1p、历史同物品次数、距末次同物品交互秒数 log1p、是否历史点击过。时间参考点取前缀末时刻。对 V-A 所有有效候选拟合均值与总体标准差，缺路的分数和倒数名次保持为零。拟合时跳过无自然正例的列表，评估时保留所有请求。
- H1 用 V-B 枚举 11 个权重，向量路权重 w，生成路 1−w，各除以 60 加一基名次，共召项相加。同分先选 w=0.5。H2 使用 4 头交叉注意力，按用户投影冻结 M1 历史，候选共享 K/V。272 维拼接后两层秩 32 交叉网络与 MLP 并联。多正例标签均分权重。默认关闭用户画像，`--user` 打开，`--no-gate` 去掉 g，`--no-uncertainty` 去掉两路标准分、共召和叶大小。消融分别用独立输出目录。
- 服务时延包括特征准备、稠密召回、束搜索、叶内消歧和融合。GPU 在各段边界同步，含同步成本。精排超时回退 RRF，生成路失败走向量路，向量路失败走生成路，无历史或双路故障走训练热榜。常规压测中出现异常会报错，避免把降级速度当正常吞吐。

## B0 和 M6

热榜按训练点击次数降序。最近曝光按决策前曝光逆序去重。ItemCF 用训练窗完整去重点击集合 S_u，图库内的指示矩阵 X 经 Xᵀ diag(1/log(1+|S_u|)) X 生成共现，除以两物品独立点击人数乘积的平方根。剔除自环，每行取前 100。查询时对历史去重库内点击的近邻分相加，允许重复兴趣命中，分数同值按 slot 升序。无热榜补位。曝光和 ItemCF 未返回的目标仍计入分母。

- `retrieval(pred, targets, lengths, click_users)` 返回汇总字典和逐请求 hit。pred 为 slot 二维矩阵，右侧 -1 填空，Top-50 禁重复。targets 逐请求展平，库外每个 RID 各记 -1。lengths 是完整标签数，click_users 是按 slot 的训练独立点击人数。全请求宏平均 Recall 和 NDCG 的分母保留库外真值。零覆盖时库内 HR 约定为 0，分解绝对误差须小于 1e-6。热度按库内目标计，0 表示已入库且无点击，库外另报。4–50 是主切片，4–5 和 6–50 是其子集。
- `preferences(request, positive, negative)` 对提供的同上下文对逐对比较，平分记 0.5，GAUC 先在每个上下文内平均再宏平均。B0 用截断到返回列表前的打分函数，热度次数、最后曝光位置或近邻之和，未出现计零。上下文由全局 end 标识。D1 每个 V-B 偏好上下文仅一对，所以 GAUC 与胜率相等，不能推出多曝光排序能力。偏好样本来自窗内全部合格组，与主表末组请求分开。
- `paired_bootstrap(users,treatment,control)` 要求调用方先按同一请求或目标键对齐，两列用同一用户抽样，按用户整簇有放回重采样 1,000 次，返回行平均差及百分位 95% CI。主表每用户一行，切片可一用户多目标。交互检验将两路 DPO 减 CE-eq 的逐请求差分别作为两列；多种子先逐用户平均并单列各籽离散度。

## 二期与终测的口径

- [二期控制实验](PHASE2.md)将直接生成与候选校验分开。前者全 V-B 评估，后者主表在早半窗 V-A 训练、晚半窗 V-B 验证。验证开发子集选过轮次，全量验证集用于机制分析。
- [最终评测](BLIND_TEST.md)固定模型和候选库，每个用户最多一个检索请求，预测严格使用目标秒之前的历史。可达率以至少一个目标在库内的请求计。HR 是请求至少命中一个目标的比例，Recall 是逐请求目标召回率的均值，NDCG@10 使用二值相关性。热度按训练期去重点击人数分桶，频段命中率按目标计。
- [终测计分](../src/recsys_gr/eval/blind_metrics.py)分别保存上下文偏好胜率和检索命中。曝光对与检索请求的分母不同。转移切片按训练时段其他用户的相邻点击支持数构造，查询目标只用于离线切片。
- 配对推断使用整用户簇 10,000 次重采样，种子 42。主检验先计算同一用户在三个训练种子上的平均差。分母随样本变化的指标每轮重新求比率。其他对照没有做多重比较校正，作为探索性分析。
