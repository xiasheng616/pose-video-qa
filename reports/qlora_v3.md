# Qwen3-VL-4B 深蹲视频问答的扩充训练与同帧评测

## 主要结果

**新版在短片上纠正了旧版的 24 道错题，同时有 1 道退步。** 提升最大的是定位，旧版常将视频中确实存在的动作判为不存在。10 条完整录制的计数表现仍然很差，尤其是连续出现 10 次及以上深蹲时。

测试保留 6 个练习者 ID、14 次录制、21 段短片，每段连续完成 2–4 次深蹲。三种模型各回答 21 道计数题、21 道目标存在的定位题、21 道目标不存在的定位题。63 题共享 21 段视频，不能当作 63 段独立视频。结果来自同一组输入的逐题配对，两份旧记录中的 126 条回答、抽帧编号和标准答案均与重跑一致。

| 模型 | 计数正确 | 计数 MAE（次） | 定位命中 | 平均 tIoU | 无目标答对 | 有效输出 | 严格答对 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-VL-4B 基座 | 9/21 | 0.714 | 0/21 | 0.000 | 0/21 | 21/63 | 9/63（14.3%） |
| 旧 LoRA | 12/21 | 0.524 | 2/21 | 0.156 | 21/21 | **63/63** | 35/63（55.6%） |
| 新 LoRA | **20/21** | **0.048** | **17/21** | **0.712** | 21/21 | 59/63 | **58/63（92.1%）** |

基座的 42 个定位回答均直接给出数组，不满足要求的 JSON 对象结构。若只为诊断而直接读取有目标题的数组，检查起止顺序、时长与 tIoU，可命中 2/21。该诊断不改主表。有效输出包含回答结构、字段类型和时间边界校验。

![每段短片的三类问答，按数据来源和机位排列](../assets/qlora_v3_comparison.png)

| 留出数据 | 模型 | 计数正确 | 定位命中 | 目标存在却回答 `null` | 无目标答对 | 有效输出 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| REHAB24-6 | 基座 | 5/9 | 0/9 | 0/9 | 0/9 | 9/27 |
| REHAB24-6 | 旧 LoRA | 6/9 | 1/9 | 3/9 | 9/9 | 27/27 |
| REHAB24-6 | 新 LoRA | 9/9 | 6/9 | 0/9 | 9/9 | 24/27 |
| CFRep | 基座 | 4/12 | 0/12 | 0/12 | 0/12 | 12/36 |
| CFRep | 旧 LoRA | 6/12 | 1/12 | 8/12 | 12/12 | 36/36 |
| CFRep | 新 LoRA | 11/12 | 11/12 | 0/12 | 12/12 | 35/36 |

### 对照案例

- **定位纠正**。在 `squat_side_m4_2reps` 中，第 2 次深蹲的标注为 1.93–3.57 秒。旧版返回 `null`，新版返回 2.17–3.53 秒，tIoU 为 0.833。有动作却回答不存在的情况从 11/21 降至 0/21。新版多答对 15 道定位题，保留了旧版答对的 2 道。
- **计数退步**。在 `squat_diag_m2_3reps` 中，基座和旧版都答对 3 次，新版回答 4 次。计数一共纠正 9 道，退步 1 道。
- **片尾越界**。新版剩下的 4 道定位错误都出在最后一次动作，预测结束时间超过片长约 0.033–0.167 秒。例如 `PM_113_cam18_reps3-5` 长 14.833 秒，新版回答 9.70–15.00 秒。评测保留原始答案，不将结束时间截到片尾。

### 模型是否用到了运动画面

冻结新适配器，把每段视频替换成 32 份首帧。保留帧号、时间戳、提示词和解码配置，仍然使用原视频的答案评分。这是对模型输入的干预实验，不能将对照组的分数解释为静止画面的真实动作次数。

| 新版输入 | 计数正确 | 定位命中 | 平均 tIoU | 无目标答对 | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 正常 32 帧 | 20/21 | 17/21 | 0.712 | 21/21 | 58/63 |
| 反复输入首帧 | 3/21 | 9/21 | 0.425 | 19/21 | 31/63 |

运动画面对计数影响很大。定位仍可利用其他线索，例如视频时长、场景、动作编号和切片方式。该题集每段有 2–4 次动作，无目标题总是提问实际次数加一。问第 1、2 次时目标一定存在，问第 5 次时一定不存在。重复首帧时命中的 9 道定位题中，8 道问的是第 1、2 次。仅看正常视频的 17/21 无法证明模型完全靠观察动作边界完成定位。

### 完整录制计数

另取 10 位未参与训练的 BigThree100 练习者，每人一条 12.97–60.27 秒的双视角完整视频。官方整组标注为 3–12 次，仍只抽 32 帧，只测试计数。每个模型均有 10 条有效答案。

| 模型 | 计数完全正确 | 平均绝对误差（次） |
| --- | ---: | ---: |
| 基座 | 0/10 | 5.8 |
| 旧 LoRA | 0/10 | 5.0 |
| 新 LoRA | 1/10 | 2.6 |

新版唯一完全正确的是 7 次的 `P93SQ3`。四条标注 10、10、10、12 次的视频分别预测 7、6、5、5 次。训练短片只含 2–4 次动作，整组视频还同时改变了时长、取景和采样密度，当前对照无法单独区分这些因素。后续如扩展到长视频，应重新留出一组练习者，比较固定 32 帧和分段计数，单独检查跨段动作是否重计。

### 复核结果

[原始回答和汇总](qlora_v3_results.json) 中的 `questions` 保存 73 道测试题及每题三种回答，`static` 保存另外 63 条首帧对照回答，`paired_changes` 列出旧版与新版逐题变化，`selection` 保存选取权重的依据。可在项目根目录运行以下命令，按相同解析和计分逻辑从原始回答重算指标，无需下载视频和权重。

```powershell
python -m scripts.report_video_lora verify
```

## 问题与实验约定

旧适配器使用 REHAB24-6 的 5 位练习者、5 次录制、27 段短片和 81 道题。每个片段只有一个存在的目标编号。新实验补充练习者、录制与机位，为每个实际存在的编号都生成定位题，保留超出实际次数的定位题。音频和姿态工具均不参与本次模型推理。

主评测沿用旧版的 21 个视频、63 道问答。分别报告 REHAB24-6 和 CFRep，再合并统计。两份测试 JSONL 的 SHA-256 分别为 `0cd15d1b3c8702e58f8c3f8f14f5a9c0e5578e9c4af1d9a1f5026f9cd873878e` 和 `155634365608a4e9a6e0446eb3b6a32fbe6573eb6b42b7a8347ebb0c24aef2f2`。CFRep 新增训练人员与测试人员分开。它在新版实验中属于见过同一数据集的跨人评测，不再用来主张完全跨数据集的泛化。

- REHAB24-6 按人划分，训练用 1、3、4、6、9，验证用 2、5，测试用 7、8。两路同步视频共用原始录制编号。只为训练集增加 Camera17。
- CFRep 训练用 m1、w1，验证用 m3，测试用 m2、m4、w2、w4。沿用已有的连续切片和官方逐次标注。
- BigThree100 按数据集内人员编号分组。先留出 5、30、46、64、78、83、87、93、98、100 的十次完整录制，单独做总次数压力测试。这组有长片和多次动作，使用原始双视角画面，每次动作只计一次，不与主测试混算。
- 人数按各数据集给出的 ID 分别统计，再相加。录制数按原片或同步录制 ID 去重。切片文件哈希、训练与测试的原始录制及人员交集、切片时间重叠均由构建脚本检查。无法利用匿名 ID 跨数据集核验自然人身份。

## 数据来源与监督范围

[REHAB24-6](https://zenodo.org/records/13305826) 和 [CFRep](https://github.com/lc-leonardo/CFRep) 提供逐次标注。[BigThree100](https://digital-media-lab.uni-bremen.de/BigThree100/) 的官方深蹲表提供整组次数。按其使用说明只做本地非商业研究，仓库不附原视频。

在 BigThree100 的正面图像中跟踪杠铃两端的高度变化，先独立找峰，再与官方次数核对。检查轨迹可见率、升降幅度、动作持续时间、侧面画面变化和动作间隔。只取通过检查的连续动作，每次录制最多 4 个互不重叠的窗口，每个窗口只取一路机位。切片的次数和区间只用于弱监督训练。测试只采用整组官方计数。

## 评分约定

各方法使用相同的 NF4 量化基座、32 张均匀采样的 RGB 帧、长边 320 像素、相同提示词及贪心解码，最多生成 128 个 token。只编码用户问题，生成后再读取答案计分。保存原始输出、解析错误、输入帧与提示词哈希。题目、帧号、帧像素、标准答案不一致时终止对比。

- 格式有效率沿用项目解析器，计数题要求非负整数，定位题要求有效区间或 `null`。无法解析的答案保留在分母中。
- 计数题按完全匹配计分。计数 MAE 仅对数值有效的答案计算，并保留有效样本数。
- 存在目标的定位题，预测区间与标注交并比 tIoU 至少 0.5 视为命中。无效预测或误答 `null` 的 IoU 记为 0。
- 无目标题须解析出 `{"interval": null}`。验证阶段用计数准确率、定位命中率、无目标正确率的算术平均比较训练方案。只用验证数据选定模型，锁定后做三组测试。额外的 BigThree100 整组计数不参与选择。
- 旧版是 `outputs/lora_train_rehab24_6_v2_multi/adapter`。新版同时改变了训练数据、正负题配比、训练帧数和优化设置，三组结果不能单独归因于扩大数据量。

## 数据规模及质量检查

| 训练来源 | 人员 ID | 独立录制 | 视频文件 | 切片 | 问答 | 其中有目标定位题 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| REHAB24-6 | 5 | 5 | 10 | 54 | 254 | 146 |
| CFRep | 2 | 6 | 6 | 18 | 92 | 56 |
| BigThree100 弱监督 | 91 | 91 | 91 | 332 | 1,596 | 932 |
| 合计 | 98 | 102 | 107 | 404 | 1,942 | 1,134 |

训练片段中 173 段有两次动作、136 段有三次、95 段有四次。每段派生计数题、所有存在的动作编号定位题和一个不存在的编号定位题，共 404 道计数、1,134 道正例定位、404 道空区间题。多轮训练重复使用的题目只算一次。

BigThree100 首次从 101 名练习者各取一组，提前留出 10 人。其余 91 组中 85 组通过，2 组峰数不符、4 组缺少可用的连续动作。6 人换录制后有 4 人通过，剩余 2 人再换一次后通过。共下载 109 次录制，只取其中 91 次训练、10 次测试，8 次排除。训练用的 107 个源视频、验证用的 5 个、测试用的 24 个文件按 SHA-256 检查，跨集合重复数为 0。

## 数据复现

使用 [项目环境和模型](../README.md#运行)，在仓库根目录执行。依赖沿用项目的 PyTorch、Transformers、PEFT、OpenCV、NumPy、SciPy 和 requests。先按[旧版流程](../README.md#复现训练与评测)准备 REHAB24-6 切片、旧版多问法适配器与两份冻结的测试 JSONL。哈希按 Windows 原文件的 CRLF 换行计算。CFRep 的 9 个训练及验证源视频按 [切片清单](../fixtures/qlora_v3_cfrep_splits.json) 置于 `data/cfrep/sft_v1/sources`，测试视频沿用 [12 段清单](../fixtures/cfrep_batch_32.json)。以下第一条检查数据与评分逻辑，第二条恢复缺少的 CFRep 训练及验证窗口、生成另一机位切片并构造有逐次标注的训练集。

```powershell
python -m unittest discover -s tests -p test_qlora_v3.py -v
python -m scripts.build_expanded_qa --human-only --restore-cfrep --output outputs/qlora_v3/human
```

下面按首次筛选和两次补录的人员列表分批获取公开子集。下载器会跳过已保存的文件，支持断点续传。分段脚本只处理训练人员，输出包含筛选原因和每段来源的 JSON。最后一条合并所有通过的窗口、核对集合交集并生成各来源的 JSONL。

```powershell
python -m scripts.prepare_bigthree --download
python -m scripts.segment_bigthree --clips
python -m scripts.prepare_bigthree --download --alternate 1 --people 6 13 32 42 72 97
python -m scripts.segment_bigthree --clips --alternate 1 --people 6 13 32 42 72 97
python -m scripts.prepare_bigthree --download --alternate 2 --people 13 32
python -m scripts.segment_bigthree --clips --alternate 2 --people 13 32
python -m scripts.build_expanded_qa --restore-cfrep --segments outputs/qlora_v3/bigthree/segments_0.json outputs/qlora_v3/bigthree/segments_1.json outputs/qlora_v3/bigthree/segments_2.json --output outputs/qlora_v3/data
```

检查 `outputs/qlora_v3/data/dataset_summary.json`。混合训练集为 1,942 题，验证集为 60 题，测试集为 63 道主评测题及 10 道独立整组计数题。原始视频、张量缓存和模型权重均保存在忽略目录。

## 验证集选型记录

验证集含 3 位练习者的 20 段视频，每种问题各 20 题。下表统计真实生成结果，训练与验证损失为只计算答案 token 的交叉熵。

| 适配器 | 更新步数 | 训练损失 | 验证损失 | 计数 | 定位 | 无目标 | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 逐次标注初始化 | 87 | 0.4717 | 0.2451 | 13/20 | 14/20 | 18/20 | 45/60 |
| 混合训练 | 486 | 0.1594 | 0.2349 | 20/20 | 17/20 | 20/20 | 57/60 |
| 最后低学习率微调 | 87 | 0.1746 | 0.1937 | 20/20 | 18/20 | 20/20 | **58/60** |

最后两版相差一道题。按预定规则选取 `refined` 后冻结权重。该版本验证集的两次错误均为结束时间超出短片时长，分别约 0.063 和 0.033 秒，严格计错。三轮合计 660 次参数更新，本机 RTX 3060 Laptop 6 GB 的最高 PyTorch 峰值分配为 4,004 MiB。该值不包含系统桌面、驱动及其他进程的显存开销。

## 微调和选型

使用 Qwen3-VL-4B-Instruct、4-bit NF4 和 BF16 计算。冻结基座，将秩为 8、缩放参数为 16 的 LoRA 加到语言模型注意力的 `q_proj`、`v_proj`，共 2,949,120 个可训练参数。每条取 32 帧。梯度累积 4 条，每轮末尾保留不足 4 条的最后一批。只对回答 token 计算交叉熵，限制输出层的投影长度以降低显存占用。使用 AdamW、5% 预热和余弦衰减，每轮新建优化器。

先用有逐次标注的 346 道题初始化适配器。之后混合训练所有 1,942 道题，再用 346 道原逐次标注题低学习率训练一轮。长边上限依次为 320、192 和 224 像素，控制单卡显存占用。首次训练的适配器只作为对照，后两轮的适配器都接受了全部扩充样本。为避免覆盖已有训练，每个输出目录只用于一次实验。中断后在对应命令末尾加 `--resume` 读取最近的本地恢复点。

```powershell
python -m scripts.train_expanded_lora --train outputs/qlora_v3/human/train.jsonl --validation outputs/qlora_v3/human/validation.jsonl --output outputs/qlora_v3/annotated --frames 32 --accum 4 --lr 0.0001 --epochs 1 --seed 42
python -m scripts.train_expanded_lora --train outputs/qlora_v3/data/train.jsonl --validation outputs/qlora_v3/data/validation.jsonl --output outputs/qlora_v3/mixed --start-adapter outputs/qlora_v3/annotated/adapter --frames 32 --train-long-edge 192 --accum 4 --lr 0.00006 --epochs 1 --seed 42
python -m scripts.train_expanded_lora --train outputs/qlora_v3/human/train.jsonl --validation outputs/qlora_v3/data/validation.jsonl --output outputs/qlora_v3/refined --start-adapter outputs/qlora_v3/mixed/adapter --frames 32 --train-long-edge 224 --accum 4 --lr 0.000025 --epochs 1 --seed 42
```

验证对每段生成计数、有目标定位和无目标定位三种回答。在两版已完成全量训练的权重间按三类命中率的等权平均选取最高者，平分时依次看定位命中数、计数答对数和更低的验证损失。选定权重与验证记录保存在 `outputs/qlora_v3/selected`。测试命令一次加载基座和两个适配器，每道题切换三种状态，导出后可单独重算评分。

```powershell
python -m scripts.compare_video_lora --data outputs/qlora_v3/data --split validation --adapter annotated=outputs/qlora_v3/annotated/adapter --adapter mixed=outputs/qlora_v3/mixed/adapter --adapter refined=outputs/qlora_v3/refined/adapter --output outputs/qlora_v3/validation
python -m scripts.report_video_lora select
python -m scripts.compare_video_lora --data outputs/qlora_v3/data --split test --base --adapter old=outputs/lora_train_rehab24_6_v2_multi/adapter --adapter new=outputs/qlora_v3/selected --output outputs/qlora_v3/test
python -m scripts.report_video_lora export
```

### 首帧对照与结果复核

选定模型后，在同一套 63 题上将每段视频的 32 张 RGB 帧都替换成首帧，保留视频时长、帧号、提示词和生成参数。第一条命令把诊断结果写到独立目录，第二条将对照记录合入报告，最后两条重算评分并绘制逐题对比图。已有报告时可直接运行 `verify`，无需模型权重、GPU 或原视频，仍需安装项目 Python 依赖。绘图需要 Matplotlib 和中文字体。

```powershell
python -m scripts.compare_video_lora --data outputs/qlora_v3/data --split test --datasets rehab cfrep --static-first-frame --adapter new=outputs/qlora_v3/selected --output outputs/qlora_v3/static
python -m scripts.report_video_lora export
python -m scripts.report_video_lora verify
python -m scripts.report_video_lora plot
```
