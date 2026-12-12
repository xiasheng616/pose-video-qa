# Pose Video QA · 运动视频计数与时段定位

给定一段单人深蹲视频，回答总次数、指定一次动作的起止时间，或在该次动作不存在时返回 `null`。**Qwen3-VL 纯 RGB 问答**和**人体姿态规则计数**可以独立运行。**姿态工具调用 Agent** 根据用户问句查询动作和口令，保存工具调用轨迹。姿态路径还保留每次动作的时间区间和膝角曲线，便于对照原视频检查。

## 演示

![深蹲骨架回放同步展示膝角、已计次数及第三次区间](assets/pose_qa_demo.gif)

演示取自 CFRep 的一个侧面片段，用 ViTPose 关键点回放动作。标注为 **3 次**，第三次为 **3.43–4.90 秒**。4B 纯 RGB 给出 1.70–3.00 秒，附上同帧膝角后给出 **3.73–5.07 秒**，tIoU 从 0.000 到 0.714。[原视频](https://github.com/lc-leonardo/CFRep/blob/main/CFRep/squat_side_w4_7_6.mp4) · [批量评测结果](#32-帧批量结果)

[口令与动作联合问答](#口令与动作联合问答) · [12 对音频对照图](assets/audio_agent_pairs.svg) · [模型原始回答与工具记录](fixtures/audio_agent_pairs.json)

## QLoRA 扩充训练与同帧对比

将训练数据从 5 个练习者 ID、5 次录制扩充到 **98 个 ID、102 次录制**。107 个源视频包含同步机位，切出 404 段短片，生成 1,942 道问答。其中 346 题来自逐次标注，1,596 题使用 BigThree100 整组计数和运动轨迹生成的弱监督标签。按人员与原始录制划分，使用 20 段验证视频选定新版适配器。

主测试沿用 6 位练习者、14 次录制的 **21 段短片**。每段问三题，三组模型共用 32 帧、提示词和解码参数，只输入 RGB 视频和文本。目标定位按时间交并比 tIoU ≥ 0.5 判定，格式错误和超出片长均计错。

| Qwen3-VL-4B | 输出有效 | 计数正确 | 目标定位命中 | 无目标时正确返回 `null` | 总答对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 基座 | 21/63 | 9/21 | 0/21 | 0/21 | 9/63 |
| 旧 LoRA | 63/63 | 12/21 | 2/21 | 21/21 | 35/63 |
| 新 LoRA | 59/63 | **20/21** | **17/21** | 21/21 | **58/63** |

基座的 42 道定位回答都直接输出数组，未通过结构校验。旧版在目标存在时误答 `null` 11 次，新版降至 0 次，但仍有 4 个结束时间越过片尾。单独测试 10 段 BigThree100 完整录制，新版只数对 1 段，平均绝对误差从旧版的 5.0 次降到 2.6 次。短片结果不能代表长视频表现。

**首帧对照**保留相同的时间戳和问题，把每段的 32 帧替换成首帧。新版计数从 20/21 降到 3/21，定位从 17/21 降到 9/21。去掉运动信息后仍能猜中部分区间，片长和问题中的动作编号可能提供了线索。

![三组模型在相同短片上的逐题结果，按数据集和拍摄机位分组](assets/qlora_v3_comparison.png)

[训练、失败案例与复现命令](reports/qlora_v3.md) · [逐题原始回答与评分记录](reports/qlora_v3_results.json) · [旧版适配器训练](#多问法训练与跨数据集结果)

## 实现

- 用 OpenCV 均匀抽帧，图像按比例缩放到长边约 320 像素。将原始帧号、FPS 和帧总数交给视频处理器，保留原视频时间轴。
- 默认以 NF4 加载本地 Qwen3-VL-4B-Instruct。保留模型原始回答，将无法解析或超出视频时长等不符合约束的结果记为无效。
- 记录实际抽帧、结构化预测和生成耗时。RGB 基线的 `inference_ms` 使用 CUDA 同步计量 `model.generate()`。LoRA 批量评测记录从生成开始到文本解码结束的耗时。
- 姿态路径采用 RT-DETR 找人体框、ViTPose 提取 17 个二维关键点。保存每张抽样帧的原始帧号和时间，并间隔导出全身骨架叠图。
- 从左髋、左膝和左踝计算二维膝角，过滤置信度低于 `0.3` 的关节。用 `155°`（站直）和 `110°`（蹲低）区分动作阶段，检测完整的站直、下蹲、站回周期。角度缺失时重置当前候选周期。

## 运行

本地测试环境为 Windows、RTX 3060 Laptop 6 GB、Python 3.10、PyTorch 2.5.1（CUDA 12.1）。新环境可按下面的命令配置；已有兼容环境可以跳过安装。[PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/#v251)

```powershell
conda create -n pose_video_qa python=3.10 -y
conda activate pose_video_qa
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install transformers==4.57.6 accelerate==1.12.0 bitsandbytes==0.48.2 huggingface-hub==0.36.2 numpy==2.2.6 opencv-python==5.0.0.93
```

### Qwen3-VL 纯 RGB 基线

把自己的深蹲视频放在 `data/squat.mp4`，在仓库根目录下载权重并运行。[Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)

```powershell
hf download Qwen/Qwen3-VL-4B-Instruct --include '*.json' '*.txt' '*.safetensors' --local-dir models/qwen3-vl-4b-instruct
python scripts/qwen_video_baseline.py --video data/squat.mp4 --frames 32 --output outputs/baseline_4b
```

第一条把权重及配置下载到本地。第二条读取视频，并在 `--output` 指定的目录下写入 `outputs/baseline_4b/result.json`。其中 `prediction` 包含 `count` 和 `third_rep`，时间以秒为单位，少于三次时 `third_rep` 为 `null`。无效回答的 `prediction` 为 `null`，可通过 `raw_text` 和 `parse_error` 查看原因。

### 人体姿态与深蹲周期

安装姿态后处理和绘图依赖，再下载人体检测和姿态模型。[RT-DETR 权重](https://huggingface.co/PekingU/rtdetr_r50vd_coco_o365) · [ViTPose 权重](https://huggingface.co/usyd-community/vitpose-base-simple)

```powershell
python -m pip install scipy==1.15.3 matplotlib==3.10.9
hf download PekingU/rtdetr_r50vd_coco_o365 config.json preprocessor_config.json model.safetensors --local-dir models/rtdetr_r50vd_coco_o365
hf download usyd-community/vitpose-base-simple config.json preprocessor_config.json model.safetensors --local-dir models/vitpose-base-simple
```

第一条处理视频并保存 `pose.json` 和骨架叠图。第二条读取 `pose.json`，保存 `knee_angles.csv`、`knee_angles.png` 和 `repetitions.json`。时间统一使用距视频起点的秒数。

```powershell
python scripts/extract_pose.py --video data/squat.mp4 --sample-fps 8 --output outputs/pose
python scripts/analyze_squat.py --pose outputs/pose/pose.json --output outputs/squat
```

## 姿态工具调用 Agent

Qwen3-VL-4B 根据问句选择计数、定位或组合查询工具。组合工具 `summarize_repetitions(k)` 从 `repetitions.json` 一次取回总次数和第 `k` 次的起止秒数，区间不存在时返回 `null`。Agent 把工具结果交回模型生成回答，并在 `trace` 中保存工具名、参数和返回值。用户要求复核时，可以先定位再调用视频片段核验，供回放诊断。

### CFRep 组合问答评测

对同一批 12 段视频询问总次数和第三次的起止秒数。同一视频的两版 Agent 和直接姿态基线复用同一份动作周期。格式通过要求字段、类型和区间符合约束，计数按全部 12 条严格评分。8 段视频的标注中有第三次动作，区间 `tIoU ≥ 0.5` 算命中。其余 4 段检查是否答 `null`。 [视频与标注清单](fixtures/cfrep_batch_32.json)

| 方法 | 格式通过 | 计数正确 | 第三次定位命中 | 平均 tIoU | 无第三次判对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 独立计数与定位工具 | 4/12 | 4/12 | 0/8 | 0.000 | 4/4 |
| **组合查询工具** | **12/12** | **12/12** | **7/8** | **0.612** | **4/4** |
| 直接使用姿态周期 | 12/12 | 12/12 | 7/8 | 0.612 | 4/4 |

组合查询版在 12 段视频上都只调用一次 `summarize_repetitions(k=3)`，最终答案逐条等于工具结果。独立工具版的 `count` 字段也是 12/12 正确，但 8 条需要区间的回答都漏填了区间。组合查询恢复了姿态基线的定位结果。唯一未命中的 `squat_diag_m4_4reps` 中，姿态规则第三段落在人工标注的第四次内，导致 Agent 返回 `5.07–6.00 s`，与第三次标注 `2.90–4.73 s` 无重叠。

### 运行 Agent

先下载本地 4B 权重，用同一个输入视频生成 `outputs/squat/repetitions.json`。在项目根目录运行。第一条安装 Agent 加载模型所需的 PEFT，第二条执行问答。`result.json` 保存 `question`、模型原始 `answer` 与工具调用 `trace`。 [模型准备](#qwen3-vl-纯-rgb-基线) · [姿态预处理](#人体姿态与深蹲周期)

```powershell
python -m pip install peft==0.18.1
$agentQuestion = '视频完成了几次深蹲？第三次的起止时间是多少秒？最终只输出包含 count 和 third_rep 的 JSON，少于三次时 third_rep 填 null。'
python -m scripts.video_qa_agent --video data/squat.mp4 --repetitions outputs/squat/repetitions.json --question $agentQuestion --output outputs/video_agent/demo
```

复跑表中的批量问答可按清单裁剪 12 段视频，以 `--sample-fps 8` 逐段生成姿态周期，再对每段使用同一道问句。用 `parse_prediction()` 检查 `answer`，用 `score_video()` 与清单标注对照。 [裁剪与姿态提取](#复现批量评测) · [评分代码](scripts/evaluate_video_qa.py)

## 口令与动作联合问答

**画面不变，把语音口令推迟 0.60 秒，回答中的时间间隔会缩短多少？** 用 4 名练习者在 3 种机位下的 12 段 CFRep 视频，每段各配一早一晚两条音轨。两版使用同一句合成中文口令「现在起身，站直」，共 24 次问答。问题固定为「第 1 次口令到第 1 次站直隔了多久？」

PyAV 读取音视频起点，Faster Whisper Small 转写并将字幕对齐到视频时间轴。Qwen3-VL-4B 通过 `read_audio_segments` 查询口令起点，通过 `locate_repetition(1)` 查询动作终点。程序检查两种证据是否齐全，缺失时最多提示补查一次。本批 24 条都触发了补查。

![12 对视频中早版与晚版回答的间隔差，斜侧面 M4 的变化方向相反](assets/audio_agent_pairs.svg)

| 指标 | 结果 | 计算方式 |
| --- | ---: | --- |
| 回答与工具一致 | 21/24（87.5%） | 两种工具均命中，回答与「姿态终点 − 字幕起点」相差不超过 0.02 秒 |
| 早晚两版均一致 | 9/12 | 同一原片的两条回答都通过上述检查 |
| 口令位移平均绝对误差 | 0.0903 秒 | 取早版回答减晚版回答，与 0.60 秒比较。12 对均可解析，全部参与计算 |

**失败案例**　斜侧面 M4 的早版口令起于 0.33 秒，姿态工具返回 3.20–4.00 秒。模型取了动作起点，回答 2.87 秒，按终点应为 3.67 秒。晚版回答 3.06 秒，两版相减得到 −0.19 秒，偏离目标 0.79 秒。该片的姿态首个终点也与 CFRep 首次动作结束标注相差约 2.47 秒，说明即使算对工具差值，动作编号仍可能有误。

**评测范围**　同一批回答在解析器增加「间隔」等表达后，从 19 条通过变为 21 条，模型没有重新推理。这里测的是工具使用和时间差计算的一致性。真人口令识别、独立标注的站直时间和不同问法仍需另测。

### 离线复算

在上面的项目环境中安装 PEFT 后，运行下方命令读取[逐条回答和工具记录](fixtures/audio_agent_pairs.json)，先重新解析答案，再分别统计单条和成对结果。无需视频或模型权重。[评分实现](scripts/evaluate_audio_agent.py)

```powershell
python -c "import json; from pathlib import Path; from scripts.evaluate_audio_agent import rescore, summarize, score_pairs; d=json.loads(Path('fixtures/audio_agent_pairs.json').read_text(encoding='utf-8')); rows=rescore(d['rows']); print(summarize(rows)); print(score_pairs(rows,d['reference']))"
```

### 在自己的视频上运行

准备一段含中文口令的 `data/squat.mp4`，先按[姿态处理步骤](#人体姿态与深蹲周期)生成该视频的动作区间，并按[运行 Agent](#运行-agent)准备 4B 模型与依赖。前两条命令安装转写依赖、下载权重。后两条生成字幕，再用字幕和动作区间回答问题。

```powershell
python -m pip install faster-whisper==1.2.1
hf download Systran/faster-whisper-small config.json model.bin tokenizer.json vocabulary.txt --local-dir models/faster-whisper-small
python -m scripts.transcribe_video_audio --video data/squat.mp4 --language zh --output outputs/audio/demo
python -m scripts.video_qa_agent --video data/squat.mp4 --repetitions outputs/squat/repetitions.json --audio-transcript outputs/audio/demo/transcript.json --question '第 1 次口令到第 1 次站直隔了多久？' --output outputs/audio/demo_agent
```

在 `outputs/audio/demo_agent/result.json` 中核对回答、工具记录和补查标志。没有可用语音时，检查 `transcript.json` 的 `status`，其中 `no_audio` 表示无音轨，`no_speech` 表示未转写出语音。

## 监督微调与同帧评测

本节保留早期固定问法和旧版多问法的实验。新版的三组同帧对比、整组计数与首帧对照见[扩充训练报告](reports/qlora_v3.md)。

用 REHAB24-6 深蹲逐次标注构造视频问答。以练习者划分 9 次独立录制，得到 27 段训练、10 段验证和 9 段留出测试短片。训练时将问题和视频前缀的标签设为 `-100`，只计算回答部分的 loss。Qwen3-VL-4B-Instruct 以 NF4 量化加载，在 `q_proj`、`v_proj` 训练秩为 8 的 LoRA。8 帧输入、每次 1 条样本训练 1 轮，验证 loss 从 0.645 降至 0.294，RTX 3060 Laptop 的 PyTorch 峰值分配显存约为 4,578 MiB。[REHAB24-6 数据与标注](https://zenodo.org/records/13305826)

评测在同一 4 位基座上开关 LoRA。每段视频两组共用 32 帧、同一问题和解码参数。箭头从基座指向 LoRA，第三次定位以 `tIoU ≥ 0.5` 为命中。

| 测试集 | 计数答对 | 第三次定位命中 | 无第三次时正确返回 `null` | 格式有效 |
| --- | ---: | ---: | ---: | ---: |
| REHAB24-6 留出 | 5/9 → 5/9 | 2/5 → 1/5 | 2/4 → 2/4 | 9/9 → 9/9 |
| CFRep | 4/12 → 5/12 | 0/8 → 1/8 | 0/4 → 3/4 | 10/12 → 12/12 |

CFRep 的 `squat_diag_m2_3reps` 标注第三次为 `3.33–4.87 s`，LoRA 把基座的 `0.00–0.70 s` 修正为 `2.70–4.70 s`，tIoU 为 0.631。REHAB24-6 的 `PM_113_cam18_reps14-16` 则从 0.643 降至 0.333。两批合计第三次定位均为 2/13，改善主要体现在 CFRep 的 `null` 判断和格式有效率。[CFRep 片段清单](fixtures/cfrep_batch_32.json)

### 复现训练与评测

按前面的环境说明取得本地 4B 权重。把 REHAB24-6 的 `Ex6` 视频和 `Segmentation.csv` 放在 `data/rehab24_6/`。CFRep 使用下文[按清单裁剪原片的命令](#复现批量评测)准备 12 段短片。

```powershell
python -m pip install peft==0.18.1
python scripts/prepare_rehab24_6_batch.py --data data/rehab24_6 --output outputs/rehab24_6_batch_v1
python scripts/build_sft_dataset.py --train-cases outputs/rehab24_6_batch_v1/train_cases.json --val-cases outputs/rehab24_6_batch_v1/validation_cases.json --eval-cases outputs/rehab24_6_batch_v1/test_cases.json --output outputs/sft_data_rehab24_6_v1
python -m scripts.train_video_lora --train outputs/sft_data_rehab24_6_v1/train.jsonl --validation outputs/sft_data_rehab24_6_v1/validation.jsonl --epochs 1 --lr 1e-4 --seed 42 --output outputs/lora_train_rehab24_6_v1

python -m scripts.evaluate_lora_qa --cases outputs/rehab24_6_batch_v1/test_cases.json --adapter outputs/lora_train_rehab24_6_v1/adapter --frames 32 --output outputs/lora_eval_32_rehab
python -m scripts.evaluate_lora_qa --cases fixtures/cfrep_batch_32.json --adapter outputs/lora_train_rehab24_6_v1/adapter --frames 32 --output outputs/lora_eval_32_cfrep
```

前四条安装训练依赖、生成切片和训练清单，再保存适配器与 `training_summary.json`。后两条分别为两套测试数据生成 `per_video.json` 和 `summary.json`，包含原始回答、时间区间、格式错误和评分。

### 多问法训练与跨数据集结果

每段短片派生总次数、指定次数定位、超出实际次数定位三道题。用 REHAB24-6 的 27 段短片生成 81 条训练问答，10 段验证短片生成 30 条验证问答。一次训练和两套测试分别记录参数更新、逐题预测和评分。测试中每段两组共用相同的 32 帧，计数用 `count`，定位用 `interval`。

| 测试集 | 格式有效 | 计数答对 | 区间定位命中 | 正确返回 `null` |
| --- | ---: | ---: | ---: | ---: |
| REHAB24-6，9 段／27 题 | 9/27 → 27/27 | 5/9 → 6/9 | 0/9 → 1/9 | 0/9 → 9/9 |
| CFRep，12 段／36 题 | 12/36 → 36/36 | 4/12 → 6/12 | 0/12 → 1/12 | 0/12 → 12/12 |

箭头从基座指向 LoRA。基座的定位回答均直接给出时间数组。将区间数组单独用于边界诊断时，CFRep 命中 2/12。LoRA 在 CFRep 的 12 道有区间题中误答 `null` 8 道，例如 `squat_side_m4_2reps` 的第 2 次标注约为 `1.93–3.57 s`。同一批的姿态规则约以 8 FPS 提取关键点，直接查询动作周期时，计数、定位和正确返回 `null` 分别为 12/12、11/12、12/12。[CFRep 片段清单](fixtures/cfrep_batch_32.json)

复用上一节生成的短片和清单。先导出多问法训练、验证、测试 JSONL 并训练。CFRep 另用已有清单派生测试问答。两次评测分别在 `--output` 中生成 `per_question.json` 和 `summary.json`。

```powershell
python scripts/build_sft_dataset.py --train-cases outputs/rehab24_6_batch_v1/train_cases.json --val-cases outputs/rehab24_6_batch_v1/validation_cases.json --eval-cases outputs/rehab24_6_batch_v1/test_cases.json --question-mode multi --output outputs/sft_data_rehab24_6_v2_multi
python -m scripts.train_video_lora --train outputs/sft_data_rehab24_6_v2_multi/train.jsonl --validation outputs/sft_data_rehab24_6_v2_multi/validation.jsonl --epochs 1 --output outputs/lora_train_rehab24_6_v2_multi
python -m scripts.evaluate_multi_qa --data outputs/sft_data_rehab24_6_v2_multi/test.jsonl --adapter outputs/lora_train_rehab24_6_v2_multi/adapter --frames 32 --output outputs/lora_eval_multi_rehab

$cfrepQuestions = @'
from pathlib import Path
from scripts.build_sft_dataset import build_multi_records, load_cases, write_jsonl

output = Path("outputs/sft_data_cfrep_v2_multi/test.jsonl")
output.parent.mkdir(parents=True, exist_ok=True)
write_jsonl(output, build_multi_records(load_cases(Path("fixtures/cfrep_batch_32.json"))))
'@
$cfrepQuestions | python -
python -m scripts.evaluate_multi_qa --data outputs/sft_data_cfrep_v2_multi/test.jsonl --adapter outputs/lora_train_rehab24_6_v2_multi/adapter --frames 32 --output outputs/lora_eval_multi_cfrep
```

## 纯 RGB 调试样例

两段短片、五次推理。两种模型在每段视频的 16 帧设置中使用完全相同的原始帧号。下表记录每个配置的一次生成，不代表数据集精度或稳定的性能排行。

| 视频 | 模型／输入帧数 | 原始回答：次数、第三次区间 | 输出校验 | 生成耗时 |
| --- | --- | --- | --- | ---: |
| 侧面 | 2B／16 | 3、12–15 s | 通过 | 2.66 s |
| 侧面 | 4B／16 | 3、10–14 s | 通过 | 2.90 s |
| 侧面 | 4B／32 | 3、15–20 s | 通过 | 3.29 s |
| 斜侧面 | 2B／16 | 3、6–8 s | 通过 | 1.52 s |
| 斜侧面 | 4B／16 | 3、10–13 s | 拒绝：超出 12.67 s 片长 | 3.98 s |

侧面视频人工核对为 **5 次**、第三次约 **10–14 s**。4B 将输入从 16 帧增至 32 帧后仍少计两次，第三次的时间区间偏离人工粗标。斜侧面的结果记录模型原始回答及字段校验。

## 姿态规则调试样例

同一套阈值运行两段短片，采样目标为 `8 FPS`。

| 视频 | 姿态帧记录 | 完整周期 | 第三次区间 |
| --- | ---: | ---: | --- |
| 侧面 | 213 | 5 | 10.56–13.68 s |
| 斜侧面 | 102 | 2 | `null` |

![侧面深蹲视频的二维左膝夹角曲线](assets/side_knee_angles.png)

侧面曲线的五个低谷对应五次完整动作。斜侧面片尾的膝角已回升到约 `138°`，尚未达到站直门槛，第三段未计入完整周期。合成测试覆盖完整动作、半蹲、片尾未完成和单帧缺失。这是两段调试视频上的结果，姿态规则与 Qwen 的采样密度分别记录。

## 同帧 RGB 与膝角对照

两条命令使用相同的候选帧和采样预算。第一条只把 RGB 帧交给模型，第二条用 `--with-pose` 附上帧号对应的膝角。运行后可用 `sampled_frame_indices` 核对两组输入是否一致。

```powershell
python scripts/qwen_video_baseline.py --video data/squat.mp4 --angles outputs/squat/knee_angles.csv --frames 32 --output outputs/compare_4b/rgb
python scripts/qwen_video_baseline.py --video data/squat.mp4 --angles outputs/squat/knee_angles.csv --frames 32 --with-pose --output outputs/compare_4b/rgb_pose
```

侧面开发样例人工核对为 5 次。Qwen3-VL-2B 纯 RGB 输入答 3 次，附上原始膝角后答 12 次。同一批 16 帧的膝角交给姿态规则，得到 5 次。斜侧面样例的 Qwen 计数也从 3 次变为 12 次。这两组结果记录了直接把角度序列交给模型时的过计数。

## 片段完成性核验

[片段清单示例](fixtures/clip_completion_dev.json)包含视频路径、膝角 CSV、起止秒数和人工标注 `completed`。用自己的视频时，按画面标注片段内是否完整出现站直、蹲低、再站直，并填写对应路径。脚本对同一时间窗口给出规则结果，在检测到蹲低时调用 Qwen 核验。`result.json` 记录模型与两种判断，并汇总纠正的 `corrected` 和引入新错误的 `regressed`。下面的命令显式选择 2B，用于复现表中的历史结果。

```powershell
python scripts/evaluate_clip_completion.py --model models/qwen3-vl-2b-instruct --cases fixtures/clip_completion_dev.json --frames 8 --output outputs/clip_completion_dev
```

| 来源 | 姿态规则答对 | 采用 Qwen 核验后答对 | 纠正 | 新误判 |
| --- | ---: | ---: | ---: | ---: |
| 两段开发视频中的 5 个片段 | 5/5 | 3/5 | 0 | 2 |
| 一段独立视频中的 2 个片段 | 2/2 | 1/2 | 0 | 1 |

这两组样例里的姿态规则判断都符合人工标注。6 次核验均返回有效布尔值，其中 3 次把完整动作判成未完成。独立视频的完整片段在抽样中可看到 2.20 秒站直、4.70 秒蹲低、8.07 秒站回。当前演示用姿态规则给出完成性判断，保留 Qwen 核验结果用于分析分歧。

### 独立视频复现

下载 RDNE Stock project 的户外深蹲视频，保存为 `data/eval_clips/squat_new.mp4`。实测版本为 720 × 1280、30 FPS、491 帧。下方命令依次提取关键点、生成膝角 CSV，并用预先标注的两个窗口复跑核验。[素材原页](https://www.pexels.com/video/a-woman-doing-squats-8402111/) · [片段清单](fixtures/clip_completion_holdout.json)

```powershell
python scripts/extract_pose.py --video data/eval_clips/squat_new.mp4 --sample-fps 8 --output outputs/clip_completion_holdout_pose
python scripts/analyze_squat.py --pose outputs/clip_completion_holdout_pose/pose.json --output outputs/clip_completion_holdout_angles
python scripts/evaluate_clip_completion.py --model models/qwen3-vl-2b-instruct --cases fixtures/clip_completion_holdout.json --frames 8 --output outputs/clip_completion_holdout
```

## 整段视频计数与时段评测

评分脚本读取标注清单和两组 Qwen 预测，用同一批帧的膝角计算姿态规则结果。它保存逐视频的次数误差、第三次区间 tIoU 和格式错误，再按方法汇总为 `summary.json`。

### 32 帧批量结果

从 CFRep 的 12 条原视频各截取一段，覆盖 4 位练习者和 3 个机位。标注为 2 次、3 次、4 次的样本各 4 段。三种方法对同一视频使用相同帧号。8 段取 32 帧，其余 4 段取全部可用的 25、26、28、29 帧。[CFRep 标注](https://github.com/lc-leonardo/CFRep/blob/main/CFRep/video_config.json) · [切片与标注清单](fixtures/cfrep_batch_32.json)

![批量对照：姿态规则、4B 纯 RGB、4B 加膝角的次数正确数分别为 11、4、5，第三次定位命中数分别为 6、1、2](assets/cfrep_32_eval.png)

4 段视频没有第三次动作，姿态规则、4B 纯 RGB、4B 加膝角分别判对 4、0、1 段。4B 加膝角在这一批命中了 2 段第三次区间，结果按视角、样本和方法均可从逐视频评分检查。

### 复现批量评测

从 [CFRep 原片目录](https://github.com/lc-leonardo/CFRep/tree/main/CFRep) 下载清单中 `source_video` 指定的文件，放入 `data/cfrep/batch_4b/sources`。按 `source_frame_range` 的左闭右开范围裁剪，保持原 FPS，保存为清单中的 `video`。

<details>
<summary>用 OpenCV 按清单裁剪原片</summary>

在项目根目录运行以下命令，读取原视频并生成 12 个切片。

```powershell
$clipCFRep = @'
import json
from pathlib import Path
import cv2 as cv

cases = json.loads(Path("fixtures/cfrep_batch_32.json").read_text(encoding="utf-8"))["cases"]
for case in cases:
    source = Path("data/cfrep/batch_4b/sources") / case["source_video"]
    target = Path(case["video"])
    target.parent.mkdir(parents=True, exist_ok=True)
    cap = cv.VideoCapture(str(source))
    if not cap.isOpened():
        raise OSError(source)
    start, stop = case["source_frame_range"]
    fps = cap.get(cv.CAP_PROP_FPS)
    size = (int(cap.get(cv.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv.CAP_PROP_FRAME_HEIGHT)))
    draft = target.with_suffix(".part.mp4")
    writer = cv.VideoWriter(str(draft), cv.VideoWriter_fourcc(*"mp4v"), fps, size)
    try:
        if not writer.isOpened() or not cap.set(cv.CAP_PROP_POS_FRAMES, start):
            raise OSError(target)
        for index in range(start, stop):
            ok, frame = cap.read()
            if not ok:
                raise OSError(f"Cannot read frame {index} from {source}")
            writer.write(frame)
    finally:
        cap.release()
        writer.release()
    draft.replace(target)
'@
$clipCFRep | python -
```

</details>

这组命令逐段生成姿态、膝角和两份 4B 预测，最终从同一份清单生成 `report/per_video.json` 和 `report/summary.json`。

```powershell
$evalCases = (Get-Content -LiteralPath fixtures/cfrep_batch_32.json -Raw -Encoding UTF8 | ConvertFrom-Json).cases
$evalRoot = 'outputs/video_eval_4b_batch_32'
$evalModel = 'models/qwen3-vl-4b-instruct'
foreach ($evalCase in $evalCases) {
    $evalId = $evalCase.video_id
    $evalPose = "$evalRoot/pose/$evalId"
    $evalAngles = "$evalRoot/angles/$evalId"
    python scripts/extract_pose.py --video $evalCase.video --sample-fps 8 --output $evalPose
    if ($LASTEXITCODE -ne 0) { throw "$evalId pose extraction failed" }
    python scripts/analyze_squat.py --pose "$evalPose/pose.json" --output $evalAngles
    if ($LASTEXITCODE -ne 0) { throw "$evalId knee angle extraction failed" }
    python scripts/qwen_video_baseline.py --model $evalModel --video $evalCase.video --angles "$evalAngles/knee_angles.csv" --frames 32 --output "$evalRoot/rgb/$evalId"
    if ($LASTEXITCODE -ne 0) { throw "$evalId RGB inference failed" }
    python scripts/qwen_video_baseline.py --model $evalModel --video $evalCase.video --angles "$evalAngles/knee_angles.csv" --frames 32 --with-pose --output "$evalRoot/rgb_pose/$evalId"
    if ($LASTEXITCODE -ne 0) { throw "$evalId RGB plus pose inference failed" }
}
python scripts/evaluate_video_qa.py --cases fixtures/cfrep_batch_32.json --predictions $evalRoot --output "$evalRoot/report"
```

### 单样本采样诊断

复现时，将 CFRep 原视频从第 130 帧截到第 319 帧，帧号从 0 开始，保持 30 FPS，共 190 帧。切片保存为 `data/cfrep/videos/squat_side_m1_4reps.mp4`。校验标注为 4 次，第三次约 3.10–4.57 秒。[原视频](https://github.com/lc-leonardo/CFRep/blob/main/CFRep/squat_side_m1_12_0.mp4) · [CFRep 标注](https://github.com/lc-leonardo/CFRep/blob/main/CFRep/video_config.json) · [评测清单](fixtures/video_eval_holdout.json)

下面的命令复现表中的 2B 历史对照。先提取姿态并生成膝角 CSV，再用 Qwen3-VL-2B 分别运行 16 帧和 32 帧的同帧对照。每个帧数目录的 `report` 保存两份评分报告。

```powershell
$cfRepVideo = 'data/cfrep/videos/squat_side_m1_4reps.mp4'
$cfRepModel = 'models/qwen3-vl-2b-instruct'
$cfRepPose = 'outputs/cfrep_m1/pose'
$cfRepAngles = 'outputs/cfrep_m1/angles'
python scripts/extract_pose.py --video $cfRepVideo --sample-fps 8 --output $cfRepPose
python scripts/analyze_squat.py --pose "$cfRepPose/pose.json" --output $cfRepAngles

foreach ($evalFrames in 16, 32) {
    $cfRepRun = "outputs/cfrep_m1/frames_${evalFrames}"
    python scripts/qwen_video_baseline.py --model $cfRepModel --video $cfRepVideo --frames $evalFrames --angles "$cfRepAngles/knee_angles.csv" --output "$cfRepRun/rgb/squat_side_m1_4reps"
    python scripts/qwen_video_baseline.py --model $cfRepModel --video $cfRepVideo --frames $evalFrames --angles "$cfRepAngles/knee_angles.csv" --with-pose --output "$cfRepRun/rgb_pose/squat_side_m1_4reps"
    python scripts/evaluate_video_qa.py --cases fixtures/video_eval_holdout.json --predictions $cfRepRun --output "$cfRepRun/report"
}
```

| 方法 | 16 帧计数 | 16 帧第三次 tIoU | 32 帧计数 | 32 帧第三次 tIoU |
| --- | ---: | ---: | ---: | ---: |
| 姿态规则 | 2 | 0.000 | 4 | 0.818 |
| Qwen 纯 RGB | 3 | 0.298 | 3 | 0.298 |
| Qwen RGB＋膝角 | 无效 | 0.000 | 18 | 0.000 |

16 帧漏采了约 2.93 秒和 6.00 秒的站直帧，导致姿态规则合并了第二和第三次，并漏计第四次。32 帧补到了这两处，规则预测第三次为 3.20–4.40 秒。Qwen 附膝角的 16 帧回答同时给出 1 次和第三次区间，被一致性校验拒绝。32 帧回答通过格式校验，仍出现过计数。这组采样对照是对单个失误案例的诊断。
