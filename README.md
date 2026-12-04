# Pose Video QA · 运动视频计数与时段定位

给定一段单人深蹲视频，输出完成的动作次数以及第三次动作在原视频中的起止时间。**Qwen3-VL 纯 RGB 问答**和**人体姿态规则计数**可以独立运行。姿态路径还保留每次动作的时间区间和膝角曲线，便于对照原视频检查。

## 实现

- 用 OpenCV 均匀抽帧，图像按比例缩放到长边约 320 像素。将原始帧号、FPS 和帧总数交给视频处理器，保留原视频时间轴。
- 支持本地 Qwen3-VL-2B 和 4B Instruct 权重，以 NF4 运行。保留模型原始回答；把不能解析或不符合约束的结果记为无效，例如第三次动作区间超出视频时长。
- 记录实际抽帧、结构化预测和生成耗时。`inference_ms` 对 CUDA 同步后计时，只覆盖 `model.generate()`，不包含模型加载、抽帧、预处理或写文件。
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

把自己的深蹲视频放在 `data/squat.mp4`，在仓库根目录下载权重并运行。[Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)

```powershell
hf download Qwen/Qwen3-VL-2B-Instruct --include '*.json' '*.txt' '*.safetensors' --local-dir models/qwen3-vl-2b-instruct
python scripts/qwen_video_baseline.py --model models/qwen3-vl-2b-instruct --video data/squat.mp4 --frames 16 --output outputs/baseline
```

第一条把权重及配置下载到本地。第二条读取视频，并在 `--output` 指定的目录下写入 `outputs/baseline/result.json`。其中 `prediction` 包含 `count` 和 `third_rep`，时间以秒为单位，少于三次时 `third_rep` 为 `null`。无效回答的 `prediction` 为 `null`，可通过 `raw_text` 和 `parse_error` 查看原因。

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

## 纯 RGB 调试样例

两段短片、五次推理。两种模型在每段视频的 16 帧设置中使用完全相同的原始帧号。下表记录每个配置的一次生成，不代表数据集精度或稳定的性能排行。

| 视频 | 模型／输入帧数 | 原始回答：次数、第三次区间 | 输出校验 | 生成耗时 |
| --- | --- | --- | --- | ---: |
| 侧面 | 2B／16 | 3、12–15 s | 通过 | 2.66 s |
| 侧面 | 4B／16 | 3、10–14 s | 通过 | 2.90 s |
| 侧面 | 4B／32 | 3、15–20 s | 通过 | 3.29 s |
| 斜侧面 | 2B／16 | 3、6–8 s | 通过 | 1.52 s |
| 斜侧面 | 4B／16 | 3、10–13 s | 拒绝：超出 12.67 s 片长 | 3.98 s |

侧面视频人工核对为 **5 次**、第三次约 **10–14 s**。4B 将输入从 16 帧增至 32 帧后仍少计两次，第三次的时间区间偏离人工粗标。斜侧面的结果记录模型原始回答及字段校验。后续固定 `2B／16 帧` 作为纯视频基线。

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
python scripts/qwen_video_baseline.py --video data/squat.mp4 --angles outputs/squat/knee_angles.csv --frames 16 --output outputs/rgb
python scripts/qwen_video_baseline.py --video data/squat.mp4 --angles outputs/squat/knee_angles.csv --frames 16 --with-pose --output outputs/rgb_pose
```

侧面开发样例人工核对为 5 次。Qwen3-VL-2B 纯 RGB 输入答 3 次，附上原始膝角后答 12 次。同一批 16 帧的膝角交给姿态规则，得到 5 次。斜侧面样例的 Qwen 计数也从 3 次变为 12 次。这两组结果记录了直接把角度序列交给模型时的过计数。

## 片段完成性核验

[片段清单示例](fixtures/clip_completion_dev.json)包含视频路径、膝角 CSV、起止秒数和人工标注 `completed`。用自己的视频时，按画面标注片段内是否完整出现站直、蹲低、再站直，并填写对应路径。脚本对同一时间窗口给出规则结果，在检测到蹲低时调用 Qwen 核验。`result.json` 保留两种判断，并汇总纠正的 `corrected` 和引入新错误的 `regressed`。

```powershell
python scripts/evaluate_clip_completion.py --cases fixtures/clip_completion_dev.json --frames 8 --output outputs/clip_completion_dev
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
python scripts/evaluate_clip_completion.py --cases fixtures/clip_completion_holdout.json --frames 8 --output outputs/clip_completion_holdout
```
