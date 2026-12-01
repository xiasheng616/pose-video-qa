# Pose Video QA · 运动视频计数与时段定位

给定一段单人深蹲视频，输出完成的动作次数以及第三次动作在原视频中的起止时间。当前实现是 **Qwen3-VL 纯 RGB 基线**。人体关键点与动作周期提取是后续对照方案，尚未接入。

## 实现

- 用 OpenCV 均匀抽帧，图像按比例缩放到长边约 320 像素。将原始帧号、FPS 和帧总数交给视频处理器，保留原视频时间轴。
- 支持本地 Qwen3-VL-2B 和 4B Instruct 权重，以 NF4 运行。保留模型原始回答；把不能解析或不符合约束的结果记为无效，例如第三次动作区间超出视频时长。
- 记录实际抽帧、结构化预测和生成耗时。`inference_ms` 对 CUDA 同步后计时，只覆盖 `model.generate()`，不包含模型加载、抽帧、预处理或写文件。

## 运行

本地测试环境为 Windows、RTX 3060 Laptop 6 GB、Python 3.10、PyTorch 2.5.1（CUDA 12.1）。新环境可按下面的命令配置；已有兼容环境可以跳过安装。[PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/#v251)

```powershell
conda create -n pose_video_qa python=3.10 -y
conda activate pose_video_qa
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install transformers==4.57.6 accelerate==1.12.0 bitsandbytes==0.48.2 huggingface-hub==0.36.2 numpy==2.2.6 opencv-python==5.0.0.93
```

在仓库根目录下载 [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)，把自己的深蹲视频放在 `data/squat.mp4`，再运行：

```powershell
hf download Qwen/Qwen3-VL-2B-Instruct --include '*.json' '*.txt' '*.safetensors' --local-dir models/qwen3-vl-2b-instruct
python scripts/qwen_video_baseline.py --model models/qwen3-vl-2b-instruct --video data/squat.mp4 --frames 16 --output outputs/baseline.json
```

第一条把权重及配置下载到本地；第二条读取视频并写出 `outputs/baseline.json`。其中 `prediction` 包含 `count` 和 `third_rep`，时间以秒为单位，少于三次时 `third_rep` 为 `null`。无效回答的 `prediction` 为 `null`，可通过 `raw_text` 和 `parse_error` 查看原因。

## 调试样例结果

两段短片、五次推理。两种模型在每段视频的 16 帧设置中使用完全相同的原始帧号。下表记录每个配置的一次生成，不代表数据集精度或稳定的性能排行。

| 视频 | 模型／输入帧数 | 原始回答：次数、第三次区间 | 输出校验 | 生成耗时 |
| --- | --- | --- | --- | ---: |
| 侧面 | 2B／16 | 3、12–15 s | 通过 | 1.82 s |
| 侧面 | 4B／16 | 3、10–14 s | 通过 | 3.52 s |
| 侧面 | 4B／32 | 3、15–20 s | 通过 | 2.97 s |
| 斜侧面 | 2B／16 | 3、6–8 s | 通过 | 1.47 s |
| 斜侧面 | 4B／16 | 3、10–13 s | 拒绝：超出 12.67 s 片长 | 2.88 s |

侧面视频人工核对为 **5 次**、第三次约 **10–14 s**。4B 将输入从 16 帧增至 32 帧后仍少计两次，第三次的时间区间偏离人工粗标。斜侧面尚无已核对的动作标签，因此只报告输出及校验结果。后续固定 `2B／16 帧` 作为纯视频基线，评估加入姿态证据后计数和时间定位能否改善。
