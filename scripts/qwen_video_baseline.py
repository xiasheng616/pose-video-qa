import cv2 as cv
import argparse
from pathlib import Path
import numpy as np
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
import torch
import json
import time
import csv



def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="输出目录，结果保存为 result.json")
    parser.add_argument("--model", type=Path, default=Path("models/qwen3-vl-4b-instruct"))
    parser.add_argument("--angles", type=Path)
    parser.add_argument("--with-pose", action="store_true")

    args = parser.parse_args()
    if args.output.exists() and not args.output.is_dir():
        parser.error(f"--output 需要目录，但这个路径已经是文件：{args.output}")

    if args.with_pose and args.angles is None:
        parser.error("--with-pose 需要同时指定 --angles")
    return args




def load_angle_rows(csv_path) :

    angle_rows = {}

    with csv_path.open("r", newline="", encoding="utf-8") as f:

        reader = csv.DictReader(f)

        for row in reader :
            index = int(row["frame_index"])
            angle_rows[index] = {
                "frame_index": index,
                "timestamp_sec": float(row["timestamp_sec"]),
                "angle_deg": float(row["angle_deg"]) if row["angle_deg"] else None,
            }

    return angle_rows




def load_answer_json(raw_text):

    lines = raw_text.strip().splitlines()
    if len(lines) >= 2 and lines[0].strip().lower() in {"```json", "```"}:
        if lines[-1].strip() == "```":
            lines = lines[1:-1]
    clean_text = "\n".join(lines)

    return json.loads(clean_text)



def parse_prediction(raw_text, duration_sec):
    prediction = None
    parse_error = None

    try:
        answer = load_answer_json(raw_text)

        if not isinstance(answer, dict) or not {"count", "third_rep"}.issubset(answer):
            raise ValueError("回答必须包含 count 和 third_rep")

        count = answer["count"]
        third_rep = answer["third_rep"]

        if type(count) is not int or count < 0:
            raise ValueError("count 必须是非负整数")

        if count < 3:
            if third_rep is not None:
                raise ValueError("少于三次时，third_rep 应为 null")
        else:
            if not isinstance(third_rep, list) or len(third_rep) != 2:
                raise ValueError("third_rep 必须是 [开始秒数, 结束秒数]")

            start, end = third_rep
            if type(start) not in (int, float) or type(end) not in (int, float):
                raise ValueError("开始和结束秒数必须是数字")
            if not 0 <= start < end <= duration_sec:
                raise ValueError("起止顺序有误，或区间超出了视频时长")

        prediction = answer

    except ValueError as exc:
        parse_error = str(exc)

    return (prediction, parse_error)




def main():
    args = parse_args()
    video_path = args.video
    output_dir = args.output
    num_frames = args.frames

    cap = cv.VideoCapture(str(video_path))

    total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv.CAP_PROP_FPS)

    angle_rows = load_angle_rows(args.angles) if args.angles is not None else {}
    candidates = sorted(angle_rows) if args.angles is not None else range(total_frames)
    if not candidates:
        raise ValueError("没有可用的候选帧")
    positions = np.linspace(0, len(candidates) - 1, min(num_frames, len(candidates)), dtype=int)
    indices = [candidates[i] for i in positions]

    rgb_frames = []
    selected_indices = []

    for frame_index in indices :

        cap.set(cv.CAP_PROP_POS_FRAMES, frame_index)

        if cap.isOpened():
            ok, frame = cap.read()
        else:
            raise ValueError("读取失败")

        height, width = frame.shape[:2]
        scale = 320 / max(width, height)

        new_width = round(width * scale)
        new_height = round(height * scale)

        frame = cv.resize(
            frame, (new_width, new_height), interpolation=cv.INTER_AREA
        )

        rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

        rgb_frames.append(rgb_frame)

        selected_indices.append(frame_index)


    cap.release()

    processor = AutoProcessor.from_pretrained(
        args.model, local_files_only=True
    )

    question = (
        "视频中完成了几次深蹲？第三次从第几秒开始，到第几秒结束？"
        "只返回 JSON，包含 count 和 third_rep。"
        "third_rep 用 [开始秒数, 结束秒数] 表示，少于三次时填 null。"
    )

    pose_evidence = [angle_rows[i] for i in selected_indices] if args.with_pose else None
    prompt = question
    if pose_evidence is not None:
        prompt += "\n以下是同一批帧的二维左膝角，单位为度，null 表示缺失。\n"
        prompt += json.dumps(pose_evidence, ensure_ascii=False)

    messages = [{
        "role": "user",
        "content": [
            {"type": "video"},
            {"type": "text", "text": prompt},
        ],
    }]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    metadata = {
        "total_num_frames": total_frames,
        "fps": fps,
        # The processor may pad the frame indices in place.
        "frames_indices": selected_indices.copy(),
    }

    inputs = processor(
        text=[text],
        videos=[np.stack(rgb_frames)],
        video_metadata=[metadata],
        do_sample_frames=False,
        return_tensors="pt",
    )

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model,
        quantization_config=quant_config,
        device_map={"": 0},
        dtype=torch.float16,
        local_files_only=True,
    )

    inputs = inputs.to(model.device)

    torch.cuda.synchronize(model.device)
    start_time = time.perf_counter()

    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=128, do_sample=False)

    torch.cuda.synchronize(model.device)
    inference_ms = (time.perf_counter() - start_time) * 1000


    input_length = inputs.input_ids.shape[1]
    answer_tokens = generated[:, input_length:]

    raw_text = processor.batch_decode(
        answer_tokens, skip_special_tokens=True
    )[0]

    prediction, parse_error = parse_prediction(raw_text, total_frames / fps)

    result = {
        "video": str(args.video),
        "model": str(args.model),
        "mode": "rgb_pose" if pose_evidence is not None else "rgb",
        "pose_evidence": pose_evidence,
        "prompt": prompt,
        "angle_source": str(args.angles) if args.angles is not None else None,
        "sampled_frame_indices": selected_indices,
        "sampled_timestamps_sec": [index / fps for index in selected_indices],
        "raw_text": raw_text,
        "prediction": prediction,
        "parse_error": parse_error,
        "inference_ms": round(inference_ms, 2),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "result.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)




if __name__ == "__main__":
    main()
