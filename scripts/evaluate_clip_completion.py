import argparse
from pathlib import Path
import json
import math
import torch
import numpy as np
import cv2 as cv
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
import time


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True, help="输出目录，结果保存为 result.json")
    parser.add_argument("--model", type=Path, default=Path("models/qwen3-vl-4b-instruct"))

    args = parser.parse_args()
    if args.output.exists() and not args.output.is_dir():
        parser.error(f"--output 需要目录，但这个路径已经是文件：{args.output}")

    return args


def sample_clip_indices(total_frames, fps, start_sec, end_sec, frame_limit) :

    first = math.ceil(start_sec * fps)
    stop = min(total_frames, math.ceil(end_sec * fps))
    if first >= stop:
        raise ValueError("这个区间没有可读帧")
    return np.linspace(first, stop - 1, min(frame_limit, stop - first), dtype=int).tolist()



def verify_clip(case, question, processor, model, frame_limit) :

    cap = cv.VideoCapture(case["video"])

    total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv.CAP_PROP_FPS)

    indices = sample_clip_indices(total_frames, fps, case["start_sec"], case["end_sec"], frame_limit)

    rgb_frames = []
    selected_indices = []

    for frame_index in indices:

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

    messages = [{
        "role": "user",
        "content": [
            {"type": "video"},
            {"type": "text", "text": question},
        ],
    }]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    video_metadata = {
        "total_num_frames": total_frames,
        "fps": fps,
        "frames_indices": selected_indices.copy(),
    }

    inputs = processor(
        text=[text],
        videos=[np.stack(rgb_frames)],
        video_metadata=[video_metadata],
        do_sample_frames=False,
        return_tensors="pt",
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

    lines = raw_text.strip().splitlines()
    if len(lines) >= 2 and lines[0].strip().lower() in {"```json", "```"}:
        if lines[-1].strip() == "```":
            lines = lines[1:-1]
    clean_text = "\n".join(lines)

    completed, parse_error = None, None

    try:
        answer = json.loads(clean_text)

        if not isinstance(answer, dict) or type(answer.get("completed")) is not bool:
            raise ValueError("completed 必须是 JSON 布尔值")

        completed = answer["completed"]


    except ValueError as exc:
        parse_error = str(exc)

    result = {
        "raw_text": raw_text,
        "completed": completed,
        "parse_error": parse_error,
        "sampled_frame_indices": selected_indices,
        "inference_ms": round(inference_ms, 2),
    }

    return result







def main() :

    from qwen_video_baseline import load_angle_rows
    from analyze_squat import find_repetitions

    args = parse_args()

    cases_path = args.cases
    output_dir = args.output

    with cases_path.open("r", encoding="utf-8") as f:
        cases_inf = json.load(f)

    processor = AutoProcessor.from_pretrained(
        args.model, local_files_only=True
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

    case_results = []

    for case in cases_inf["cases"]:

        angle_map = load_angle_rows(Path(case["angles"]))
        rows = [angle_map[i] for i in sorted(angle_map) if case["start_sec"] <= angle_map[i]["timestamp_sec"] < case["end_sec"]]
        rule_completed = bool(find_repetitions(rows))
        should_verify = any(r["angle_deg"] is not None and r["angle_deg"] <= 110 for r in rows)

        qwen = verify_clip(case, cases_inf["question"], processor, model, args.frames) if should_verify else None
        qwen_completed = qwen["completed"] if qwen is not None else None
        hybrid_completed = rule_completed if qwen_completed is None else qwen_completed

        case_results.append({
            "case_id": case["case_id"],
            "completed": case["completed"],  # 清单里的标注
            "rule_completed": rule_completed,
            "qwen": qwen,
            "hybrid_completed": hybrid_completed,
        })

    corrected, regressed = [], []

    for row in case_results:
        rule_ok = row["rule_completed"] == row["completed"]
        hybrid_ok = row["hybrid_completed"] == row["completed"]

        if not rule_ok and hybrid_ok:
            corrected.append(row["case_id"])
        elif rule_ok and not hybrid_ok:
            regressed.append(row["case_id"])

    payload = {
        "model": str(args.model),
        "cases": case_results,
        "corrected": corrected,
        "regressed": regressed,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "result.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)




if __name__ == "__main__":
    main()
