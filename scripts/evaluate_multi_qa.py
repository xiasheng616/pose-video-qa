from scripts.qwen_video_baseline import load_answer_json
from scripts.evaluate_video_qa import interval_iou
import argparse
from pathlib import Path
import time
from scripts.build_sft_dataset import load_cases,build_example
from scripts.smoke_lora_step import read_frames,encode_messages,load_quantized_base,load_rows
from transformers import AutoProcessor
from peft import PeftModel
import torch
from scripts.evaluate_lora_qa import predict_text
from scripts.qwen_video_baseline import parse_prediction
import json



def parse_args():

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("models/qwen3-vl-4b-instruct"))
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--limit", type=int)

    return parser.parse_args()






def parse_task_prediction(raw_text, task, duration_sec):
    try:
        answer = load_answer_json(raw_text)
        if not isinstance(answer, dict):
            raise ValueError("回答必须是 JSON 对象")

        if task == "count":
            count = answer.get("count")
            if type(count) is not int or count < 0:
                raise ValueError("count 必须是非负整数")
        elif task == "locate":
            if "interval" not in answer:
                raise ValueError("回答缺少 interval 字段")
            interval = answer["interval"]
            if interval is not None:
                if not isinstance(interval, list) or len(interval) != 2:
                    raise ValueError("interval 必须是 [开始秒数, 结束秒数] 或 null")
                start, end = interval
                if type(start) not in (int, float) or type(end) not in (int, float):
                    raise ValueError("起止时间必须是数字")
                if not 0 <= start < end <= duration_sec:
                    raise ValueError("起止顺序有误，或区间超出了视频时长")
        else:
            raise ValueError(f"未知题型：{task}")

        return answer, None

    except ValueError as exc:
        return None, str(exc)


def score_question(task, expected, prediction):

    valid = prediction is not None
    if task == "count":
        error = abs(prediction["count"] - expected["count"]) if valid else None
        return {"valid": valid, "count_abs_error": error}

    truth = expected["interval"]
    predicted = prediction["interval"] if valid else None
    if truth is None:
        return {"valid": valid, "null_correct": valid and predicted is None}
    return {"valid": valid, "interval_iou": interval_iou(truth, predicted)}



def summarize_questions(rows):
    summary = {}
    for method in ("base", "lora"):
        method_rows = [row for row in rows if row["method"] == method]
        count_rows = [row for row in method_rows if row["task"] == "count"]
        count_errors = [row["count_abs_error"] for row in count_rows if row["count_abs_error"] is not None]
        interval_ious = [row["interval_iou"] for row in method_rows if row.get("interval_iou") is not None]
        null_flags = [row["null_correct"] for row in method_rows if row.get("null_correct") is not None]

        n_questions = len(method_rows)
        n_valid = sum(row["valid"] for row in method_rows)
        n_count = len(count_rows)
        n_count_valid = len(count_errors)
        n_with_interval = len(interval_ious)
        n_without_interval = len(null_flags)
        count_correct = sum(error == 0 for error in count_errors)
        interval_hits = sum(iou >= 0.5 for iou in interval_ious)

        summary[method] = {
            "n_questions": n_questions,
            "n_valid": n_valid,
            "n_count": n_count,
            "n_count_valid": n_count_valid,
            "n_with_interval": n_with_interval,
            "n_without_interval": n_without_interval,
            "valid_rate": n_valid / n_questions if n_questions else None,
            "count_accuracy": count_correct / n_count if n_count else None,
            "count_mae": sum(count_errors) / n_count_valid if n_count_valid else None,
            "interval_hit_rate": interval_hits / n_with_interval if n_with_interval else None,
            "null_accuracy": sum(null_flags) / n_without_interval if n_without_interval else None,
        }

    return summary









def main():
    args = parse_args()
    output_dir = args.output

    records = load_rows(args.data)[:args.limit]
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = PeftModel.from_pretrained(load_quantized_base(args.model), args.adapter, is_trainable=False)
    model.eval()

    by_video = {}
    for record in records:
        by_video.setdefault(record["video_id"], []).append(record)

    rows = []
    for video_records in by_video.values():
        video_path = video_records[0]["messages"][0]["content"][0]["video"]
        video, metadata = read_frames(video_path, num_frames=args.frames)
        duration_sec = metadata["total_num_frames"] / metadata["fps"]

        for record in video_records:
            messages = record["messages"]
            task = record["task"]
            expected = json.loads(messages[-1]["content"][0]["text"])
            inputs = encode_messages(processor, messages[:-1], video, metadata, add_prompt=True).to(model.device)

            with model.disable_adapter():
                base_text, base_ms = predict_text(model, processor, inputs)
            lora_text, lora_ms = predict_text(model, processor, inputs)

            for method, raw_text, elapsed_ms in (("base", base_text, base_ms), ("lora", lora_text, lora_ms)):
                prediction, parse_error = parse_task_prediction(raw_text, task, duration_sec)
                rows.append({
                    "question_id": record["question_id"],
                    "video_id": record["video_id"],
                    "task": task,
                    "target_rep": record["target_rep"],
                    "method": method,
                    "sampled_frame_indices": metadata["frames_indices"],
                    "expected": expected,
                    "prediction": prediction,
                    "raw_text": raw_text,
                    "parse_error": parse_error,
                    "inference_ms": round(elapsed_ms, 2),
                    **score_question(task, expected, prediction),
                })

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "data": str(args.data), "adapter": str(args.adapter), "frames": args.frames,
        "metrics": summarize_questions(rows),
    }
    for filename, payload in (("per_question.json", rows), ("summary.json", summary)):
        (output_dir / filename).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")





if __name__ == "__main__":
    main()
