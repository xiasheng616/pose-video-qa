import argparse
from pathlib import Path
import time
from scripts.build_sft_dataset import load_cases,build_example
from scripts.smoke_lora_step import read_frames,encode_messages,load_quantized_base
from transformers import AutoProcessor
from peft import PeftModel
import torch
from scripts.evaluate_video_qa import score_video,summarize
from scripts.qwen_video_baseline import parse_prediction
import json



def parse_args():

    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("models/qwen3-vl-4b-instruct"))
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def predict_text(model, processor, inputs):
    started = time.perf_counter()
    with torch.inference_mode():
        result = model.generate(**inputs, max_new_tokens=128, do_sample=False)

    answer_ids = result[:, inputs["input_ids"].shape[1]:]
    text = processor.batch_decode(answer_ids, skip_special_tokens=True)[0]
    return text, (time.perf_counter() - started)*1000



def main():

    args = parse_args()
    output_dir = args.output

    cases = load_cases(args.cases)[:args.limit]

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = PeftModel.from_pretrained(load_quantized_base(args.model), args.adapter, is_trainable=False)
    model.eval()

    rows = []

    for case in cases :

        video, metadata = read_frames(case["video"], num_frames=args.frames)
        messages = build_example(case)["messages"][:-1]
        inputs = encode_messages(processor, messages, video, metadata, add_prompt=True).to(model.device)
        duration_sec = metadata["total_num_frames"] / metadata["fps"]

        with model.disable_adapter():
            base_text, base_ms = predict_text(model, processor, inputs)
        lora_text, lora_ms = predict_text(model, processor, inputs)

        for method, raw_text, elapsed_ms in (
                ("base", base_text, base_ms),
                ("lora", lora_text, lora_ms),
        ):
            prediction, parse_error = parse_prediction(raw_text, duration_sec)
            scores = score_video(case["repetitions"], prediction)
            rows.append({
                "video_id": case["video_id"],
                "method": method,
                "sampled_frame_indices": metadata["frames_indices"],
                "repetitions": case["repetitions"],
                "raw_text": raw_text,
                "prediction": prediction,
                "parse_error": parse_error,
                "inference_ms": round(elapsed_ms, 2),
                **scores,
            })

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "cases": str(args.cases), "adapter": str(args.adapter), "frames": args.frames,
        "metrics": summarize(rows, methods=("base", "lora")),
    }
    for filename, payload in (("per_video.json", rows), ("summary.json", summary)):
        (output_dir / filename).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")









if __name__ == "__main__":
    main()