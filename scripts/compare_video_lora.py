"""Paired generation on a frozen split with one NF4 base and named adapters."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import statistics
import time

import cv2 as cv
from peft import PeftModel
import torch
from transformers import AutoProcessor

from scripts.build_expanded_qa import file_sha, write_json
from scripts.evaluate_lora_qa import predict_text
from scripts.evaluate_multi_qa import parse_task_prediction, score_question
from scripts.smoke_lora_step import encode_messages, load_quantized_base, load_rows, read_frames


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("models/qwen3-vl-4b-instruct"))
    p.add_argument("--data", type=Path, default=Path("outputs/qlora_v3/data"))
    p.add_argument("--split", choices=["validation", "test"], default="test")
    p.add_argument("--datasets", nargs="+", choices=["rehab", "cfrep", "bigthree"])
    p.add_argument("--base", action="store_true", help="Also generate with all adapters disabled")
    p.add_argument("--adapter", action="append", default=[], metavar="NAME=DIR")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--static-first-frame", action="store_true",
                   help="Diagnostic only: repeat the first RGB frame while keeping the actual time grid")
    p.add_argument("--limit", type=int, help="Cap the number of videos per dataset for a smoke run")
    args = p.parse_args()
    args.datasets = args.datasets or (["rehab", "cfrep"] if args.split == "validation"
                                      else ["rehab", "cfrep", "bigthree"])
    if not args.base and not args.adapter:
        p.error("Specify --base or a named --adapter")
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    return args


def ratio(a, b):
    return a / b if b else None


def summarize(rows):
    counts = [r for r in rows if r["task"] == "count"]
    present = [r for r in rows if "interval_iou" in r]
    absent = [r for r in rows if "null_correct" in r]
    errors = [r["count_abs_error"] for r in counts if r["valid"]]
    hits = sum(r["interval_iou"] >= 0.5 for r in present)
    null_hits = sum(r["null_correct"] for r in absent)
    correct = sum(e == 0 for e in errors)
    rates = [ratio(correct, len(counts)), ratio(hits, len(present)), ratio(null_hits, len(absent))]
    return {
        "n_questions": len(rows), "n_valid": sum(r["valid"] for r in rows),
        "valid_rate": ratio(sum(r["valid"] for r in rows), len(rows)),
        "n_count": len(counts), "n_count_valid": len(errors), "count_correct": correct,
        "count_accuracy": rates[0], "count_mae": statistics.mean(errors) if errors else None,
        "n_present": len(present), "interval_hits": hits, "interval_hit_rate": rates[1],
        "mean_tiou": ratio(sum(r["interval_iou"] for r in present), len(present)),
        "false_null": sum(r["valid"] and r["prediction"]["interval"] is None for r in present),
        "n_absent": len(absent), "null_correct": null_hits, "null_accuracy": rates[2],
        "balanced_score": statistics.mean(rates) if None not in rates else None,
        "median_generation_ms": statistics.median(r["inference_ms"] for r in rows) if rows else None,
    }


def summarize_all(rows, methods):
    datasets = sorted({row["dataset"] for row in rows})
    groups = {name: [name] for name in datasets}
    if "rehab" in datasets and "cfrep" in datasets:
        groups["primary"] = ["rehab", "cfrep"]
    return {key: {m: summarize([r for r in rows if r["dataset"] in names and r["method"] == m])
                  for m in methods} for key, names in groups.items()}


def make_plan(args):
    adapters = {}
    for spec in args.adapter:
        name, path = spec.split("=", 1)
        if not name.isidentifier() or name in adapters or name == "base":
            raise ValueError(f"Bad or duplicated adapter name {name}")
        adapters[name] = Path(path)
    methods = (["base"] if args.base else []) + list(adapters)
    cases = {c["video_id"]: c for c in json.loads(
        (args.data / f"{args.split}_cases.json").read_text(encoding="utf-8"))["cases"]}
    files, groups = {}, {}
    for dataset in args.datasets:
        path = args.data / f"{args.split}_{dataset}.jsonl"
        files[dataset] = file_sha(path)
        selected = set()
        for r in load_rows(path):
            key = r["video_id"]
            if key not in selected and args.limit and len(selected) >= args.limit:
                continue
            selected.add(key)
            case = cases[key]
            if dataset != case["dataset"] or case["video"] != r["messages"][0]["content"][0]["video"]:
                raise ValueError(f"Manifest disagreement for {key}")
            if key not in groups:
                if file_sha(case["video"]) != case["sha256"]:
                    raise ValueError(f"Video changed: {key}")
                groups[key] = []
            groups[key].append(r)
    config = {"base": str(args.model), "split": args.split, "files": files, "limit": args.limit,
              "methods": methods, "frames": 32, "max_new_tokens": 128, "do_sample": False,
              "cases_sha256": file_sha(args.data / f"{args.split}_cases.json"),
              "adapters": {name: {"path": str(path), "sha256": file_sha(path / "adapter_model.safetensors")}
                           for name, path in adapters.items()}}
    if args.static_first_frame:
        config["control"] = "first_frame_repeated"
    return config, groups, cases, adapters


def main():
    args = parse_args()
    cv.setNumThreads(1)
    cfg, groups, cases, adapters = make_plan(args)
    methods = cfg["methods"]
    if not groups:
        raise ValueError("Empty split")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    config = out / "config.json"
    records = out / "predictions.jsonl"
    done = set()
    if args.resume:
        if json.loads(config.read_text(encoding="utf-8")) != cfg:
            raise ValueError("Inputs changed since last run")
        if records.exists():
            for row in load_rows(records):
                done.add((row["question_id"], row["method"]))
    elif config.exists() or records.exists():
        raise FileExistsError("Use --resume or choose a new --output")
    else:
        write_json(config, cfg)

    torch.manual_seed(42)
    started = time.monotonic()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = load_quantized_base(args.model)
    for i, (name, path) in enumerate(adapters.items()):
        if i == 0:
            model = PeftModel.from_pretrained(model, path, adapter_name=name, is_trainable=False)
        else:
            model.load_adapter(path, adapter_name=name, is_trainable=False)
    model.eval()
    print(f"{len(groups)} videos, {methods}", flush=True)
    for video_n, (vid, items) in enumerate(groups.items(), 1):
        if all((item["question_id"], name) in done for item in items for name in methods):
            continue
        case = cases[vid]
        video, meta = read_frames(case["video"], num_frames=32)
        if args.static_first_frame:
            video = video[:1].repeat(len(meta["frames_indices"]), axis=0)
        if len(meta["frames_indices"]) != 32:
            raise ValueError(f"{vid} has fewer than 32 sampled frames")
        pixel_hash = hashlib.sha256(video.tobytes()).hexdigest()
        for idx, item in enumerate(items):
            # Only the user message is encoded. Each method reuses this exact tensor batch.
            inputs = encode_messages(processor, item["messages"][:-1], video, meta, True)
            prompt_hash = hashlib.sha256(inputs["input_ids"].numpy().tobytes()).hexdigest()
            inputs = inputs.to(model.device)
            shift = (video_n + idx) % len(methods)
            for name in methods[shift:] + methods[:shift]:
                key = item["question_id"], name
                if key in done:
                    continue
                if name != "base":
                    model.set_adapter(name)
                context = model.disable_adapter() if name == "base" and adapters else nullcontext()
                with context:
                    torch.cuda.synchronize()
                    text, ms = predict_text(model, processor, inputs)
                prediction, error = parse_task_prediction(text, item["task"], case["duration"])
                expected = json.loads(item["messages"][-1]["content"][0]["text"])
                result = dict(dataset=case["dataset"], subject=case["subject"], recording=case["recording"],
                              video_id=vid, method=name, question_id=item["question_id"], task=item["task"],
                              target_rep=item["target_rep"], sampled_frame_indices=meta["frames_indices"],
                              frames_sha256=pixel_hash, prompt_sha256=prompt_hash, duration_sec=case["duration"],
                              raw_text=text, expected=expected, prediction=prediction, parse_error=error,
                              inference_ms=round(ms, 2), **score_question(item["task"], expected, prediction))
                with records.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(result, ensure_ascii=False) + "\n")
                done.add(key)
            del inputs
        print(f"{video_n}/{len(groups)} {vid}, predictions={len(done)}, {time.monotonic()-started:.1f}s", flush=True)
    rows = load_rows(records)
    expected_keys = {(i["question_id"], m) for items in groups.values() for i in items for m in methods}
    if done != expected_keys or len(rows) != len(expected_keys):
        raise ValueError("Duplicate, extra or missing results")
    pairs = {}
    for r in rows:
        k = r["question_id"]
        signature = (r["frames_sha256"], r["prompt_sha256"], r["sampled_frame_indices"], r["expected"])
        if pairs.setdefault(k, signature) != signature:
            raise ValueError(f"Unpaired inputs: {k}")
    summary = summarize_all(rows, methods)
    write_json(out / "summary.json", summary)
    print(json.dumps(summary.get("primary", summary)), flush=True)


if __name__ == "__main__":
    main()
