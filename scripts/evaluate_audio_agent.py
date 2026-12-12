import argparse
from pathlib import Path
import json
import re
from scripts.video_qa_agent import build_handlers, run_agent, is_stand_cue
from scripts.smoke_lora_step import load_quantized_base
from transformers import AutoProcessor
import time



def parse_args():

    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", type=Path, default=Path("models/qwen3-vl-4b-instruct"))
    return parser.parse_args()


def is_correct(pose_ok, audio_ok, expected_gap, predicted_gap):
    correct = (
            pose_ok and audio_ok
            and expected_gap is not None
            and predicted_gap is not None
            and abs(predicted_gap - expected_gap) <= 0.02
    )

    return correct


def run_case(case, question, processor, model):

    video = Path(case["video"])
    reps = json.loads(Path(case["repetitions"]).read_text(encoding="utf-8"))["repetitions"]
    transcript = json.loads(Path(case["transcript"]).read_text(encoding="utf-8"))
    if Path(transcript["video"]).resolve() != video.resolve():
        raise ValueError("字幕与视频不匹配")

    handlers = build_handlers(video, reps, transcript, processor, model)
    start = time.perf_counter()
    answer, trace, retried = run_agent(question, handlers, processor, model)
    elapsed_ms = (time.perf_counter() - start) * 1000

    cues = [s for s in transcript["segments"] if is_stand_cue(s["text"])]
    expected_gap = reps[0]["end_sec"] - cues[0]["start_sec"] if reps and cues else None
    predicted_gap = parse_gap(answer)

    pose_ok = any(h["name"] == "locate_repetition" and h["arguments"].get("k") == 1
                  and h["result"].get("found") for h in trace)
    audio_ok = any(h["name"] == "read_audio_segments" and not h["arguments"]
                   and any(is_stand_cue(s["text"]) for s in h["result"].get("segments", []))
                   for h in trace)

    result = {
        "case_id": case["case_id"],
        "question": question,
        "answer": answer,
        "trace": trace,
        "retried": retried,
        "elapsed_ms": elapsed_ms,
        "expected_gap": expected_gap,
        "predicted_gap": predicted_gap,
        "pose_ok": pose_ok,
        "audio_ok": audio_ok,
        "correct": is_correct(pose_ok, audio_ok, expected_gap, predicted_gap),
    }

    return result


def parse_gap(answer):
    hits = re.findall(r"(?:相差|隔了|间隔(?:为|是)?)\s*约?\s*([0-9]+(?:\.[0-9]+)?)\s*秒", answer)
    return float(hits[0]) if len(hits) == 1 else None


def summarize(rows):

    total = len(rows)
    passed = sum(r["correct"] for r in rows)

    retried_rows = [
        r for r in rows if r.get("retried") is True
    ]

    recovered = sum(r["correct"] for r in retried_rows)

    retry_success_rate = (
        recovered / len(retried_rows) if retried_rows else None
    )
    return {
        "total": total,
        "correct": passed,
        "incorrect": total - passed,
        "accuracy": passed / total if total else None,
        "errors": sum("error" in r for r in rows),
        "retried": len(retried_rows),
        "recovered": recovered,
        "retry_success_rate": retry_success_rate
    }


def rescore(rows):
    rescored = []

    for original in rows:
        row = original.copy()

        if "error" not in row:
            row["predicted_gap"] = parse_gap(row["answer"])
            row["correct"] = is_correct(
                row["pose_ok"], row["audio_ok"],
                row["expected_gap"], row["predicted_gap"]
            )

        rescored.append(row)

    return rescored



def score_pairs(rows, reference):

    meta = {r["case_id"]: r for r in reference["cases"]}
    pairs = {r["pair_id"]: {} for r in reference["cases"]}
    for row in rows:
        ref = meta[row["case_id"]]
        pairs[ref["pair_id"]][ref["variant"]] = row

    errors = []
    both_correct = 0
    for pair in pairs.values():
        early = pair.get("early", {}).get("predicted_gap")
        late = pair.get("late", {}).get("predicted_gap")
        if early is None or late is None:
            continue
        shift = early - late
        errors.append(abs(shift - reference["paired_shift_sec"]))
        if pair["early"]["correct"] and pair["late"]["correct"]:
            both_correct += 1

    return {
        "total_pairs": len(pairs),
        "valid_pairs": len(errors),
        "both_correct": both_correct,
        "shift_mae_sec": sum(errors) / len(errors) if errors else None,
    }


def main():
    args = parse_args()

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = load_quantized_base(args.model)
    model.eval()

    batch = json.loads(args.cases.read_text(encoding="utf-8"))
    cases = batch["cases"][:args.limit]
    question = batch["question"]

    rows = []
    for case in cases:
        try:
            row = run_case(case, question, processor, model)

        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            row = {
                "case_id": case.get("case_id"),
                "error": str(exc),
                "correct": False
            }

        rows.append(row)

    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in [("results", rows), ("summary", summarize(rows))]:
        path = args.output / f"{name}.json"
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")




if __name__ == "__main__":
    main()