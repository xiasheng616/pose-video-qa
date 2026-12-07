import argparse
from pathlib import Path
import json




def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-cases", type=Path, required=True)
    parser.add_argument("--val-cases", type=Path, required=True)
    parser.add_argument("--eval-cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    return args




def load_cases(path) :

    with path.open("r", encoding="utf-8") as f:
        cases = json.load(f)["cases"]

    return cases


def build_example(case) :

    QUESTION = (
        "视频中完成了几次深蹲？第三次从第几秒开始，到第几秒结束？"
        "只返回 JSON，包含 count 和 third_rep。"
        "third_rep 用 [开始秒数, 结束秒数] 表示，少于三次时填 null。"
    )

    repetitions = case["repetitions"]
    answer = {"count": len(repetitions),
              "third_rep": repetitions[2] if len(repetitions) >= 3 else None}

    messages = [
        {"role": "user", "content": [
            {"type": "video", "video": case["video"]},
            {"type": "text", "text": QUESTION},
        ]},
        {"role": "assistant", "content": [
            {"type": "text", "text": json.dumps(answer, ensure_ascii=False)},
        ]},
    ]

    record = {
        "video_id" : case["video_id"],
        "source_video" : case["source_video"],
        "messages" : messages
    }

    return record





def write_jsonl(path, rows) :

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")






def main() :

    args = parse_args()
    output_dir = args.output

    train_cases = load_cases(args.train_cases)
    val_cases = load_cases(args.val_cases)
    eval_cases = load_cases(args.eval_cases)

    train_sources = {case["source_video"] for case in train_cases}
    val_sources = {case["source_video"] for case in val_cases}
    eval_sources = {case["source_video"] for case in eval_cases}

    overlap = (train_sources & val_sources) | ((train_sources | val_sources) & eval_sources)
    if overlap:
        raise ValueError(f"原视频跨集合 {sorted(overlap)}")

    train_records = [build_example(case) for case in train_cases]
    val_records = [build_example(case) for case in val_cases]

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "train.jsonl", train_records)
    write_jsonl(output_dir / "validation.jsonl", val_records)









if __name__ == "__main__":
    main()