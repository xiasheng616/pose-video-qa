import argparse
from pathlib import Path
import json




def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-cases", type=Path, required=True)
    parser.add_argument("--val-cases", type=Path, required=True)
    parser.add_argument("--eval-cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--question-mode", choices=("fixed", "multi"), default="fixed")
    args = parser.parse_args()

    return args




def load_cases(path) :

    with path.open("r", encoding="utf-8") as f:
        cases = json.load(f)["cases"]

    return cases




def make_record(case, question, answer):
    messages = [
        {"role": "user", "content": [
            {"type": "video", "video": case["video"]},
            {"type": "text", "text": question},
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




def build_example(case) :

    QUESTION = (
        "视频中完成了几次深蹲？第三次从第几秒开始，到第几秒结束？"
        "只返回 JSON，包含 count 和 third_rep。"
        "third_rep 用 [开始秒数, 结束秒数] 表示，少于三次时填 null。"
    )

    repetitions = case["repetitions"]

    answer = {"count": len(repetitions),
              "third_rep": repetitions[2] if len(repetitions) >= 3 else None}

    return make_record(case, QUESTION, answer)




def write_jsonl(path, rows) :

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")




def build_multi_examples(case, positive_k):

    repetitions = case["repetitions"]
    video_id = case["video_id"]

    question = "视频中完成了几次深蹲？只返回含 count 的 JSON。"
    count_row = make_record(case, question, {"count": len(repetitions)})
    count_row.update(task="count", target_rep=None, question_id=f"{video_id}:count")
    rows = [count_row]

    for k in (positive_k, len(repetitions) + 1):
        question = (
            f"第{k}次深蹲从哪秒开始，到哪秒结束？"
            '只返回包含 interval 的 JSON。区间用 [开始秒数, 结束秒数] 表示，无该次动作填 null。'
        )

        answer = {"interval": repetitions[k - 1] if 1 <= k <= len(repetitions) else None}
        row = make_record(case, question, answer)

        row.update(task="locate", target_rep=k, question_id=f"{video_id}:rep-{k}")
        rows.append(row)


    return rows





def build_multi_records(cases):

    seen_by_count = {}
    records = []
    for case in cases:
        count = len(case["repetitions"])
        seen = seen_by_count.get(count, 0)
        positive_k = count - seen % count
        records.extend(build_multi_examples(case, positive_k))
        seen_by_count[count] = seen + 1

    return records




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

    if args.question_mode == "multi":
        records_by_file = {
            "train.jsonl": build_multi_records(train_cases),
            "validation.jsonl": build_multi_records(val_cases),
            "test.jsonl": build_multi_records(eval_cases),
        }
    else:
        records_by_file = {
            "train.jsonl": [build_example(case) for case in train_cases],
            "validation.jsonl": [build_example(case) for case in val_cases],
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, records in records_by_file.items():
        write_jsonl(output_dir / filename, records)








if __name__ == "__main__":
    main()