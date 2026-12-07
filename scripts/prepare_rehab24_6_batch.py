import argparse
from pathlib import Path
import json
import csv
from prepare_rehab24_6_clip import prepare_case







def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--people", type=int, nargs="+")
    args = parser.parse_args()

    return args



def group_reps(rows) :

    run = []

    groups = []

    for row in rows :

        if row["correctness"] == "0":
            if run:
                groups.append(run)  # 收下前面攒好的动作
                run = []  # 下一次从空组开始
            continue  # 跳过当前这次，读下一行

        if not run:
            run.append(row)
            continue

        previous = run[-1]

        gap = int(row["first_frame"]) - int(previous["last_frame"]) - 1
        consecutive = int(row["repetition_number"]) == int(previous["repetition_number"]) + 1
        same_view = row["cam17_orientation"] == previous["cam17_orientation"]
        # consecutive、same_view 和 0 <= gap <= 30 都成立才接到上一组。

        if consecutive and same_view and 0 <= gap <= 30:
            run.append(row)
        else:
            groups.append(run)
            run = [row]

    if run :
        groups.append(run)

    return groups



def main() :

    args = parse_args()

    data_path = args.data
    output_dir = args.output

    recordings = {}

    with (data_path / "Segmentation.csv").open("r", encoding="utf-8") as f:
        rows = csv.DictReader(f, delimiter=";")

        for row in rows:
            if row["exercise_id"] == "6":
                recordings.setdefault(row["video_id"], []).append(row)


    split_people = {"train": {1, 3, 4, 6, 9}, "validation": {2, 5}, "test": {7, 8}}

    cases_by_split = {name: [] for name in split_people}

    for video_id, recording_rows in recordings.items():
        person_id = int(recording_rows[0]["person_id"])
        if args.people is not None and person_id not in args.people:
            continue

        split = next(name for name, ids in split_people.items() if person_id in ids)
        recording_rows.sort(key=lambda row: int(row["repetition_number"]))

        for run in group_reps(recording_rows):

            cursor = 0

            while len(run) - cursor >= 2:
                remaining = len(run) - cursor
                size = 2 if remaining in (5, 6) else min(4, remaining)
                chunk = run[cursor:cursor + size]
                cursor += size

                first_rep = int(chunk[0]["repetition_number"])
                last_rep = int(chunk[-1]["repetition_number"])

                clip_dir = output_dir / "clips" / f"{video_id}_reps{first_rep}-{last_rep}"
                case = prepare_case(data_path, clip_dir, video_id, 18, first_rep, last_rep)
                cases_by_split[split].append(case)


    for split, cases in cases_by_split.items():
        if cases:
            path = output_dir / f"{split}_cases.json"
            with path.open("w", encoding="utf-8") as f:
                json.dump({"cases": cases}, f, ensure_ascii=False, indent=2)






if __name__ == "__main__":
    main()