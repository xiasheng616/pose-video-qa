import argparse
from pathlib import Path
import json
import cv2 as cv
import csv







def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--video-id", type=str)
    parser.add_argument("--camera", type=int, choices=[17, 18])
    parser.add_argument("--reps", type=int, nargs=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    return args




def read_reps(csv_path, video_id, first_rep, last_rep) :

    with csv_path.open("r", encoding="utf-8") as f:

        reader = csv.DictReader(f, delimiter=";")

        selected = []

        for row in reader:

            rep_no = int(row["repetition_number"])
            if row["exercise_id"] == "6" and row["video_id"] == video_id and first_rep <= rep_no <= last_rep:

                row["first_frame"] = int(row["first_frame"])
                row["last_frame"] = int(row["last_frame"])
                selected.append(row)

    return selected




def write_clip(source_path, clip_path, clip_start, clip_end) :

    cap = cv.VideoCapture(str(source_path))

    fps = cap.get(cv.CAP_PROP_FPS)
    height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))


    cap.set(cv.CAP_PROP_POS_FRAMES, clip_start)
    codec = cv.VideoWriter_fourcc(*"mp4v")
    writer = cv.VideoWriter(str(clip_path), codec, fps, (width, height))

    if not writer.isOpened() :
        raise ValueError("写入器创建失败")

    for _ in range(clip_start, clip_end):

        ok, frame = cap.read()

        if ok:
            writer.write(frame)
        else:
            raise ValueError("读取帧失败")

    writer.release()
    cap.release()

    return fps



def prepare_case(data_path, output_dir, video_id, camera, first_rep, last_rep):

    # 用传入参数替代 args.xxx，沿用原来的剪片和时间换算
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_reps(data_path / "Segmentation.csv", video_id, first_rep, last_rep)

    clip_start = rows[0]["first_frame"]
    clip_end = rows[-1]["last_frame"] + 1

    suffix = "-transposed" if camera == 18 else ""
    filename = f"{video_id}-Camera{camera}-30fps{suffix}.mp4"
    source_path = data_path / "Ex6" / filename

    fps = write_clip(source_path, output_dir / "clip.mp4", clip_start, clip_end)

    repetitions = []

    for row in rows:

        start_frame = row["first_frame"]
        end_frame = (row["last_frame"] + 1)

        repetitions.append([(start_frame - clip_start) / fps, (end_frame - clip_start) / fps])

    count = len(repetitions)
    third_rep = repetitions[2] if count >= 3 else None

    case = {
        "video_id": f"{video_id}_cam{camera}_reps{first_rep}-{last_rep}",
        "video": (output_dir / "clip.mp4").as_posix(),
        "source_video": source_path.name,
        "person_id": int(rows[0]["person_id"]),
        "source_fps": fps,
        "source_frame_range": [clip_start, clip_end],
        "repetitions": repetitions,
        "count": count,
        "third_rep": third_rep,
        "correctness": [int(row["correctness"]) for row in rows],
    }



    return case




def main() :

    args = parse_args()

    data_path = args.data
    output_dir = args.output

    case = prepare_case(data_path, args.output, args.video_id, args.camera, *args.reps)
    output_path = output_dir / "cases.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump({"cases": [case]}, f, ensure_ascii=False, indent=2)
















if __name__ == "__main__":
    main()
