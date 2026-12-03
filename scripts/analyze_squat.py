import argparse
from pathlib import Path
import numpy as np
import json
import csv
import matplotlib.pyplot as plt


def parse_args():

    parser = argparse.ArgumentParser()
    parser.add_argument("--pose", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    return parser.parse_args()


def calc_knee_angle(keypoints):
    if keypoints is None:
        return None

    # 每个点是 [x, y, score]，取左髋、左膝、左踝
    points = np.asarray([keypoints[i] for i in (11, 13, 15)], dtype=float)
    if not np.all(points[:, 2] >= 0.3):
        return None

    hip_xy, knee_xy, ankle_xy = points[:, :2]
    u = hip_xy - knee_xy
    v = ankle_xy - knee_xy
    len_u = np.linalg.norm(u)
    len_v = np.linalg.norm(v)
    if not (len_u > 0 and len_v > 0):
        return None

    cos_angle = np.dot(u, v) / (len_u * len_v)
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1, 1))))


def find_repetitions(angle_rows, stand_deg=155, bottom_deg=110) :

    repetitions = []

    seen_standing = False
    start_sec = None
    reached_bottom = False

    for angle in angle_rows :

        angle_deg = angle["angle_deg"]
        timestamp_sec = angle["timestamp_sec"]

        if angle_deg is None:
            seen_standing, start_sec, reached_bottom = False, None, False
            continue

        if angle_deg >= stand_deg:
            if start_sec is not None and reached_bottom:
                repetitions.append({"start_sec": start_sec, "end_sec": timestamp_sec})
            seen_standing, start_sec, reached_bottom = True, None, False
        elif seen_standing:
            if start_sec is None:
                start_sec = timestamp_sec
            reached_bottom = reached_bottom or angle_deg <= bottom_deg

    return repetitions









def main():

    args = parse_args()
    pose_path = args.pose
    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    with pose_path.open("r", encoding="utf-8") as f:
        pose = json.load(f)

    angle_rows = []

    for frame in pose["frames"] :

        angle_deg = calc_knee_angle(frame["keypoints"])

        angle_rows.append({
            "frame_index" : frame["frame_index"],
            "timestamp_sec" : frame["timestamp_sec"],
            "angle_deg" : angle_deg
        }
        )

    columns = ["frame_index", "timestamp_sec", "angle_deg"]
    with (output_dir / "knee_angles.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(angle_rows)

    repetitions = find_repetitions(angle_rows)
    third = repetitions[2] if len(repetitions) >= 3 else None

    payload = {
        "count": len(repetitions),
        "repetitions": repetitions,
        "third_rep": [third["start_sec"], third["end_sec"]] if third else None,
    }

    result_path = output_dir / "repetitions.json"
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    times = [row["timestamp_sec"] for row in angle_rows]
    angles = [row["angle_deg"] if row["angle_deg"] is not None else np.nan for row in angle_rows]
    fig, ax = plt.subplots()
    ax.plot(times, angles)
    ax.set(xlabel="Time (s)", ylabel="Knee angle (deg)")
    fig.savefig(output_dir / "knee_angles.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()