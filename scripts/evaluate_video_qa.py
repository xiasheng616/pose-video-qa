import argparse
from pathlib import Path
import json




def parse_args():

    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    return parser.parse_args()


def interval_iou(truth, predicted) :

    if predicted is None:
        return 0.0
    a_start, a_end = truth
    b_start, b_end = predicted
    overlap = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    return overlap / ((a_end - a_start) + (b_end - b_start) - overlap)


def score_video(repetitions, prediction) :

    valid = prediction is not None
    gt_third = repetitions[2] if len(repetitions) >= 3 else None
    pred_third = prediction["third_rep"] if valid else None
    count_abs_error = abs(prediction["count"] - len(repetitions)) if valid else None

    if gt_third is None:
        third_iou = None
        no_third_correct = valid and pred_third is None
    else:
        third_iou = interval_iou(gt_third, pred_third)
        no_third_correct = None

    evaluation = {
        "valid": valid,
        "count_abs_error": count_abs_error,
        "third_iou": third_iou,
        "no_third_correct": no_third_correct,
    }

    return evaluation




def summarize(rows,methods=("pose_rule", "rgb", "rgb_pose")) :

    summary = {}

    for method in methods:
        method_rows = [r for r in rows if r["method"] == method]
        n_videos = len(method_rows)
        n_valid = sum(r["valid"] for r in method_rows)
        count_errors = [r["count_abs_error"] for r in method_rows if r["count_abs_error"] is not None]
        ious = [r["third_iou"] for r in method_rows if r["third_iou"] is not None]
        no_third_flags = [r["no_third_correct"] for r in method_rows if r["no_third_correct"] is not None]

        valid_rate = n_valid / n_videos if n_videos else None
        count_mae = sum(count_errors) / len(count_errors) if count_errors else None
        third_hit_rate = sum(iou >= 0.5 for iou in ious) / len(ious) if ious else None
        no_third_accuracy = sum(no_third_flags) / len(no_third_flags) if no_third_flags else None
        count_accuracy = sum(e == 0 for e in count_errors) / n_videos if n_videos else None
        summary[method] = {
            "n_videos": n_videos,
            "n_valid": n_valid,
            "n_with_third": len(ious),
            "n_without_third": len(no_third_flags),
            "valid_rate": valid_rate,
            "count_mae": count_mae,
            "third_hit_rate": third_hit_rate,
            "no_third_accuracy": no_third_accuracy,
            "count_accuracy": count_accuracy,
        }

    return summary







def main() :
    from analyze_squat import find_repetitions

    args = parse_args()
    cases_path = args.cases
    predictions_path = args.predictions
    output_dir = args.output

    with cases_path.open("r", encoding="utf-8") as f:
        cases_inf = json.load(f)

    cases = cases_inf["cases"]

    rows = []

    for case in cases :


        video_id = case["video_id"]


        with (predictions_path / "rgb" / video_id / "result.json").open("r", encoding="utf-8") as f:
            rgb = json.load(f)

        with (predictions_path / "rgb_pose" / case["video_id"] / "result.json").open("r", encoding="utf-8") as f:
            rgb_pose = json.load(f)

        indices = rgb["sampled_frame_indices"]
        angles = rgb_pose["pose_evidence"]

        if angles is None or indices != rgb_pose["sampled_frame_indices"] or [r["frame_index"] for r in angles] != indices:
            raise ValueError(f"{video_id} 的三组输入帧不一致")

        pose_reps = find_repetitions(angles)
        third = pose_reps[2] if len(pose_reps) >= 3 else None
        pose_reps = {
            "count": len(pose_reps),
            "third_rep": [third["start_sec"], third["end_sec"]] if third else None,
        }
        qwen_rgb_reps = rgb["prediction"]
        qwen_rgb_pose_reps = rgb_pose["prediction"]

        pose_scores = score_video(case["repetitions"], pose_reps)
        rgb_scores = score_video(case["repetitions"], qwen_rgb_reps)
        rgb_pose_scores = score_video(case["repetitions"], qwen_rgb_pose_reps)

        method_predictions = (
            ("pose_rule", pose_reps, pose_scores, {}),
            ("rgb", qwen_rgb_reps, rgb_scores, rgb),
            ("rgb_pose", qwen_rgb_pose_reps, rgb_pose_scores, rgb_pose),
        )

        for method, prediction, scores, raw_output in method_predictions:
            row = {
                "video_id": video_id,
                "method": method,
                "repetitions": case["repetitions"],
                "prediction": prediction,
                "inference_ms": raw_output.get("inference_ms"),
                "parse_error": raw_output.get("parse_error"),
            }
            row.update(scores)
            rows.append(row)


    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "per_video.json").open("w", encoding="utf-8") as f:
        json.dump({"cases": rows}, f, ensure_ascii=False, indent=2)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summarize(rows), f, ensure_ascii=False, indent=2)



if __name__ == "__main__":

    main()