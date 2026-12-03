import cv2 as cv
import argparse
from pathlib import Path
import numpy as np
from transformers import AutoImageProcessor, RTDetrForObjectDetection, VitPoseForPoseEstimation
import torch
import json
import time






def parse_args():

    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--sample-fps", type=float, default=8.0)
    parser.add_argument("--output", type=Path, required=True)

    return parser.parse_args()




def main():

    args = parse_args()
    video_path = args.video

    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    overlay_dir = output_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    if not args.sample_fps > 0:
        raise ValueError("--sample-fps 必须大于 0")

    cap = cv.VideoCapture(str(video_path))

    try:

        if not cap.isOpened():
            raise OSError(f"无法打开视频：{args.video}")

        source_fps = cap.get(cv.CAP_PROP_FPS)

        if not source_fps > 0:
            raise ValueError("无法读取有效的原视频 FPS")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        det_dir = "models/rtdetr_r50vd_coco_o365"
        det_processor = AutoImageProcessor.from_pretrained(det_dir, use_fast=False)
        det_model = RTDetrForObjectDetection.from_pretrained(det_dir).to(device).eval()

        pose_dir = "models/vitpose-base-simple"
        pose_processor = AutoImageProcessor.from_pretrained(pose_dir, use_fast=False)
        pose_model = VitPoseForPoseEstimation.from_pretrained(pose_dir).to(device).eval()

        stride = max(1, round(source_fps / args.sample_fps))

        skeleton_edges = (
            (0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 5), (4, 6),  # 头部和肩
            (5, 6), (5, 11), (6, 12), (11, 12),  # 躯干
            (5, 7), (7, 9), (6, 8), (8, 10),  # 两条手臂
            (11, 13), (13, 15), (12, 14), (14, 16),  # 两条腿
        )

        frame_records = []
        frame_index = -1
        while True:

            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1
            if frame_index % stride != 0:
                continue
            timestamp_sec = frame_index / source_fps

            rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

            height, width = rgb.shape[:2]

            inputs = det_processor(images=rgb, return_tensors="pt").to(device)

            with torch.inference_mode():
                outputs = det_model(**inputs)

            result = det_processor.post_process_object_detection(
                outputs, target_sizes=[(height, width)], threshold=0.3
            )[0]

            is_person = result["labels"] == 0
            bbox_xyxy = None
            if is_person.any().item():
                best = result["scores"][is_person].argmax().item()
                bbox_xyxy = result["boxes"][is_person][best].cpu().tolist()

            keypoints = None
            if bbox_xyxy is not None:
                x1, y1, x2, y2 = bbox_xyxy
                boxes = [[[x1, y1, x2 - x1, y2 - y1]]]

                inputs = pose_processor(images=rgb, boxes=boxes, return_tensors="pt").to(device)
                with torch.inference_mode():
                    outputs = pose_model(**inputs)

                person = pose_processor.post_process_pose_estimation(outputs, boxes=boxes)[0][0]
                keypoints = torch.column_stack((person["keypoints"], person["scores"])).tolist()


            frame_records.append({
                "frame_index": frame_index,
                "timestamp_sec": timestamp_sec,
                "bbox_xyxy": bbox_xyxy,
                "keypoints": keypoints
            })


            if keypoints is not None and (len(frame_records) - 1) % 8 == 0:

                overlay = frame.copy()

                for a, b in skeleton_edges:
                    x1, y1, score1 = keypoints[a]
                    x2, y2, score2 = keypoints[b]
                    inside1 = 0 <= x1 < width and 0 <= y1 < height
                    inside2 = 0 <= x2 < width and 0 <= y2 < height

                    if inside1 and inside2 and score1 >= 0.3 and score2 >= 0.3:
                        cv.line(overlay, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

                cv.imwrite(str(overlay_dir / f"frame_{frame_index:06d}.jpg"), overlay)


    finally:
        cap.release()



    output_path = output_dir / "pose.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(
            {"video": str(args.video),
            "source_fps": source_fps,
            "frames": frame_records
             },
            f, ensure_ascii=False, indent=2)




if __name__ == "__main__":
    main()