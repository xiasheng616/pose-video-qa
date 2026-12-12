"""Filter BigThree100 training sets by independent count and trajectory checks.

Only the set count comes from the dataset. Rep boundaries in this module are
weak supervision. Held-out participants are never passed to the detector.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks

from scripts.prepare_bigthree import select_sets

ROOT = Path("outputs/qlora_v3")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/bigthree100"))
    p.add_argument("--output", type=Path, default=ROOT / "bigthree")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--alternate", type=int, default=0)
    p.add_argument("--clips", action="store_true", help="Export only accepted training windows")
    p.add_argument("--people", type=int, nargs="+")
    return p.parse_args()


def decode(path):
    cap = cv.VideoCapture(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 2])
    if not cap.isOpened():
        raise IOError(str(path))
    return cap


def measure(path, cache):
    """Sample at 10 Hz. Track bright horizontal bar ends in the front view."""
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if int(saved["bytes"]) == path.stat().st_size:
                return dict(saved)
    cap = decode(path)
    fps = cap.get(cv.CAP_PROP_FPS)
    n = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    if abs(fps - 30) > 0.05:
        cap.release()
        raise ValueError(f"Unsupported fps {fps}")
    y, confidence, thumbnails = [], [], []
    outside = np.r_[6:42, 144:178]
    i = 0
    try:
        while cap.grab():
            if i % 3 == 0:
                ok, bgr = cap.retrieve()
                if not ok:
                    raise IOError(f"{path} frame {i}")
                frame = cv.cvtColor(cv.resize(bgr, (384, 216)), cv.COLOR_BGR2GRAY)
                band = frame[:160, outside].astype(np.float32)
                edge = np.minimum(band[6:-6] - band[:-12], band[6:-6] - band[12:])
                line = np.clip(edge / 100, 0, 1) * np.clip((band[6:-6] - 80) / 100, 0, 1)
                row_scores = cv.blur(line, (1, 5)).mean(axis=1)
                y.append(np.argmax(row_scores) + 6)
                confidence.append(row_scores.max())
                thumbnails.append(cv.resize(frame, (64, 36), interpolation=cv.INTER_AREA))
            i += 1
    finally:
        cap.release()
    if i != n:
        raise ValueError(f"Decoded {i} of {n} frames")
    signals = dict(y=np.array(y), conf=np.array(confidence), images=np.array(thumbnails),
                   fps=fps, n=n, bytes=path.stat().st_size)
    np.savez(cache, **signals)
    return signals


def detect(signals, count):
    """Detect first, then reject disagreements. Never force a requested number of peaks."""
    y = signals["y"]
    confidence = signals["conf"]
    v = np.flatnonzero((confidence >= 0.07) & (y >= 12))
    result = {"coverage": round(len(v) / len(y), 4)}
    if result["coverage"] < 0.80:
        return {**result, "reason": "bar_visibility"}
    track = np.interp(np.arange(len(y)), v, y[v])
    track = gaussian_filter1d(median_filter(track, 3), 1.0)
    top, bottom = np.percentile(track, [12, 94])
    excursion = bottom - top
    result["range_px"] = round(float(excursion), 2)
    if excursion < 25:
        return {**result, "reason": "low_motion"}
    peaks, _ = find_peaks(track, distance=7, height=top + 0.45 * excursion,
                          prominence=max(16.0, 0.44 * excursion))
    result["detected_count"] = len(peaks)
    if len(peaks) != count:
        return {**result, "reason": "count_disagreement"}

    # Check that the side camera also distinguishes the standing and low poses.
    side = signals["images"][:, 2:32, 34:62].astype(float).reshape(len(y), -1)
    top_template = np.median(side[track < top + 0.08 * excursion], axis=0)
    bottom_template = np.median(side[peaks], axis=0)
    direction = bottom_template - top_template
    polarity = (side - top_template) @ direction / max(direction @ direction, 1.0)
    side_score = gaussian_filter1d(polarity, 0.8)
    cuts = [0] + [int(l + np.argmin(track[l:r])) for l, r in zip(peaks, peaks[1:])] + [len(track) - 1]
    intervals, low_frames = [], []
    for peak, left, right in zip(peaks, cuts, cuts[1:]):
        height = track[peak] - top
        standing = top + 0.14 * height
        before = np.flatnonzero(track[left:peak] <= standing)
        after = np.flatnonzero(track[peak:right + 1] <= standing)
        if not len(before) or not len(after):
            continue
        a, b = left + before[-1], peak + after[0]
        if not (7 <= b - a <= 65):
            continue
        if confidence[a:b + 1].mean() < .09:
            continue
        high = np.max(side_score[max(a, peak-2):min(b+1, peak+3)])
        if high - max(side_score[a], side_score[b]) < .35:
            continue
        start, end = int(max(a - 1, left) * 3), int(min(b + 1, right) * 3)
        if intervals and start < intervals[-1][1]:
            continue
        intervals.append([start, end])
        low_frames.append(int(peak * 3))
    result.update(intervals=intervals, low_frames=low_frames)
    if len(intervals) < max(2, 0.75 * count):
        return {**result, "reason": "cycle_quality"}
    return {**result, "reason": "accepted"}


def windows(item, intervals):
    """Use at most four non-overlapping windows per set, with one view per window."""
    runs = []
    for a, b in intervals:
        if not runs or a - runs[-1][-1][1] > 35:
            runs.append([])
        runs[-1].append([a, b])
    chosen = []
    for run in runs:
        pos = 0
        while len(run) - pos >= 2 and len(chosen) < 4:
            k = 2 + (item["person_id"] + len(chosen)) % 3
            remaining = len(run) - pos
            k = min(k, remaining)
            if remaining == k + 1 and k > 2:
                k -= 1
            chosen.append(run[pos:pos + k])
            pos += k
    return chosen


def export(path, item, selected, dest, fps):
    cases, jobs = [], []
    for i, group in enumerate(selected):
        a, b = group[0][0], group[-1][1]
        view = (item["person_id"] + i) % 2
        key = f"bt_{item['set_id']}_{a}_{b}"
        file = dest / f"{key}.mp4"
        cases.append(dict(video_id=key, video=file.as_posix(), source_video=path.name,
                          person_id=item["person_id"], recording_id=item["set_id"],
                          source_fps=fps, source_frame_range=[a, b],
                          view=("front", "side")[view], label_type="weak",
                          repetitions=[[(x-a)/fps, (y-a)/fps] for x, y in group]))
        if file.exists():
            cap = decode(file)
            valid = int(cap.get(cv.CAP_PROP_FRAME_COUNT)) == b - a
            cap.release()
            if valid:
                continue
        jobs.append((a, b, view, file))
    if not jobs:
        return cases
    cap = decode(path)
    cursor = 0
    try:
        for a, b, view, file in jobs:
            temp = file.with_suffix(".tmp.mp4")
            writer = cv.VideoWriter(str(temp), cv.VideoWriter_fourcc(*"mp4v"), fps, (282, 320))
            if not writer.isOpened():
                raise IOError(str(temp))
            try:
                while cursor < b:
                    if not cap.grab():
                        raise IOError(f"{path} frame {cursor}")
                    if cursor >= a:
                        ok, frame = cap.retrieve()
                        if not ok:
                            raise IOError(f"{path} frame {cursor}")
                        w = frame.shape[1] // 2
                        writer.write(cv.resize(frame[:, view*w:(view+1)*w], (282, 320), interpolation=cv.INTER_AREA))
                    cursor += 1
            finally:
                writer.release()
            temp.replace(file)
    finally:
        cap.release()
    return cases


def process(item, args):
    path = args.data / (item["set_id"] + ".mp4")
    if not path.exists():
        return {**item, "reason": "pending"}, []
    try:
        s = measure(path, args.output / "signals" / f"{path.stem}.npz")
        result = detect(s, item["count"])
        groups = windows(item, result.get("intervals", [])) if result["reason"] == "accepted" else []
        if not groups and result["reason"] == "accepted":
            result["reason"] = "no_contiguous_pair"
        cases = export(path, item, groups, args.output / "clips", float(s["fps"])) if args.clips and groups else []
        return {**item, **result, "n_windows": len(groups)}, cases
    except (ValueError, IOError, cv.error) as error:
        return {**item, "reason": "decode_error", "error": str(error)}, []


def main():
    args = parse_args()
    cv.setNumThreads(1)
    for name in ("signals", "clips"):
        (args.output / name).mkdir(parents=True, exist_ok=True)
    items = [x for x in select_sets(args.data / "squats.csv", args.alternate)
             if x["split"] == "train" and (not args.people or x["person_id"] in args.people)]
    audit, cases = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row, clips in pool.map(lambda x: process(x, args), items):
            audit.append(row)
            cases.extend(clips)
            if row["reason"] != "pending":
                print(row["set_id"], row["reason"], row["count"], row.get("detected_count"),
                      row.get("n_windows"), flush=True)
    payload = {"audit": audit, "cases": cases}
    name = ("segments" if args.clips else "scan") + f"_{args.alternate}.json"
    (args.output / name).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"{len(cases)} windows, {sum(x['reason']=='accepted' for x in audit)} accepted recordings")


if __name__ == "__main__":
    main()
