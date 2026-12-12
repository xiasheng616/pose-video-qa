"""Download a subject-balanced BigThree100 squat subset for local research."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import re
import time

import cv2 as cv
import requests

BASE = "https://digital-media-lab.uni-bremen.de/BigThree100/"
LABELS = "filter csvs/Participant Table - Labeling Squats.csv"
# Chosen by set length before training. No camera, clip or set from these people is trained on.
TEST_PEOPLE = {5, 30, 46, 64, 78, 83, 87, 93, 98, 100}
PILOTS = {2: 1, 43: 1, 76: 4, 86: 2}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/bigthree100"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--proxy", help="Optional process-local proxy URL")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--alternate", type=int, choices=(0, 1, 2, 3), default=0)
    parser.add_argument("--people", type=int, nargs="+")
    return parser.parse_args()


def select_sets(csv_path, alternate=0):
    subjects = {}
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            match = re.fullmatch(r"P(\d+)SQ([1-4])", row["SetID"])
            if not match or not row["#Reps"].isdigit():
                continue
            pid, n = map(int, match.groups())
            entry = dict(set_id=row["SetID"], person_id=pid, count=int(row["#Reps"]),
                         split="test" if pid in TEST_PEOPLE else "train")
            priority = (PILOTS.get(pid) != n, entry["count"], n)
            subjects.setdefault(pid, []).append((priority, entry))
    items = [sorted(group)[alternate][1] for group in subjects.values() if len(group) > alternate]
    return sorted(items, key=lambda x: (x["count"], x["person_id"]))


def fetch(rel, dest, proxy):
    """Resume interrupted downloads. The final name is only used after a complete response."""
    if dest.is_file():
        return
    temp = dest.with_suffix(dest.suffix + ".part")
    proxies = {"https": proxy} if proxy else {}
    for attempt in range(5):
        try:
            offset = temp.stat().st_size if temp.exists() else 0
            headers = {"Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with requests.get(BASE + rel, headers=headers, proxies=proxies, stream=True, timeout=(15, 60)) as r:
                r.raise_for_status()
                if r.status_code == 206:
                    span = r.headers["Content-Range"]
                    if not span.startswith(f"bytes {offset}-"):
                        raise ValueError(f"unexpected byte range {span}")
                    total = int(span.rsplit("/", 1)[1])
                else:
                    offset, total = 0, int(r.headers.get("Content-Length", -1))
                with temp.open("ab" if offset else "wb") as out:
                    for block in r.iter_content(128 * 1024):
                        out.write(block)
            if total > 0 and temp.stat().st_size != total:
                raise IOError("incomplete response")
            if dest.suffix == ".mp4":
                with temp.open("rb") as f:
                    if f.read(8)[4:8] != b"ftyp":
                        raise ValueError("invalid MP4 header")
            temp.replace(dest)
            return
        except (requests.RequestException, OSError, ValueError) as error:
            if attempt == 4:
                raise
            print(f"retry {dest.name}: {type(error).__name__}", flush=True)
            time.sleep(2 ** attempt)


def download(root, item, proxy):
    name = item["set_id"]
    rel = f"data/P{item['person_id']}/{name}.mp4"
    path = root / f"{name}.mp4"
    fetch(rel, path, proxy)
    cap = cv.VideoCapture(str(path))
    try:
        n = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv.CAP_PROP_FPS)
        if n < 32 or fps <= 0 or not cap.read()[0]:
            raise IOError(f"cannot decode {name}")
    finally:
        cap.release()
    return f"{name} {n} frames, {fps:.2f} fps, {path.stat().st_size / 1e6:.1f} MB"


def main():
    args = parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    csv_path = args.root / "squats.csv"
    if args.download:
        fetch(LABELS, csv_path, args.proxy)
    items = select_sets(csv_path, args.alternate)
    if args.people:
        items = [x for x in items if x["person_id"] in args.people]
    items = items[:args.limit]
    print(f"Selected {len(items)} people, alternate={args.alternate}", flush=True)
    if not args.download:
        print(json.dumps(items, indent=2))
        return
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(download, args.root, item, args.proxy): item for item in items}
        for i, job in enumerate(as_completed(jobs), 1):
            try:
                print(f"{i}/{len(jobs)} {job.result()}", flush=True)
            except Exception as exc:
                failures.append(jobs[job]["set_id"])
                print(f"failed {failures[-1]}: {exc}", flush=True)
    if failures:
        raise SystemExit(f"Retry failed sets {failures}")


if __name__ == "__main__":
    main()
