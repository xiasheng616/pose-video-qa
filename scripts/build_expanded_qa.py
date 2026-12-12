"""Create the V3 mixed-supervision manifest. Reuse V2's two test JSONLs byte-for-byte."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import cv2 as cv

from scripts.build_sft_dataset import build_multi_examples, build_multi_records, load_cases, make_record, write_jsonl
from scripts.prepare_bigthree import select_sets, TEST_PEOPLE

BASE = Path("outputs/qlora_v3")
REHAB = Path("outputs/rehab24_6_batch_v1")
CFREP = Path("data/cfrep/sft_v1")
FIXED = {"rehab": Path("outputs/sft_data_rehab24_6_v2_multi/test.jsonl"),
         "cfrep": Path("outputs/sft_data_cfrep_v2_multi/test.jsonl")}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=BASE / "data")
    p.add_argument("--human-only", action="store_true")
    p.add_argument("--restore-cfrep", action="store_true",
                   help="Rebuild missing CFRep train and validation clips from the source MP4s")
    p.add_argument("--segments", type=Path, nargs="+", default=[BASE / "bigthree/segments_0.json"])
    p.add_argument("--bigthree", type=Path, default=Path("data/bigthree100"))
    return p.parse_args()


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def restore_cfrep(root=CFREP):
    """Restore the original CFRep windows without including any video in the repository."""
    splits = json.loads(Path("fixtures/qlora_v3_cfrep_splits.json").read_text(encoding="utf-8"))
    (root / "clips").mkdir(parents=True, exist_ok=True)
    for split, cases in splits.items():
        for c in cases:
            name = c["source_video"]
            clip = root / "clips" / (c["video_id"] + ".mp4")
            a, b = c["source_frame_range"]
            fps = c["source_fps"]
            if not clip.exists():
                candidates = [root / "sources" / name, root.parent / "videos" / name]
                src = next((p for p in candidates if p.is_file()), None)
                if src is None:
                    raise FileNotFoundError(candidates[0])
                cap = cv.VideoCapture(str(src))
                temp = clip.with_suffix(".part.mp4")
                writer = cv.VideoWriter(str(temp), cv.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
                try:
                    if not writer.isOpened() or abs(cap.get(cv.CAP_PROP_FPS) - fps) > 0.001:
                        raise ValueError(f"Check video FPS or encoder for {src}")
                    cap.set(cv.CAP_PROP_POS_FRAMES, a)
                    for i in range(a, b):
                        ok, frame = cap.read()
                        if not ok:
                            raise IOError(f"{src} frame {i}")
                        writer.write(cv.resize(frame, (640, 360), interpolation=cv.INTER_AREA))
                finally:
                    cap.release()
                    writer.release()
                temp.replace(clip)
            c["video"] = clip.as_posix()
            c["repetitions"] = [[(x-a)/fps, (y-a)/fps] for x, y in c["source_repetition_frames"]]
        dest = root / f"{split}_cases.json"
        if not dest.exists():
            write_json(dest, {"cases": cases})
        elif load_cases(dest) != cases:
            raise ValueError(f"Existing split differs from the frozen fixture: {dest}")


def camera17(case):
    """Use the second synchronized camera only for training. Preserve recording identity."""
    other = dict(case)
    name = other["video_id"].replace("_cam18_", "_cam17_")
    dst = BASE / "camera17" / f"{name}.mp4"
    src = Path("data/rehab24_6/Ex6") / other["source_video"].replace("Camera18-30fps-transposed", "Camera17-30fps")
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        a, b = other["source_frame_range"]
        cap = cv.VideoCapture(str(src))
        if not cap.isOpened() or abs(cap.get(cv.CAP_PROP_FPS) - other["source_fps"]) > .001:
            raise ValueError(f"Invalid synchronized source {src}")
        cap.set(cv.CAP_PROP_POS_FRAMES, a)
        temp = dst.with_suffix(".temp.mp4")
        writer = cv.VideoWriter(str(temp), cv.VideoWriter_fourcc(*"mp4v"), other["source_fps"], (320, 180))
        try:
            if not writer.isOpened():
                raise IOError(str(temp))
            for i in range(a, b):
                ok, frame = cap.read()
                if not ok:
                    raise IOError(f"{src} frame {i}")
                writer.write(cv.resize(frame, (320, 180), interpolation=cv.INTER_AREA))
        finally:
            writer.release()
            cap.release()
        temp.replace(dst)
    other.update(video_id=name, source_video=src.name, video=dst.as_posix())
    return other


def identify(case, dataset):
    c = dict(case)
    c["dataset"] = dataset
    c["subject"] = dataset + ":" + str(c["subject_id"] if dataset == "cfrep" else c["person_id"])
    source = c["source_video"]
    rid = source.split("-Camera")[0] if dataset == "rehab" else Path(source).stem
    c["recording"] = dataset + ":" + rid
    c.setdefault("label_type", "annotated")
    return c


def qa_for_training(case):
    """One count, all present ordinals and one absent ordinal. Keep endpoints inside the clip."""
    count = len(case["repetitions"])
    count_row, _, absent = build_multi_examples(case, 1)
    rows = [count_row]
    for k in range(1, count + 1):
        present = build_multi_examples(case, k)[1]
        start, end = case["repetitions"][k - 1]
        interval = [round(start, 2), min(round(end, 2), int(case["duration"] * 100 + 1e-7) / 100)]
        if interval[1] <= interval[0]:
            raise ValueError("Invalid rounded time interval")
        present["messages"][-1]["content"][0]["text"] = json.dumps({"interval": interval})
        rows.append(present)
    rows.append(absent)
    for row in rows:
        row["supervision"] = case["label_type"]
        row["dataset"] = case["dataset"]
    return rows


def audit_cases(by_split):
    """Reject overlaps by participant, synchronized recording, file hash and within-view time."""
    seen, video_ids, path_rows = {}, set(), defaultdict(list)
    for split, group in by_split.items():
        for case in group:
            file = Path(case["video"])
            sha = file_sha(file)
            for kind, key in (("subject", case["subject"]), ("recording", case["recording"]), ("sha256", sha)):
                if seen.setdefault((kind, key), split) != split:
                    raise ValueError(f"Split leakage {kind} {key}")
            if case["video_id"] in video_ids:
                raise ValueError("Repeated video ID")
            video_ids.add(case["video_id"])
            cap = cv.VideoCapture(str(file))
            n, fps = int(cap.get(cv.CAP_PROP_FRAME_COUNT)), cap.get(cv.CAP_PROP_FPS)
            ok = cap.isOpened() and n >= 32 and fps > 0 and cap.read()[0]
            cap.release()
            if not ok:
                raise IOError(str(file))
            case.update(duration=n / fps, sha256=sha, frames=n)
            if "source_frame_range" in case:
                a, b = case["source_frame_range"]
                if n != b - a:
                    raise ValueError(f"Clip length mismatch {file}: {n} vs {b-a}")
                path_rows[case["source_video"]].append((a, b))
            prev = 0.
            for a, b in case.get("repetitions", []):
                if not prev <= a < b <= n / fps + 1e-6:
                    raise ValueError(f"Interval error {file} {a} {b} {n/fps}")
                prev = b
    for name, spans in path_rows.items():
        spans.sort()
        if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
            raise ValueError(f"Overlapping windows {name}")


def audit_sources(groups, bigthree_root):
    """Hash raw recordings separately because different crops can hide identical originals."""
    index, used = {}, {}
    for split, cases in groups.items():
        files = set()
        for case in cases:
            name = case["source_video"]
            roots = {"bigthree": [bigthree_root], "rehab": [Path("data/rehab24_6/Ex6")],
                     "cfrep": [CFREP / "sources", CFREP.parent / "batch_4b/sources", CFREP.parent / "videos"]}
            path = next((d / name for d in roots[case["dataset"]] if (d / name).is_file()), None)
            if path is None:
                raise FileNotFoundError(f"Missing raw source for the split audit: {name}")
            files.add(path)
        index[split] = {}
        for path in sorted(files):
            sha = file_sha(path)
            if sha in used:
                raise ValueError(f"Duplicate raw sources {used[sha]} and {path}")
            index[split][sha] = path.as_posix()
            used[sha] = path
    return index


def describe(cases, rows):
    return dict(subjects=len({c["subject"] for c in cases}), recordings=len({c["recording"] for c in cases}),
                videos=len({c["source_video"] for c in cases}), clips=len(cases), questions=len(rows),
                count=sum(r["task"] == "count" for r in rows),
                present=sum(r["task"] == "locate" and json.loads(r["messages"][-1]["content"][0]["text"])["interval"]
                            is not None for r in rows),
                absent=sum(r["task"] == "locate" and json.loads(r["messages"][-1]["content"][0]["text"])["interval"]
                           is None for r in rows),
                clips_by_count=dict(Counter(c.get("count", len(c.get("repetitions", []))) for c in cases)))


def bigthree_test(root):
    cases = []
    for x in select_sets(root / "squats.csv"):
        if x["split"] != "test":
            continue
        name = x["set_id"] + ".mp4"
        path = root / name
        cases.append(identify(dict(video_id="bt_full_" + x["set_id"], source_video=name,
                                   video=path.as_posix(), count=x["count"], person_id=x["person_id"],
                                   label_type="set_count"), "bigthree"))
    if len(cases) != len(TEST_PEOPLE):
        raise ValueError("Unexpected BigThree100 held-out size")
    return cases


def load_fixed(group, cases):
    text = FIXED[group].read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if rows != build_multi_records(cases):
        raise ValueError(f"Frozen questions or answers changed: {group}")
    return rows


def main():
    args = parse_args()
    cv.setNumThreads(1)
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    if args.restore_cfrep:
        restore_cfrep()
    groups = {}
    for split in ("train", "validation", "test"):
        rehab = load_cases(REHAB / f"{split}_cases.json")
        cf = load_cases(CFREP / f"{split}_cases.json" if split != "test" else Path("fixtures/cfrep_batch_32.json"))
        if split == "train":
            rehab = rehab + [camera17(x) for x in rehab]
        groups[split] = [identify(c, "rehab") for c in rehab] + [identify(c, "cfrep") for c in cf]
    if not args.human_only:
        weak = []
        for path in args.segments:
            weak += [identify(c, "bigthree") for c in load_cases(path)]
        if not weak or any(c["person_id"] in TEST_PEOPLE for c in weak):
            raise ValueError("Missing auxiliary train set or held-out person included")
        groups["train"] += weak
        groups["test"] += bigthree_test(args.bigthree)
    audit_cases(groups)
    write_json(out / "source_sha256.json", audit_sources(groups, args.bigthree))
    summary = {}
    for split, cases in groups.items():
        write_json(out / f"{split}_cases.json", {"cases": cases})
        combined = []
        summary[split] = {}
        for ds in ("rehab", "cfrep", "bigthree"):
            subset = [c for c in cases if c["dataset"] == ds]
            if not subset:
                continue
            if split == "train":
                rows = [r for c in subset for r in qa_for_training(c)]
            elif split == "validation":
                rows = build_multi_records(subset)
            elif ds in FIXED:
                rows = load_fixed(ds, subset)
            else:
                rows = []
                for c in subset:
                    # The whole set only has an official count. No interval questions.
                    row = make_record(c, "视频中完成了几次深蹲？只返回含 count 的 JSON。", {"count": c["count"]})
                    row.update(task="count", target_rep=None, question_id=c["video_id"] + ":count")
                    rows.append(row)
            summary[split][ds] = describe(subset, rows)
            combined.extend(rows)
            dest = out / f"{split}_{ds}.jsonl"
            if split == "test" and ds in FIXED:
                dest.write_bytes(FIXED[ds].read_bytes())
            else:
                write_jsonl(dest, rows)
        if len({r["question_id"] for r in combined}) != len(combined):
            raise ValueError("Duplicate question IDs")
        write_jsonl(out / f"{split}.jsonl", combined)
        summary[split]["all"] = describe(cases, combined)
        print(split, summary[split]["all"], flush=True)
    summary["jsonl_hashes"] = {p.name: file_sha(p) for p in sorted(out.glob("*.jsonl"))}
    write_json(out / "dataset_summary.json", summary)


if __name__ == "__main__":
    main()
