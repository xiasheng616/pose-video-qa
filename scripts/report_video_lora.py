"""Select a full-data LoRA on validation and export paired results for offline review."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil

from scripts.build_expanded_qa import file_sha, write_json
from scripts.compare_video_lora import summarize_all
from scripts.evaluate_multi_qa import parse_task_prediction, score_question
from scripts.smoke_lora_step import load_rows

BASE = Path("outputs/qlora_v3")
REPORT = Path("reports/qlora_v3_results.json")
METHODS = ("base", "old", "new")
PINNED = {
    "rehab": "0cd15d1b3c8702e58f8c3f8f14f5a9c0e5578e9c4af1d9a1f5026f9cd873878e",
    "cfrep": "155634365608a4e9a6e0446eb3b6a32fbe6573eb6b42b7a8347ebb0c24aef2f2",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["select", "export", "verify", "plot"])
    parser.add_argument("--root", type=Path, default=BASE)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--plot", type=Path, default=Path("assets/qlora_v3_comparison.png"))
    return parser.parse_args()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def select(root):
    validation = root / "validation"
    config = read(validation / "config.json")
    if config["split"] != "validation" or config["limit"] is not None or config.get("control"):
        raise ValueError("Select only using the full validation split")
    all_scores = read(validation / "summary.json")
    scores = all_scores["primary"]
    rows = load_rows(validation / "predictions.jsonl")
    if summarize_all(rows, config["methods"]) != all_scores:
        raise ValueError("Inconsistent validation summary")
    # A model trained only on human annotations is a diagnostic control, not a full-data candidate.
    candidates = ("mixed", "refined")
    losses = {}
    for name in candidates:
        if scores[name]["n_questions"] != 60 or scores[name]["balanced_score"] is None:
            raise ValueError(f"Incomplete validation for {name}")
        stats = read(root / name / "training_summary.json")
        weights = root / name / "adapter" / "adapter_model.safetensors"
        if file_sha(weights) != config["adapters"][name]["sha256"]:
            raise ValueError(f"Adapter changed: {name}")
        losses[name] = stats["history"][-1]["validation_loss"]
    # Fixed tie breakers: localized positives, exact counts, then lower validation loss.
    def key(name):
        s = scores[name]
        return (round(s["balanced_score"], 10), s["interval_hits"], s["count_correct"], -losses[name])

    chosen = max(candidates, key=key)
    decision = {"selected": chosen, "candidates": list(candidates), "validation": scores,
                "losses": losses, "adapter_sha256": config["adapters"][chosen]["sha256"],
                "validation_hashes": config["files"]}
    target = root / "selected"
    target.mkdir(parents=True, exist_ok=True)
    file = target / "selection.json"
    if file.exists() and read(file) != decision:
        raise ValueError("Selection already frozen for this experiment")
    for filename in ("adapter_config.json", "adapter_model.safetensors"):
        src, dst = root / chosen / "adapter" / filename, target / filename
        if dst.exists() and file_sha(dst) != file_sha(src):
            raise FileExistsError(dst)
        if not dst.exists():
            shutil.copyfile(src, dst)
        if file_sha(dst) != file_sha(src):
            raise IOError(dst)
    write_json(file, decision)
    return decision


def pack(rows):
    items = {}
    for r in rows:
        data = {k: r[k] for k in ("dataset", "video_id", "subject", "recording", "task", "target_rep",
                                   "question_id", "sampled_frame_indices", "frames_sha256", "prompt_sha256",
                                   "duration_sec", "expected")}
        item = items.setdefault(r["question_id"], dict(data, responses={}))
        if any(item[k] != value for k, value in data.items()):
            raise ValueError("Mismatch across methods")
        if r["method"] in item["responses"]:
            raise ValueError("Repeated response")
        item["responses"][r["method"]] = {k: r[k] for k in ("raw_text", "inference_ms")}
    return list(items.values())


def score_items(items, methods=METHODS):
    rows = []
    seen = set()
    for q in items:
        if set(q["responses"]) != set(methods) or q["question_id"] in seen:
            raise ValueError("Duplicate question or missing model response")
        seen.add(q["question_id"])
        for name in methods:
            response = q["responses"][name]
            pred, error = parse_task_prediction(response["raw_text"], q["task"], q["duration_sec"])
            scores = score_question(q["task"], q["expected"], pred)
            rows.append(dict(question_id=q["question_id"], video_id=q["video_id"], dataset=q["dataset"],
                             subject=q["subject"], task=q["task"], target_rep=q["target_rep"], method=name,
                             prediction=pred, parse_error=error, expected=q["expected"],
                             inference_ms=response["inference_ms"], **scores))
    return rows


def correct(r):
    if r["task"] == "count":
        return r["count_abs_error"] == 0
    if "interval_iou" in r:
        return r["interval_iou"] >= 0.5
    return r["null_correct"]


def contrasts(rows):
    paired = defaultdict(dict)
    for r in rows:
        if r["dataset"] in PINNED:
            paired[r["question_id"]][r["method"]] = r
    out = {}
    for category in ("count", "interval", "absent"):
        direction = {"fixed": [], "regressed": [], "both_correct": [], "both_wrong": []}
        for qid, methods in paired.items():
            old = methods["old"]
            kind = "count" if old["task"] == "count" else ("interval" if "interval_iou" in old else "absent")
            if kind == category:
                result = {(True, True): "both_correct", (False, True): "fixed",
                          (True, False): "regressed", (False, False): "both_wrong"}
                direction[result[correct(old), correct(methods["new"])]].append(qid)
        out[category] = direction
    return out


def verify(data):
    if data["adapter_hashes"]["new"] != data["selection"]["adapter_sha256"]:
        raise ValueError("The test adapter differs from the validation selection")
    if any(data["test_hashes"].get(ds) != sha for ds, sha in PINNED.items()):
        raise ValueError("Expected the two original frozen test splits")
    if Counter(q["dataset"] for q in data["questions"]) != {"rehab": 27, "cfrep": 36, "bigthree": 10}:
        raise ValueError("Unexpected test size")
    if any(len(q["sampled_frame_indices"]) != 32 or sorted(set(q["sampled_frame_indices"])) != q["sampled_frame_indices"]
           for q in data["questions"]):
        raise ValueError("Need exactly 32 distinct frames")
    rows = score_items(data["questions"])
    stats = summarize_all(rows, METHODS)
    if stats != data["metrics"] or contrasts(rows) != data["paired_changes"]:
        raise ValueError("Recomputed metrics differ from report")
    if "static" in data:
        control = data["static"]
        if control["control"] != "first_frame_repeated":
            raise ValueError("Unexpected control condition")
        normal = {q["question_id"]: q for q in data["questions"] if q["dataset"] in PINNED}
        if set(normal) != {q["question_id"] for q in control["questions"]}:
            raise ValueError("Missing control rows")
        for q in control["questions"]:
            orig = normal[q["question_id"]]
            if q["frames_sha256"] == orig["frames_sha256"] or any(
                    q[k] != orig[k] for k in q if k not in ("responses", "frames_sha256")):
                raise ValueError(f"Unpaired static control {q['question_id']}")
        static_rows = score_items(control["questions"], ("new",))
        if summarize_all(static_rows, ["new"]) != control["metrics"]:
            raise ValueError("Static scores do not match")
    return stats


def export(root, report):
    test = root / "test"
    config = read(test / "config.json")
    decision = read(root / "selected" / "selection.json")
    if config["split"] != "test" or config["limit"] is not None or config["frames"] != 32 or config.get("control"):
        raise ValueError("Expected a complete 32-frame run")
    if config["adapters"]["new"]["sha256"] != decision["adapter_sha256"]:
        raise ValueError("The test run used a different adapter")
    if config["adapters"]["old"]["sha256"] != file_sha(
            Path("outputs/lora_train_rehab24_6_v2_multi/adapter/adapter_model.safetensors")):
        raise ValueError("Old adapter mismatch")
    source = load_rows(test / "predictions.jsonl")
    dataset = read(root / "data" / "dataset_summary.json")
    data = dict(model="Qwen3-VL-4B-Instruct / NF4", frames=32, long_edge=320,
                max_new_tokens=128, do_sample=False, test_hashes=config["files"],
                adapter_hashes={k: v["sha256"] for k, v in config["adapters"].items()},
                train=dataset["train"], selection=decision, metrics=read(test / "summary.json"),
                paired_changes=contrasts(source), questions=pack(source))
    control = root / "static"
    if (control / "summary.json").exists():
        ctrl = read(control / "config.json")
        if (ctrl.get("control") != "first_frame_repeated" or ctrl["files"] != PINNED
                or ctrl["adapters"]["new"] != config["adapters"]["new"]):
            raise ValueError("Different control inputs")
        data["static"] = dict(control=ctrl["control"], metrics=read(control / "summary.json"),
                              questions=pack(load_rows(control / "predictions.jsonl")))
    verify(data)
    report.parent.mkdir(parents=True, exist_ok=True)
    write_json(report, data)


def plot_results(data, output):
    """One column per held-out clip. Distinguish malformed answers from wrong valid answers."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    from matplotlib import pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    verify(data)
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    family = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "SimHei",
                               "PingFang SC", "WenQuanYi Zen Hei") if f in fonts), None)
    if family is None:
        raise RuntimeError("Install a Chinese font (e.g. Noto Sans CJK SC) to render this chart.")
    rows = [r for r in score_items(data["questions"]) if r["dataset"] in PINNED]
    clips = list(dict.fromkeys(r["video_id"] for r in rows))
    if len(clips) != 21:
        raise ValueError("This plot expects the original 21 videos")
    by_key = {}
    for r in rows:
        task = "count" if r["task"] == "count" else ("interval" if "interval_iou" in r else "absent")
        by_key[task, r["method"], r["video_id"]] = r

    fig = plt.figure(figsize=(15.6, 9.2), facecolor="#f8fafc", dpi=120)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1560), ylim=(920, 0))
    ax.axis("off")
    ink, muted = "#102a43", "#486581"
    colors = ["#087e76", "#f7d1aa", "#d9e2ec"]

    def text(x, y, value, size=12, color=ink, bold=False, align="left"):
        ax.text(x, y, value, fontfamily=family, horizontalalignment=align, verticalalignment="center",
                fontsize=size, color=color, weight="bold" if bold else "normal")

    def box(x, y, w, h, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=5",
                                    linewidth=0, facecolor=color))

    text(50, 43, "Qwen3-VL-4B  /  深蹲视频问答", 21, bold=True)
    text(50, 90, "每列为一段视频，同一道题的三种回答共用相同的 32 帧。", 13, muted)
    for i, label in enumerate(["命中", "有效但答错", "格式或区间无效"]):
        x = [973, 1096, 1290][i]
        box(x, 74, 28, 25, colors[i])
        text(x+37, 86, label, 12)
    groups = [("REHAB24-6", 0, 9), ("CFRep 侧面", 9, 4),
              ("CFRep 斜侧面", 13, 4), ("CFRep 正面", 17, 4)]
    xs = []
    for j, (label, first, n) in enumerate(groups):
        start = 282 + 52*first + 15*j
        xs.extend([start+52*i for i in range(n)])
        text(start + (52*n-6)/2, 145, label, 13, bold=True, align="center")
        ax.plot([start, start+52*n-6], [168, 168], color="#a7bbc9", lw=1)
    for x, vid in zip(xs, clips):
        if vid.startswith("PM_"):
            label = vid.split("reps")[-1]
        else:
            label = vid.split("_")[2].upper()
        text(x+23, 192, label, 9.4, muted, align="center")
    text(1458, 170, "答对数", 12, muted, align="center")
    for j, (task, label) in enumerate([("count", "总次数"), ("interval", "目标定位"), ("absent", "无该动作")]):
        y = 217 + 193*j
        text(48, y+73, label, 15, bold=True)
        for i, (m, name) in enumerate(zip(METHODS, ["基座", "旧 LoRA", "新 LoRA"])):
            yc = y + 52*i
            text(161, yc+21, name, 13, bold=(m=="new"))
            hits = 0
            for x, clip in zip(xs, clips):
                row = by_key[task, m, clip]
                ok = correct(row)
                state = 0 if ok else (1 if row["valid"] else 2)
                box(x, yc, 46, 42, colors[state])
                hits += int(ok)
                if task == "interval" and row["valid"] and row["prediction"]["interval"] is None:
                    text(x+23, yc+21, "null", 10, "#88451d", align="center")
            text(1458, yc+21, f"{hits} / 21", 14, bold=(m=="new"), align="center")
        ax.plot([48, 1512], [y+168, y+168], color="#d9e2ec", lw=1)
    text(50, 820, "REHAB24-6 前 5 列为 PM_113，后 4 列为 PM_126。列名为原片动作编号范围。CFRep 列名为练习者编号。", 12, muted)
    text(50, 865, "目标定位按 tIoU ≥ 0.5 判定。定位行的 null 表示动作存在但模型回答不存在。无该动作行要求目标不存在时返回 null。", 12, muted)
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    args = parse_args()
    if args.action == "select":
        result = select(args.root)
        print("selected", result["selected"], result["adapter_sha256"])
        return
    if args.action == "export":
        export(args.root, args.report)
    if args.action == "plot":
        plot_results(read(args.report), args.plot)
        return
    data = read(args.report)
    scores = verify(data)
    if "static" in data:
        scores["static"] = data["static"]["metrics"]["primary"]
    for name, values in scores.items():
        for method, m in values.items():
            total = m["count_correct"] + m["interval_hits"] + m["null_correct"]
            print(name, method, f"correct={total}/{m['n_questions']}", "valid", m["n_valid"],
                  "counts", m["count_correct"], "hits", m["interval_hits"], "absent", m["null_correct"],
                  "false_null", m["false_null"], "count_mae", m["count_mae"])


if __name__ == "__main__":
    main()
