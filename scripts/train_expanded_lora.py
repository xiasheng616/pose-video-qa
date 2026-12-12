"""Single-GPU QLoRA. Only answer tokens receive loss. Keep validation and test separate."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import time

import cv2 as cv
import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoProcessor

from scripts.build_expanded_qa import file_sha, write_json
from scripts.smoke_lora_step import encode_messages, load_quantized_base, load_rows


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("models/qwen3-vl-4b-instruct"))
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--start-adapter", type=Path)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--frames", type=int, default=32)
    p.add_argument("--train-long-edge", type=int, default=320,
                   help="Training-only resolution cap, preserving aspect ratio. Validation stays at 320.")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--cache", type=Path, default=Path("outputs/qlora_v3/cache"))
    args = p.parse_args()
    if min(args.epochs, args.accum, args.frames, args.lr) <= 0 or not 128 <= args.train_long_edge <= 320 or (args.limit is not None and args.limit < 1):
        p.error("Expected positive settings")
    return args


def cached_frames(path, frames, cache):
    """Same indices, pixels and resize as read_frames, sequential decode with a disk cache."""
    path = Path(path)
    key = file_sha(path)
    dst = cache / f"{key}_{frames}.npz"
    if dst.exists():
        with np.load(dst, allow_pickle=False) as d:
            return d["rgb"], {"total_num_frames": int(d["n"]), "fps": float(d["fps"]),
                              "frames_indices": d["indices"].tolist()}
    cap = cv.VideoCapture(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 2])
    n, fps = int(cap.get(cv.CAP_PROP_FRAME_COUNT)), cap.get(cv.CAP_PROP_FPS)
    if not cap.isOpened() or n < frames or fps <= 0:
        cap.release()
        raise IOError(str(path))
    indices = np.linspace(0, n - 1, frames, dtype=int).tolist()
    rgb = []
    try:
        for i in range(n):
            if not cap.grab():
                raise IOError(f"Decode failure {path} frame {i}")
            if i == indices[len(rgb)]:
                ok, img = cap.retrieve()
                if not ok:
                    raise IOError(f"Decode failure {path} frame {i}")
                h, w = img.shape[:2]
                scale = 320 / max(h, w)
                frame = cv.resize(img, (round(w * scale), round(h * scale)), interpolation=cv.INTER_AREA)
                rgb.append(cv.cvtColor(frame, cv.COLOR_BGR2RGB))
    finally:
        cap.release()
    rgb = np.stack(rgb)
    temp = dst.with_suffix(".partial.npz")
    np.savez(temp, rgb=rgb, n=n, fps=fps, indices=indices)
    temp.replace(dst)
    return rgb, dict(total_num_frames=n, fps=fps, frames_indices=indices)


def encode_train(processor, record, args, training=False):
    messages = record["messages"]
    path = messages[0]["content"][0]["video"]
    video, meta = cached_frames(path, args.frames, args.cache)
    if training and args.train_long_edge < 320:
        h, w = video.shape[1:3]
        scale = args.train_long_edge / max(w, h)
        shape = (round(w * scale), round(h * scale))
        video = np.stack([cv.resize(frame, shape, interpolation=cv.INTER_AREA) for frame in video])
    prompt = encode_messages(processor, messages[:-1], video, meta, True)
    full = encode_messages(processor, messages, video, meta, False)
    start = prompt["input_ids"].shape[1]
    if not torch.equal(full["input_ids"][:, :start], prompt["input_ids"]):
        raise ValueError("Prompt boundary mismatch")
    answer = full["input_ids"][0, start:]
    if json.loads(processor.tokenizer.decode(answer, skip_special_tokens=True)) != json.loads(
            messages[-1]["content"][0]["text"]):
        raise ValueError(f"Answer mismatch {record['question_id']}")
    return full, len(answer)


def answer_loss(model, processor, row, args):
    inputs, size = encode_train(processor, row, args, training=model.training)
    inputs = inputs.to(model.device)
    # Position i predicts token i+1. Only project the final prompt position and answer.
    scores = model(**inputs, logits_to_keep=size + 1, use_cache=False).logits[0, :-1]
    targets = inputs["input_ids"][0, -size:]
    loss = torch.nn.functional.cross_entropy(scores.float(), targets)
    if not torch.isfinite(loss).item():
        raise FloatingPointError(row["question_id"])
    return loss


@torch.no_grad()
def validate(model, processor, val, args):
    model.eval()
    losses = [answer_loss(model, processor, r, args).item() for r in val]
    return sum(losses) / len(losses)


def init_model(args):
    base = load_quantized_base(args.model)
    base.requires_grad_(False)
    # Keep frozen non-quantized layers at BF16 and train the LoRA matrices at FP32.
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.start_adapter:
        return PeftModel.from_pretrained(base, args.start_adapter, is_trainable=True)
    return get_peft_model(base, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                                         task_type="CAUSAL_LM"))


def main():
    args = parse_args()
    cv.setNumThreads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    args.cache.mkdir(parents=True, exist_ok=True)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "resume.pt"
    if not args.resume and any((out / key).exists() for key in ("resume.pt", "training_summary.json", "progress.jsonl")):
        raise FileExistsError("Existing training run. Choose another --output or resume an interrupted run.")
    if args.resume and (not ckpt.exists() or (out / "training_summary.json").exists()):
        raise FileNotFoundError("Need unfinished run and its resume.pt")
    train = load_rows(args.train)[:args.limit]
    val = load_rows(args.validation)[:args.limit]
    if not train or not val or {r["source_video"] for r in train} & {r["source_video"] for r in val}:
        raise ValueError("Invalid or overlapping training and validation sets")
    params = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "resume"}
    params.update(train_sha256=file_sha(args.train), validation_sha256=file_sha(args.validation))
    if args.start_adapter:
        params["start_sha256"] = file_sha(args.start_adapter / "adapter_model.safetensors")
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = init_model(args)
    weights = {k: v for k, v in model.named_parameters() if v.requires_grad}
    if not weights or any("lora_" not in name for name in weights):
        raise ValueError("Unexpected trainable weights")
    optimizer = torch.optim.AdamW(weights.values(), lr=args.lr)
    batches = math.ceil(len(train) / args.accum)
    steps = batches * args.epochs
    warmup = max(1, round(steps * .05))
    print(f"Training {len(train)} QA x {args.epochs}, validation {len(val)}, {steps} updates", flush=True)
    model.print_trainable_parameters()
    state = {"config": params, "epoch": 0, "batch": 0, "loss_sum": 0.0, "elapsed": 0.0, "history": []}
    if args.resume:
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        state = saved["state"]
        state["config"].setdefault("train_long_edge", 320)
        if params != state["config"]:
            raise ValueError("Changed run configuration")
        with torch.no_grad():
            for key, tensor in weights.items():
                tensor.copy_(saved["weights"][key])
        optimizer.load_state_dict(saved["optimizer"])
        del saved
    else:
        write_json(out / "config.json", params)
    elapsed = state["elapsed"]

    def save_progress():
        state["elapsed"] = elapsed + time.monotonic() - started
        temp = ckpt.with_suffix(".tmp")
        torch.save({"state": state, "optimizer": optimizer.state_dict(),
                    "weights": {k: p.detach().cpu() for k, p in weights.items()}}, temp)
        temp.replace(ckpt)

    def log(record):
        record["elapsed_sec"] = round(elapsed + time.monotonic() - started, 2)
        record["peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 2)
        print(json.dumps(record), flush=True)
        with (out / "progress.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

    for ep in range(state["epoch"], args.epochs):
        order = train.copy()
        random.Random(args.seed + ep).shuffle(order)
        model.train()
        for i in range(state["batch"], batches):
            batch = order[i*args.accum:(i+1)*args.accum]
            step = ep*batches+i+1
            factor = min(1, step / warmup) * (.18 + .82 * .5 * (1 + math.cos(
                math.pi * max(0, step-warmup) / max(1, steps-warmup))))
            for group in optimizer.param_groups:
                group["lr"] = args.lr * factor
            optimizer.zero_grad(set_to_none=True)
            for row in batch:
                loss = answer_loss(model, processor, row, args)
                state["loss_sum"] += loss.item()
                (loss / len(batch)).backward()
                del loss
            norm = torch.nn.utils.clip_grad_norm_(weights.values(), 1., error_if_nonfinite=True).item()
            if step == 1 and norm == 0:
                raise ValueError("No adapter gradient")
            optimizer.step()
            state["batch"] = i + 1
            if step == 1 or step % 5 == 0 or i+1 == batches:
                log(dict(step=step, steps=steps, epoch=ep+1, batch=i+1,
                         train_loss=state["loss_sum"]/min((i+1)*args.accum, len(train)),
                         lr=args.lr * factor, grad_norm=norm))
            if step == 1 or step % 20 == 0 or i+1 == batches:
                save_progress()
        target = out / ("adapter" if ep+1 == args.epochs else f"epoch_{ep+1}")
        model.save_pretrained(target)
        val_loss = validate(model, processor, val, args)
        metrics = dict(epoch=ep+1, train_loss=state["loss_sum"]/len(train), validation_loss=val_loss,
                       adapter_sha256=file_sha(target / "adapter_model.safetensors"))
        log(metrics)
        state["history"].append(metrics)
        state.update(epoch=ep+1, batch=0, loss_sum=0.)
        save_progress()
    summary = dict(config=params, history=state["history"], steps=steps, train_questions=len(train),
                   validation_questions=len(val), training_sources=dict(Counter(
                       r.get("dataset", "unspecified") for r in train)),
                   elapsed_sec=state["elapsed"], trainable=sum(p.numel() for p in weights.values()),
                   gpu=torch.cuda.get_device_name(), peak_memory_mib=torch.cuda.max_memory_allocated()/2**20)
    write_json(out / "training_summary.json", summary)


if __name__ == "__main__":
    main()
