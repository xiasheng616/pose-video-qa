import argparse
from pathlib import Path
import json
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
import torch
from scripts.smoke_lora_step import load_rows,build_training_inputs,build_lora_model
import random
import math
import time





def parse_args():

    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--model", type=Path, default=Path("models/qwen3-vl-4b-instruct"))
    args = parser.parse_args()

    return args




def train_one_epoch(model, processor, rows, optimizer):
    model.train()

    losses = []

    for record in rows:
        inputs = build_training_inputs(processor, record).to(model.device)
        optimizer.zero_grad(set_to_none=True)
        loss = model(**inputs, use_cache=False).loss
        loss_value = loss.item()  # 张量转 Python 数值，便于打印和保存
        assert math.isfinite(loss_value), record["video_id"]
        loss.backward()
        optimizer.step()
        losses.append(loss_value)

    return losses



def evaluate_loss(model, processor, rows):
    model.eval()

    losses = []

    with torch.no_grad():
        for record in rows:
            inputs = build_training_inputs(processor, record).to(model.device)
            loss_value = model(**inputs, use_cache=False).loss.item()
            assert math.isfinite(loss_value), record["video_id"]
            losses.append(loss_value)

    validation_loss = sum(losses) / len(losses)

    return validation_loss



def main():

    args = parse_args()
    output_dir = args.output

    train_rows = load_rows(args.train)
    val_rows = load_rows(args.validation)
    train_rows = train_rows[:args.limit_train]

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = build_lora_model(args.model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)

    initial_validation_loss = evaluate_loss(model, processor, val_rows)
    history = []

    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train_rows)
        losses = train_one_epoch(model, processor, train_rows, optimizer)

        metrics = {
            "epoch": epoch,
            "steps": len(losses),
            "train_loss": sum(losses) / len(losses),
            "validation_loss": evaluate_loss(model, processor, val_rows),
        }
        history.append(metrics)
        print(metrics, flush=True)


    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir / "adapter")
    summary = {
        "train_samples": len(train_rows),
        "validation_samples": len(val_rows),
        "lr": args.lr,
        "seed": args.seed,
        "initial_validation_loss": initial_validation_loss,
        "history": history,
        "elapsed_sec": time.perf_counter() - started,
        "peak_memory_mib": torch.cuda.max_memory_allocated() / 1024 ** 2,
    }
    summary_path = output_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")




if __name__ == "__main__" :

    main()
