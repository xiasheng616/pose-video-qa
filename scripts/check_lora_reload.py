import argparse
from pathlib import Path
from scripts.smoke_lora_step import load_quantized_base, read_sample, read_frames, encode_messages
import json
from transformers import AutoProcessor
import torch
from peft import PeftModel





def parse_args():

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("models/qwen3-vl-4b-instruct"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-index", type=int, default=0)
    args = parser.parse_args()

    return args


def predict(model, processor, inputs):
    with torch.inference_mode():
        result = model.generate(**inputs, max_new_tokens=128, do_sample=False,
                                return_dict_in_generate=True, output_logits=True)
    answer_ids = result.sequences[:, inputs["input_ids"].shape[1]:]
    text = processor.batch_decode(answer_ids, skip_special_tokens=True)[0]
    return text, result.logits[0].float().cpu()


def main():

    args = parse_args()
    output_dir = args.output
    data_path = args.data

    record = read_sample(data_path, args.sample_index)
    messages = record["messages"]
    video_path = messages[0]["content"][0]["video"]

    video, metadata =read_frames(video_path)


    model = PeftModel.from_pretrained(load_quantized_base(args.model), args.adapter, is_trainable=False)
    model.eval()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    inputs = encode_messages(processor, messages[:-1], video, metadata, add_prompt=True).to(model.device)

    with model.disable_adapter():
        base_raw, base_logits = predict(model, processor, inputs)
    lora_raw, lora_logits = predict(model, processor, inputs)
    diff = (lora_logits - base_logits).abs().max().item()

    result = {
        "video_id": record["video_id"],
        "expected": json.loads(messages[-1]["content"][0]["text"]),
        "base_raw": base_raw,
        "lora_raw": lora_raw,
        "first_token_logit_max_abs_diff":diff
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output / "result.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")











if __name__ == "__main__":
    main()
