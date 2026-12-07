import argparse
from pathlib import Path
import json
import numpy as np
import cv2 as cv
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training





def parse_args():

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--model", type=Path, default=Path("models/qwen3-vl-4b-instruct"))
    parser.add_argument("--output", type=Path, default=Path("outputs/lora_smoke"))
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    return args




def read_frames(video_path, num_frames=8):

    cap = cv.VideoCapture(str(video_path))

    total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    frames_indices = np.linspace(0, total_frames - 1, min(num_frames, total_frames), dtype=int).tolist()
    fps = cap.get(cv.CAP_PROP_FPS)

    rgb_frames = []

    for frame_index in frames_indices:

        cap.set(cv.CAP_PROP_POS_FRAMES, frame_index)

        if cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"第 {frame_index} 帧读取失败")
        else:
            raise ValueError("读取失败")

        height, width = frame.shape[:2]
        scale = 320 / max(width, height)

        new_width = round(width * scale)
        new_height = round(height * scale)

        frame = cv.resize(
            frame, (new_width, new_height), interpolation=cv.INTER_AREA
        )

        rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

        rgb_frames.append(rgb_frame)

    video = np.stack(rgb_frames)

    metadata = {
        "total_num_frames" :total_frames,
        "fps": fps,
        "frames_indices": frames_indices,

    }

    return video, metadata




def encode_messages(processor, messages, video, metadata, add_prompt) :

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_prompt)
    video_info = {**metadata, "frames_indices": metadata["frames_indices"].copy()}
    return processor(text=[text], videos=[video], video_metadata=[video_info],
                     do_sample_frames=False, return_tensors="pt")




def load_quantized_base(model_path):

    quant_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                      bnb_4bit_compute_dtype=torch.bfloat16)

    base = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, local_files_only=True, quantization_config=quant_config,
        device_map={"": 0}, dtype=torch.bfloat16,
    )

    return base




def build_lora_model(model_path):

    base = load_quantized_base(model_path)

    base = prepare_model_for_kbit_training(base)
    config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                        task_type="CAUSAL_LM")
    model = get_peft_model(base, config)

    return model



def load_rows(path):

    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_sample(path, sample_index):
    return load_rows(path)[sample_index]



def build_training_inputs(processor, record):

    messages = record["messages"]
    video_path = messages[0]["content"][0]["video"]
    video, metadata = read_frames(video_path)

    prompt = encode_messages(processor, messages[:-1], video, metadata, add_prompt=True)

    full = encode_messages(processor, messages, video, metadata, add_prompt=False)

    prompt_len = prompt["input_ids"].shape[1]
    assert torch.equal(prompt["input_ids"], full["input_ids"][:, :prompt_len])
    labels = full["input_ids"].clone()
    labels[:, :prompt_len] = -100
    full["labels"] = labels

    ans_text = processor.tokenizer.decode(labels[labels != -100], skip_special_tokens=True)

    decoded_answer = json.loads(ans_text)
    expected_answer = json.loads(messages[-1]["content"][0]["text"])
    assert decoded_answer == expected_answer, f"答案不一致：{decoded_answer}，预期 {expected_answer}"
    print("答案核对通过", decoded_answer)
    print(record["video_id"])
    print("完整输入形状", full["input_ids"].shape)
    print("视频网格", full["video_grid_thw"])
    print(len(labels[labels != -100]))

    return full






def main():

    args = parse_args()

    data_path = args.data
    output_dir = args.output

    record = load_rows(data_path)[args.sample_index]

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)

    full = build_training_inputs(processor, record)

    if args.prepare_only:
        return

    model = build_lora_model(args.model)
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)
    optimizer.zero_grad()
    loss = model(**full.to(model.device), use_cache=False).loss
    assert torch.isfinite(loss).item()
    loss.backward()
    grads = [p.grad for p in trainable if p.grad is not None]
    assert grads and all(torch.isfinite(grad).all().item() for grad in grads)
    assert any(grad.abs().max().item() > 0 for grad in grads)
    optimizer.step()
    model.save_pretrained(args.output)



if __name__ == "__main__" :

    main()
