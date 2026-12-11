import argparse
from pathlib import Path
import time
import cv2 as cv
from scripts.build_sft_dataset import load_cases,build_example
from scripts.smoke_lora_step import read_frames,encode_messages,load_quantized_base
from transformers import AutoProcessor
from peft import PeftModel
import torch
from scripts.evaluate_video_qa import score_video,summarize
from scripts.qwen_video_baseline import parse_prediction
import json
from scripts.evaluate_clip_completion import verify_clip
import re




SYSTEM_PROMPT = (
    "你是深蹲视频助手。用户同时问完成次数和第 k 次的起止时间时，必须先调用 summarize_repetitions(k)，"
    "这个工具一次返回 count 和 interval。根据工具结果回答，用户要求的 third_rep 取工具结果的 interval。"
    "只问次数用 count_repetitions，只问第 k 次区间用 locate_repetition。"
    "用户要求复核时先定位再核验。每轮最多调用一个工具。取得所需结果后，按用户要求回答。"
)


VERIFY_QUESTION = (
    "这段视频内是否完成了至少一次完整深蹲？"
    "完整的一次要求片段内先看到人直立站好，再蹲低，最后重新站直。"
    "片段一开始已经蹲下，或者片段结束时还没重新站直，都不算一次完整动作。"
    "只输出一个 JSON 对象，字段 completed 的值为 true 或 false。"
)

locate_spec = {
    "type": "function",
    "function": {
        "name": "locate_repetition",
        "description": "查询第 k 次深蹲的起止时间",
        "parameters": {
            "type": "object",
            "properties": {"k": {"type": "integer", "minimum": 1}},
            "required": ["k"],
        },
    },
}

summary_spec = {
    "type": "function",
    "function": {
        "name": "summarize_repetitions",
        "description": "同时查询动作总次数和指定第 k 次的起止时间。用户同时问计数和定位时使用。",
        "parameters": {
            "type": "object",
            "properties": {"k": {"type": "integer", "minimum": 1}},
            "required": ["k"],
        },
    },
}

count_spec = {
    "type": "function",
    "function": {
        "name": "count_repetitions",
        "description": "查询深蹲的次数",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
}

verify_spec = {
    "type": "function",
    "function": {
        "name": "verify_segment",
        "description": "复核第 k 次深蹲",
        "parameters": {
            "type": "object",
            "properties": {"start_sec": {"type": "number"}, "end_sec": {"type": "number"}},
            "required": ["start_sec", "end_sec"],
        },
    },
}

TOOLS = [summary_spec,count_spec, locate_spec, verify_spec]



def parse_args():

    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--repetitions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--question", type=str, required=True)
    parser.add_argument("--model", type=Path, default=Path("models/qwen3-vl-4b-instruct"))
    return parser.parse_args()



def count_repetitions(repetitions) :
    return {"count": len(repetitions)}



def locate_repetition(repetitions, k):
    if type(k) is not int or k < 1:
        raise ValueError("k 必须是正整数")
    if k > len(repetitions):
        return {"found": False}
    rep = repetitions[k - 1]
    return {"found": True, "start_sec": rep["start_sec"], "end_sec": rep["end_sec"]}


def summarize_repetitions(repetitions, k):

    count = count_repetitions(repetitions)["count"]
    rep = locate_repetition(repetitions, k)
    interval = [rep["start_sec"], rep["end_sec"]] if rep["found"] else None
    return {"count": count, "interval": interval}




def verify_segment(video_path, start_sec, end_sec, processor, model):

    if type(start_sec) not in (int, float) or type(end_sec) not in (int, float):
        raise ValueError("起止时间必须是数字")
    cap = cv.VideoCapture(str(video_path))
    try:
        fps = cap.get(cv.CAP_PROP_FPS)
        total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not fps > 0 or total_frames <= 0:
            raise ValueError(f"无法读取视频时长：{video_path}")
    finally:
        cap.release()
    if not 0 <= start_sec < end_sec <= total_frames / fps:
        raise ValueError("起止时间超出视频范围或顺序有误")

    clip = {"video": str(video_path), "start_sec": start_sec, "end_sec": end_sec}
    return verify_clip(clip, VERIFY_QUESTION, processor, model, frame_limit=32)


def generate_turn(messages, tools, processor, model):
    text = processor.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[text], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        tokens = model.generate(**inputs, max_new_tokens=120, do_sample=False)

    return processor.batch_decode(
        tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
    )[0]



def run_agent(question, handlers, processor, model):
    trace = []
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    max_tool_calls = 3
    for _ in range(max_tool_calls + 1):
        raw = generate_turn(messages, TOOLS, processor, model)
        match = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", raw, flags=re.S)
        if match is None:
            return raw, trace
        if len(trace) >= max_tool_calls:
            return "工具调用达到上限。", trace

        call = json.loads(match.group(1))
        name, arguments = call["name"], call["arguments"]
        if name not in handlers or not isinstance(arguments, dict):
            raise ValueError("无效的工具调用")
        result = handlers[name](**arguments)
        trace.append({"name": name, "arguments": arguments, "result": result})

        messages.append({
            "role": "assistant", "content": "",
            "tool_calls": [{"type": "function", "function": call}],
        })
        messages.append({"role": "tool", "content": json.dumps(result, ensure_ascii=False)})




def main():
    args = parse_args()
    output_dir = args.output

    with args.repetitions.open("r", encoding="utf-8") as file:
        repetitions = json.load(file)["repetitions"]

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = load_quantized_base(args.model)
    model.eval()

    handlers = {
        "count_repetitions": lambda: count_repetitions(repetitions),
        "locate_repetition": lambda k: locate_repetition(repetitions, k),
        "verify_segment": lambda start_sec, end_sec: verify_segment(
            args.video, start_sec, end_sec, processor, model
        ),
        "summarize_repetitions": lambda k: summarize_repetitions(repetitions, k),
    }

    answer, trace = run_agent(args.question, handlers, processor, model)

    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"question": args.question, "answer": answer, "trace": trace}
    (output_dir / "result.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )



if __name__ == "__main__":
    main()