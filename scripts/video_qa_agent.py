import argparse
from pathlib import Path
import cv2 as cv
from scripts.smoke_lora_step import load_quantized_base
from transformers import AutoProcessor
import torch
import json
from scripts.evaluate_clip_completion import verify_clip
import re




SYSTEM_PROMPT = (
    "你是深蹲视频助手。用户同时问完成次数和第 k 次的起止时间时，必须先调用 summarize_repetitions(k)，"
    "这个工具一次返回 count 和 interval。根据工具结果回答，用户要求的 third_rep 取工具结果的 interval。"
    "只问次数用 count_repetitions，只问第 k 次区间用 locate_repetition。"
    "用户要求复核时先定位再核验。每轮最多调用一个工具。取得所需结果后，按用户要求回答。"
)

AUDIO_PROMPT = """你是深蹲视频助手。每轮只调用一个工具。
用户问视频里说了什么、教练的口令或语音内容时，先直接输出以下工具调用，不询问时间范围，不请求确认：
<tool_call>
{"name":"read_audio_segments","arguments":{}}
</tool_call>
如果 status 为 no_audio，回答视频没有音轨，无法判断说了什么。若无语音或缺少证据，说明缺失，不猜内容。
口令时间只从字幕中按时间排序的匹配文本取 start_sec。
如果还问第 k 次站直，第二步必须调用 locate_repetition(k)，只用它的 end_sec 作为站直时间。动作 start_sec 是下蹲开始，严禁当作口令。拿到两个工具的结果后报告口令起点、站直时间和两者之差。
只问动作时按以下规则回答。"""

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

audio_spec = {
    "type": "function",
    "function": {
        "name": "read_audio_segments",
        "description": "按原视频时间查询语音字幕和口令。省略两个时间返回全部，指定窗口时同时传入起止秒数。",
        "parameters": {
            "type": "object",
            "properties": {"start_sec": {"type": "number"}, "end_sec": {"type": "number"}},
            "required": [],
        },
    },
}

TOOLS = [summary_spec,count_spec, locate_spec, verify_spec,audio_spec]



def parse_args():

    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--repetitions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--question", type=str, required=True)
    parser.add_argument("--audio-transcript", type=Path, default=None)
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


def is_stand_cue(text):
    normalized = "".join(text.split()).replace("現", "现")
    return "现在起身" in normalized



def read_audio_segments(transcript, start_sec=None, end_sec=None):

    if start_sec is None and end_sec is None:
        return {"status": transcript["status"], "segments": transcript["segments"]}

    if type(start_sec) not in (int, float) or type(end_sec) not in (int, float):
        raise ValueError("请同时提供数字类型的起止时间")
    if not 0 <= start_sec < end_sec <= transcript["duration_sec"]:
        raise ValueError("字幕查询时间范围有误")

    matching = []
    for row in transcript["segments"]:
        if row["start_sec"] < end_sec and start_sec < row["end_sec"]:
            matching.append(row)

    result = {
        "status": transcript["status"],
        "segments": matching,
    }

    return result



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
    prompt = SYSTEM_PROMPT
    if "read_audio_segments" in handlers:
        prompt = AUDIO_PROMPT + SYSTEM_PROMPT

    trace = []
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": question},
    ]
    max_tool_calls = 3

    tools = [spec for spec in TOOLS if spec["function"]["name"] in handlers]

    numbers = re.findall(r"第\s*(\d+)\s*次", question)
    joint = "口令" in question and "站直" in question and len(set(numbers)) == 1
    target_k = int(numbers[0]) if joint else None
    retried = False

    for _ in range(max_tool_calls + 2):
        raw = generate_turn(messages, tools, processor, model)
        match = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", raw, flags=re.S)
        if match is None:
            if not joint:
                return raw, trace, retried
            audio = [h["result"] for h in trace if h["name"] == "read_audio_segments"]
            pose = [h["result"] for h in trace if h["name"] == "locate_repetition"
                    and h["arguments"].get("k") == target_k]
            full = [h["result"] for h in trace
                    if h["name"] == "read_audio_segments" and not h["arguments"]]
            segments = full[-1].get("segments", []) if full else []
            cues = [s for s in segments if is_stand_cue(s["text"])]
            has_audio = target_k > 0 and len(cues) >= target_k
            has_pose = bool(pose and pose[-1].get("found"))

            if has_audio and has_pose:
                return raw, trace, retried

            if "read_audio_segments" not in handlers:
                return "未提供字幕。", trace, retried

            if audio and audio[-1].get("status") in ("no_audio", "no_speech"):
                return "没有可用语音。", trace, retried

            if pose and pose[-1].get("found") is False:
                return f"找不到第 {target_k} 次动作。", trace, retried

            if full and full[-1].get("status") == "ok" and not has_audio:
                return f"未找到第 {target_k} 次口令。", trace, retried

            if retried or len(trace) >= max_tool_calls:
                return "证据不足，无法计算时间差。", trace, retried

            hint = "请先调用 read_audio_segments，参数为 {}。" if not has_audio else f"请调用 locate_repetition，k={target_k}。"
            messages.append({"role": "user", "content": hint + "请依据两种工具的结果回答。"})
            retried = True
            continue

        if len(trace) >= max_tool_calls:
            return "工具调用达到上限。", trace, retried

        call = json.loads(match.group(1))
        name, arguments = call["name"], call["arguments"]
        if name not in handlers or not isinstance(arguments, dict):
            raise ValueError("无效的工具调用")
        try:
            result = handlers[name](**arguments)
        except (ValueError, TypeError) as exc:
            if name != "read_audio_segments":
                raise
            result = {"error": str(exc), "hint": "查全片请传空参数 {}，不要猜视频时长。"}

        if name == "read_audio_segments" and result.get("segments"):
            result["note"] = "以上都是语音时间，end_sec 仅表示说完。涉及站直时间必须再调用 locate_repetition 读取动作记录。"

        trace.append({"name": name, "arguments": arguments, "result": result})

        messages.append({
            "role": "assistant", "content": "",
            "tool_calls": [{"type": "function", "function": call}],
        })
        messages.append({"role": "tool", "content": json.dumps(result, ensure_ascii=False)})


    return "生成轮次达到上限。", trace, retried


def build_handlers(video_path, repetitions, transcript, processor, model):
    handlers = {
        "count_repetitions": lambda: count_repetitions(repetitions),
        "locate_repetition": lambda k: locate_repetition(repetitions, k),
        "verify_segment": lambda start_sec, end_sec: verify_segment(
            video_path, start_sec, end_sec, processor, model
        ),
        "summarize_repetitions": lambda k: summarize_repetitions(repetitions, k),
    }

    if transcript is not None:
        handlers["read_audio_segments"] = lambda **kwargs: read_audio_segments(transcript, **kwargs)

    return handlers



def main():
    args = parse_args()
    output_dir = args.output

    with args.repetitions.open("r", encoding="utf-8") as file:
        repetitions = json.load(file)["repetitions"]

    transcript = None
    if args.audio_transcript is not None:
        transcript = json.loads(args.audio_transcript.read_text(encoding="utf-8"))
        if Path(transcript["video"]).resolve() != args.video.resolve():
            raise ValueError("转写文件与输入视频不匹配")

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = load_quantized_base(args.model)
    model.eval()

    handlers = build_handlers(args.video, repetitions, transcript, processor, model)
    answer, trace, retried = run_agent(args.question, handlers, processor, model)

    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"question": args.question, "answer": answer, "trace": trace ,"retried": retried}
    (output_dir / "result.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )



if __name__ == "__main__":
    main()