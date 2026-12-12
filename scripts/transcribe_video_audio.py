import argparse
from pathlib import Path
import json
import av
from faster_whisper import WhisperModel, BatchedInferencePipeline
import time



def parse_args():

    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("models/faster-whisper-small"))
    parser.add_argument("--language", type=str, default=None)
    parser.add_argument("--output", type=Path, required=True)


    return parser.parse_args()







def probe_video_audio(video_path):

    with av.open(str(video_path)) as container:
        if not container.streams.video:
            raise ValueError(f"没有视频流：{video_path}")
        video_stream = container.streams.video[0]
        has_audio = bool(container.streams.audio)
        first_video = next(container.decode(video=0), None)

        if video_stream.duration is None or not video_stream.time_base:
            raise ValueError("无法读取视频时长")
        duration_sec = float(video_stream.duration * video_stream.time_base)
        if first_video is None or first_video.time is None:
            raise ValueError("缺少首帧画面或时间戳")
        video_start = first_video.time

    if not has_audio:
        return duration_sec, None

    with av.open(str(video_path)) as container:
        first_audio = next(container.decode(audio=0), None)
        if first_audio is None or first_audio.time is None:
            raise ValueError("缺少首帧音频或时间戳")
        audio_offset_sec = first_audio.time - video_start

    return duration_sec, audio_offset_sec


def align_segment(seg, offset_sec, duration_sec):
    start_sec = max(0.0, float(seg.start) + offset_sec)
    end_sec = min(duration_sec, float(seg.end) + offset_sec)
    text = seg.text.strip()
    if not text or start_sec >= end_sec:
        return None
    return {"start_sec": start_sec, "end_sec": end_sec, "text": text}







def main():

    args = parse_args()
    duration_sec, audio_offset_sec = probe_video_audio(args.video)

    payload = {
        "video": str(args.video),
        "duration_sec": duration_sec,
        "audio_offset_sec": audio_offset_sec,
        "status": "no_audio",
        "language": None,
        "transcription_ms": None,
        "segments": [],
    }
    if audio_offset_sec is not None:

        model = WhisperModel(str(args.model), device="cpu", compute_type="int8", local_files_only=True)
        pipeline = BatchedInferencePipeline(model=model)

        start_time = time.perf_counter()
        segments, info = pipeline.transcribe(
            str(args.video), language=args.language, beam_size=5, vad_filter=True,
            batch_size=5, chunk_length=3,
            vad_parameters={"min_silence_duration_ms": 600, "speech_pad_ms": 150},
        )
        print("转写语言", info.language)

        for seg in segments:
            print(seg.start, seg.end, seg.text)
            row = align_segment(seg, audio_offset_sec, duration_sec)
            if row is not None:
                payload["segments"].append(row)

        payload["transcription_ms"] = (time.perf_counter() - start_time) * 1000
        payload["language"] = info.language
        payload["status"] = "ok" if payload["segments"] else "no_speech"

    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "transcript.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )



if __name__ == "__main__":
    main()

