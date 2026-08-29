#!/usr/bin/env python3
"""Camera -> local VLM -> TTS smoke test with speaker playback by default."""

import argparse
import json
import time
import wave
from pathlib import Path

from app import LatestCameraFrame, REPLY_WAV, VoiceChatEngine


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", default="请用一句简短的中文描述你现在看到的画面。")
    parser.add_argument("--frame-timeout", type=float, default=12.0)
    parser.add_argument("--asr-wav", default="")
    parser.add_argument("--no-play", action="store_true", help="只生成 TTS 文件，不通过扬声器播放")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    events = []
    engine = VoiceChatEngine(lambda kind, value: events.append((kind, value)))
    vision = dict(engine.config_snapshot().get("vision", {}))
    camera = LatestCameraFrame(
        topic=str(vision.get("frame_topic", "/xiaopai/camera/color/compressed")),
        max_age_seconds=float(vision.get("max_frame_age_seconds", 2.0)),
    )
    started = time.monotonic()
    camera.start()
    try:
        deadline = time.monotonic() + args.frame_timeout
        while True:
            try:
                jpeg, frame_age = camera.snapshot()
                break
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)

        engine.preload_local_models()
        asr_text = ""
        if args.asr_wav:
            asr_text = engine._asr(Path(args.asr_wav).expanduser())
        spoken_segments = []
        reply, first_token = engine._llm_stream(
            args.question, jpeg, lambda segment: spoken_segments.append(segment) or True
        )
        engine._tts(reply)
        with wave.open(str(REPLY_WAV), "rb") as wav_file:
            duration = wav_file.getnframes() / float(wav_file.getframerate())
            sample_rate = wav_file.getframerate()
        played = False if args.no_play else engine._play_wav(REPLY_WAV, "正在播放视觉回答…")
        print(json.dumps({
            "ok": True,
            "topic": camera.topic,
            "frame_bytes": len(jpeg),
            "frame_age_seconds": round(frame_age, 3),
            "question": args.question,
            "reply": reply,
            "first_token_seconds": round(first_token, 3),
            "tts_wav": str(REPLY_WAV),
            "tts_duration_seconds": round(duration, 3),
            "tts_sample_rate": sample_rate,
            "tts_played": played,
            "asr_text": asr_text,
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }, ensure_ascii=False, indent=2))
        return 0
    finally:
        camera.stop()


if __name__ == "__main__":
    raise SystemExit(main())
