#!/usr/bin/env python3
"""Offline voice prompts played through the Mini Pi+ USB speaker."""

import subprocess
import time
from pathlib import Path
from typing import Optional


class VoicePrompts:
    def __init__(
        self,
        audio_dir: Optional[str] = None,
        device: str = "plughw:CARD=Device,DEV=0",
        enabled: bool = True,
    ):
        self.audio_dir = Path(audio_dir or Path(__file__).resolve().parent / "audio")
        self.device = device
        self.enabled = enabled
        self._last_prompt = ""
        self._last_played_at = 0.0

    def play(self, prompt: str, min_repeat_interval_s: float = 2.0) -> bool:
        if not self.enabled:
            return True
        now = time.monotonic()
        if prompt == self._last_prompt and now - self._last_played_at < min_repeat_interval_s:
            return True
        path = self.audio_dir / (prompt + ".wav")
        if not path.is_file():
            print("VOICE_MISSING {}".format(path), flush=True)
            return False

        result = None
        for attempt in range(12):
            result = subprocess.run(
                ["aplay", "-q", "-D", self.device, str(path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            if result.returncode == 0:
                self._last_prompt = prompt
                self._last_played_at = time.monotonic()
                return True
            detail = result.stderr.lower()
            if "busy" not in detail and "资源忙" not in result.stderr:
                break
            if attempt < 11:
                time.sleep(0.15)
        error = result.stderr.strip() if result is not None else "aplay did not start"
        print("VOICE_FAILED {}: {}".format(prompt, error), flush=True)
        return False
