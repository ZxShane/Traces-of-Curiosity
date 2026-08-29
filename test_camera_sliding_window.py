import unittest
from unittest.mock import patch

from voice_vision_chat.app import LatestCameraFrame, apply_tts_gain, sanitize_tts_text


class Message:
    def __init__(self, data: bytes):
        self.data = data


class CameraSlidingWindowTests(unittest.TestCase):
    def test_samples_at_configured_rate_and_evicts_old_frames(self):
        camera = LatestCameraFrame(
            "/camera", max_age_seconds=2.0, window_seconds=5.0, sample_fps=2.0
        )
        for index in range(81):
            stamp = index * 0.1
            with patch("voice_vision_chat.app.time.monotonic", return_value=stamp):
                camera._on_frame(Message(str(index).encode("ascii")))

        frames = list(camera._frames)
        self.assertGreaterEqual(len(frames), 9)
        self.assertLessEqual(len(frames), 12)
        self.assertGreaterEqual(frames[0][0], 3.0)
        self.assertEqual(camera._jpeg, b"80")

    def test_known_english_brand_has_chinese_tts_pronunciation(self):
        self.assertEqual(sanitize_tts_text("SheNicest 黑客松"), "希奈斯特 黑客松")

    def test_tts_gain_boosts_quiet_audio_without_clipping(self):
        import numpy as np

        quiet = np.asarray([-0.1, 0.0, 0.1], dtype="float32")
        boosted = apply_tts_gain(quiet, 12.0, 0.95)
        self.assertGreater(float(boosted[-1]), 0.39)
        loud = apply_tts_gain(np.asarray([-0.8, 0.8], dtype="float32"), 12.0, 0.95)
        self.assertLessEqual(float(np.max(np.abs(loud))), 0.950001)


if __name__ == "__main__":
    unittest.main()
