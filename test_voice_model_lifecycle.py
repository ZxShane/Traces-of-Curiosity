import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
VOICE_APP = PROJECT_DIR / "voice_vision_chat" / "app.py"


def load_voice_app():
    spec = importlib.util.spec_from_file_location("voice_vision_chat_app_test", VOICE_APP)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class FakeTts:
    def __init__(self):
        self.generate_calls = []

    def generate(self, **kwargs):
        self.generate_calls.append(kwargs)


class VoiceModelLifecycleTest(unittest.TestCase):
    def test_tts_text_removes_unsupported_symbols(self):
        app = load_voice_app()
        self.assertEqual(app.sanitize_tts_text("你好～😊"), "你好。")

    def test_child_pitch_resamples_without_clipping(self):
        app = load_voice_app()
        source = np.linspace(-0.5, 0.5, 1080, dtype="float32")
        pitched = app.apply_child_pitch(source, 1.08)
        self.assertEqual(len(pitched), 1000)
        self.assertTrue(np.all(np.isfinite(pitched)))
        self.assertLessEqual(float(np.max(np.abs(pitched))), 0.5)

    def test_melo_backend_uses_clear_model_and_single_speaker(self):
        app = load_voice_app()
        files = app.tts_model_files({"backend": "sherpa-onnx-vits-melo-child"})
        self.assertEqual(files["model_dir"].name, "vits-melo-tts-zh_en")
        engine = app.VoiceChatEngine(lambda kind, value: None)
        engine.config["tts"].update({
            "backend": "sherpa-onnx-vits-melo-child", "speaker_id": 0,
        })
        self.assertEqual(engine._tts_speaker_id(), 0)
        engine.config["tts"]["speaker_id"] = 1
        with self.assertRaisesRegex(RuntimeError, "speaker_id 必须为 0"):
            engine._tts_speaker_id()

    def test_current_question_is_after_retrieved_memory_and_marked_unique(self):
        app = load_voice_app()
        content = app.vision_user_content(
            "你可以看到我的脸吗", [b"jpeg"] * 6,
            "相关情景：上一轮介绍了故宫。",
        )
        prompt = content[0]["text"]
        self.assertIn("检索记忆", prompt)
        self.assertIn("本轮唯一要回答的问题：你可以看到我的脸吗", prompt)
        self.assertIn("禁止复述", prompt)

    def test_retrieved_dialogue_excludes_old_assistant_answer(self):
        app = load_voice_app()
        text = app.format_dialogue_memory({
            "relevant_events": [{
                "event_type": "dialogue",
                "caption": "孩子提问：你看到我的脸吗 小派回答：故宫是古老的宫殿",
                "speech_transcript": "孩子：你看到我的脸吗\n小派：故宫是古老的宫殿",
            }],
            "known_preferences": [],
            "current_location": {},
        })
        self.assertIn("你看到我的脸吗", text)
        self.assertNotIn("故宫", text)

    def test_prompt_tells_model_to_ignore_images_for_knowledge_query(self):
        app = load_voice_app()
        question = "可以，这个不错。你帮我介绍一下故宫。"
        content = app.vision_user_content(
            question, [b"jpeg"] * 6, "本轮未检索到相关记忆。"
        )
        self.assertEqual(sum(item.get("type") == "image_url" for item in content), 6)
        self.assertIn("必须完全忽略6帧", content[0]["text"])
        self.assertIn("本轮唯一要回答的问题是：" + question, content[-1]["text"])
        self.assertEqual(content[-1]["type"], "text")

    def test_visual_question_still_sends_all_images(self):
        app = load_voice_app()
        content = app.vision_user_content("这是什么", [b"jpeg"] * 6, "无")
        self.assertEqual(sum(item.get("type") == "image_url" for item in content), 6)

    def test_question_frame_is_locked_before_asr(self):
        app = load_voice_app()
        engine = app.VoiceChatEngine(lambda kind, value: None)
        order = []

        class Camera:
            def six_frames(self, _started, _ended):
                order.append("six_frames")
                return [b"jpeg"] * 6, [0.5, 0.4, 0.3, 0.2, 0.1, 0.01]

        engine._camera = Camera()
        engine._asr = lambda _path: order.append("asr") or "再见"
        engine._tts = lambda _text: None
        engine._play_wav = lambda _path, _label: True
        with mock.patch.object(app, "save_pcm16_wav"):
            self.assertTrue(engine._handle_utterance([0.0] * 1600))
        self.assertEqual(order[:2], ["six_frames", "asr"])

    def test_preload_reuses_models_and_unload_releases_them(self):
        app = load_voice_app()
        events = []
        engine = app.VoiceChatEngine(lambda kind, value: events.append((kind, value)))
        calls = {"spotter": 0, "vad": 0, "tts": 0, "speaker": 0}
        fake_tts = FakeTts()

        def make(name, value):
            def factory(_sherpa):
                calls[name] += 1
                return value
            return factory

        engine._make_spotter = make("spotter", object())
        engine._make_vad = make("vad", (object(), 512))
        engine._make_tts = make("tts", fake_tts)
        engine._make_speaker_extractor = make("speaker", object())

        with mock.patch.dict(sys.modules, {"sherpa_onnx": types.ModuleType("sherpa_onnx")}):
            with mock.patch.object(app, "SPEAKER_PROFILE", Path("/definitely/missing/profile.npy")):
                engine.preload_local_models()
                engine.preload_local_models()

        self.assertTrue(engine.local_models_ready)
        self.assertEqual(calls, {"spotter": 1, "vad": 1, "tts": 1, "speaker": 1})
        self.assertEqual(len(fake_tts.generate_calls), 1)
        self.assertIn(("local_models", True), events)

        engine.unload_local_models()
        self.assertFalse(engine.local_models_ready)
        self.assertEqual(events[-1], ("local_models", False))


if __name__ == "__main__":
    unittest.main()
