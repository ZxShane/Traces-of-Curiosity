import tempfile
import time
import unittest
import os
from pathlib import Path

from interest_collaboration import (
    CloudInterestReviewer, CloudReviewResult, CloudReviewTask,
    DialogueInterestGate, InterestGate, InterestPhotoStore, SpeechProsodyTracker,
    endpoint_url, load_env_file,
    validate_semantic_interest,
)


class InterestCollaborationTests(unittest.TestCase):
    def test_gate_requires_target_and_evidence(self):
        gate = InterestGate({"edge_threshold": 0.65, "per_exhibit_cooldown_seconds": 90})
        event = {
            "child_present": True, "child_facing_exhibit": True,
            "exhibit_id": "tent", "interest_subject": "帐篷结构",
            "interest_score": 0.82, "interest_reasons": ["持续观察", "主动指向"],
            "interest_frame_index": 2,
        }
        self.assertIsNone(gate.evaluate(event, 12, False, now=1))
        candidate = gate.evaluate(event, 12, True, now=1)
        self.assertEqual(candidate.exhibit_id, "tent")
        self.assertEqual(candidate.frame_index, 2)
        gate.mark_captured(candidate.exhibit_id, now=1)
        self.assertIsNone(gate.evaluate(event, 12, True, now=2))

    def test_no_cooldown_until_photo_was_saved(self):
        gate = InterestGate({"edge_threshold": 0.5, "per_exhibit_cooldown_seconds": 90})
        event = {
            "child_present": True, "child_facing_exhibit": True, "exhibit_id": "tent",
            "interest_subject": "帐篷", "interest_score": 0.8,
        }
        self.assertIsNotNone(gate.evaluate(event, 10, True, now=1))
        self.assertIsNotNone(gate.evaluate(event, 10, True, now=2))

    def test_single_glance_is_not_interest(self):
        gate = InterestGate({"edge_threshold": 0.5, "minimum_dwell_seconds": 8})
        event = {
            "child_present": True, "child_facing_exhibit": True, "exhibit_id": "tent",
            "interest_subject": "帐篷", "interest_score": 0.95,
        }
        self.assertIsNone(gate.evaluate(event, 2, True, now=1))
        event["child_facing_exhibit"] = False
        self.assertIsNone(gate.evaluate(event, 20, True, now=2))

    def test_photo_store_is_atomic(self):
        with tempfile.TemporaryDirectory() as directory:
            path = InterestPhotoStore(Path(directory)).save(b"jpeg-data")
            self.assertEqual(path.read_bytes(), b"jpeg-data")
            self.assertFalse(list(path.parent.glob("*.part")))

    def test_cloud_worker_returns_without_blocking_caller(self):
        def fake_transport(config, task):
            return CloudReviewResult(task.moment_id, "confirmed", True, 0.9, "帐篷", "主动询问", "现场")

        reviewer = CloudInterestReviewer({"enabled": True}, transport=fake_transport)
        self.assertTrue(reviewer.submit(CloudReviewTask("m1", b"jpeg", {"subject": "帐篷"})))
        deadline = time.time() + 1
        values = []
        while not values and time.time() < deadline:
            values = reviewer.drain()
            time.sleep(0.01)
        reviewer.close()
        self.assertEqual(values[0].status, "confirmed")

    def test_cloud_task_accepts_thirty_second_keyframes(self):
        task = CloudReviewTask("window_1", [b"frame-0", b"frame-1"], {"dialogues": []})
        self.assertEqual(task.normalized_images(), [b"frame-0", b"frame-1"])

    def test_single_information_question_cannot_be_interest(self):
        confirmed, _, intent, count = validate_semantic_interest({
            "confirmed": True, "confidence": 0.95,
            "interest_intent": "information_request", "strong_evidence_count": 1,
        }, 0.7)
        self.assertFalse(confirmed)
        self.assertEqual(intent, "information_request")
        self.assertEqual(count, 1)

    def test_sustained_curiosity_requires_two_evidence_items(self):
        base = {"confirmed": True, "confidence": 0.9, "interest_intent": "sustained_curiosity"}
        self.assertFalse(validate_semantic_interest(dict(base, strong_evidence_count=1), 0.7)[0])
        self.assertTrue(validate_semantic_interest(dict(base, strong_evidence_count=2), 0.7)[0])
        confirmed, _, _, count = validate_semantic_interest(dict(
            base, strong_evidence_count=1,
            supporting_evidence=["当前追问支架设计", "30秒前追问帐篷搭建"],
        ), 0.7)
        self.assertTrue(confirmed)
        self.assertEqual(count, 2)

    def test_explicit_preference_needs_one_strong_evidence(self):
        self.assertTrue(validate_semantic_interest({
            "confirmed": True, "confidence": 0.88,
            "interest_intent": "explicit_preference", "strong_evidence_count": 1,
        }, 0.7)[0])

    def test_existing_env_file_can_supply_cloud_key(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("TEST_MUSEUM_KEY=secret-value\n", encoding="utf-8")
            os.environ.pop("TEST_MUSEUM_KEY", None)
            load_env_file(path)
            self.assertEqual(os.environ.pop("TEST_MUSEUM_KEY"), "secret-value")
        self.assertEqual(endpoint_url("https://example.com/v1"), "https://example.com/v1/chat/completions")

    def test_cloud_config_defaults_to_direct_connection(self):
        import yaml
        config = yaml.safe_load(Path("museum_config.yaml").read_text(encoding="utf-8"))
        self.assertIs(config["cloud_interest"]["use_proxy"], False)

    def test_explicit_dialogue_can_confirm_without_visible_child(self):
        gate = DialogueInterestGate({"dialogue_threshold": 0.7})
        candidate = gate.evaluate(
            {"transcript": "我太喜欢这个帐篷了，还想再看一会", "speaker_verified": False,
             "prosody": {"tone_bonus": 0.04, "tone_cues": ["语速较个人近期基线加快"]}},
            "tent", "蓝盒子帐篷", now=1,
        )
        self.assertIsNotNone(candidate)
        self.assertGreaterEqual(candidate.score, 0.85)

    def test_tone_alone_never_confirms_interest(self):
        gate = DialogueInterestGate({"dialogue_threshold": 0.7})
        self.assertIsNone(gate.evaluate(
            {"transcript": "你好", "speaker_verified": True,
             "prosody": {"tone_bonus": 0.1, "tone_cues": ["音量升高"]}},
            "tent", "帐篷", now=1,
        ))


if __name__ == "__main__":
    unittest.main()
