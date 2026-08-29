import unittest
from datetime import datetime, timezone

from cognitive_report import _evidence_items, _report_prompt, build_cognitive_report


class CognitiveReportTest(unittest.TestCase):
    def test_builds_report_from_evidence(self):
        report = build_cognitive_report({
            "visit": {"visit_id": "visit_abcdef", "started_at": "2026-08-29T01:00:00+00:00"},
            "events": [
                {"started_at": "2026-08-29T01:10:00+00:00", "speech_transcript": "孩子：为什么帐篷是这个形状？\n小派：因为它需要稳定。", "exhibit_id": "tent", "zone_id": "sleep"},
                {"started_at": "2026-08-29T01:12:00+00:00", "speech_transcript": "", "exhibit_id": "frame", "zone_id": "sleep"},
            ],
            "progress": [{"exhibit_id": "tent", "question_count": 1, "dwell_seconds": 18}],
            "preferences": [{"statement": "喜欢研究机械结构"}],
            "interest_moments": [{"cloud_status": "confirmed", "cloud_subject": "帐篷支架"}],
        }, {"exhibits": {"tent": {"name": "帐篷"}, "frame": {"name": "支架"}}},
            generated_at=datetime(2026, 8, 29, 1, 20, tzinfo=timezone.utc))
        self.assertEqual(report["stats"]["confirmed_interest_count"], 1)
        self.assertEqual(report["core_question"], "为什么帐篷是这个形状？")
        self.assertEqual(report["route"], ["帐篷", "支架"])
        self.assertIn("喜欢研究机械结构", report["themes"])
        self.assertGreaterEqual(len(report["observations"]), 3)

    def test_sparse_data_is_honest(self):
        report = build_cognitive_report({
            "visit": {"visit_id": "visit_sparse", "started_at": "2026-08-29T01:00:00+00:00"},
            "events": [], "progress": [], "preferences": [], "interest_moments": [],
        }, generated_at=datetime(2026, 8, 29, 1, 5, tzinfo=timezone.utc))
        self.assertEqual(report["themes"], [])
        self.assertEqual(report["stats"]["question_count"], 0)
        self.assertIn("正在形成", report["observations"][0]["title"])

    def test_model_prompt_contains_json_contract(self):
        base = {"summary": "底稿"}
        evidence = [{"evidence_id": "event_1", "type": "event", "text": "观察支架"}]
        prompt = _report_prompt(base, evidence)
        self.assertIn('"summary"', prompt)
        self.assertIn("event_1", prompt)


if __name__ == "__main__":
    unittest.main()
