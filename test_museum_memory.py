import tempfile
import unittest
from pathlib import Path

from museum_memory import MuseumMemory


class MuseumMemoryTest(unittest.TestCase):
    def test_visit_event_progress_and_preference(self):
        with tempfile.TemporaryDirectory() as directory:
            with MuseumMemory(Path(directory) / "memory.db") as memory:
                visit_id = memory.start_visit()
                event_id = memory.add_event(
                    visit_id, "孩子说自己喜欢恐龙。", "dialogue",
                    speech_transcript="我喜欢恐龙", exhibit_id="dino",
                )
                memory.update_progress(visit_id, "dino", 1, True, 1, 12.0)
                memory.apply_preferences([event_id], [{
                    "statement": "孩子明确表示喜欢恐龙。",
                    "category": "preference",
                    "confidence": 0.9,
                    "evidence_event_ids": [event_id],
                }])
                moment_id = memory.add_interest_moment(
                    visit_id, event_id, "2026-08-29T00:00:00+00:00", "dino",
                    "恐龙牙齿", 0.82, ["持续观察"], "/tmp/interest.jpg", 11, "pending",
                )
                memory.update_interest_review(
                    moment_id, "confirmed", 0.91, "恐龙牙齿", "主动询问", "孩子观察展品。"
                )
                context = memory.retrieve_interest_context(
                    visit_id, "dino", "为什么恐龙的牙齿这么大"
                )
                summary = memory.visit_summary(visit_id)
                self.assertEqual(len(summary["events"]), 1)
                self.assertEqual(summary["progress"][0]["exhibit_id"], "dino")
                self.assertEqual(summary["interest_moments"][0]["cloud_status"], "confirmed")
                self.assertEqual(memory.interest_moment(moment_id)["target_track_id"], 11)
                self.assertEqual(context["relevant_events"][0]["event_id"], event_id)
                self.assertEqual(context["known_preferences"][0]["confidence"], 0.9)
                self.assertEqual(context["current_exhibit_progress"][0]["exhibit_id"], "dino")
                self.assertEqual(memory.pending_preference_events(), [])

    def test_preferences_are_scoped_to_their_visit_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            with MuseumMemory(Path(directory) / "memory.db") as memory:
                visit_one = memory.start_visit({"child": "one"})
                event_one = memory.add_event(
                    visit_one, "孩子明确说喜欢恐龙。", "dialogue",
                    speech_transcript="我喜欢恐龙", exhibit_id="dino",
                )
                memory.apply_preferences([event_one], [{
                    "statement": "喜欢恐龙", "category": "topic",
                    "confidence": 0.9, "evidence_event_ids": [event_one],
                }])
                memory.finish_visit(visit_one)
                visit_two = memory.start_visit({"child": "two"})
                memory.add_event(visit_two, "孩子观察帐篷。", "visual", exhibit_id="tent")
                self.assertEqual(memory.visit_summary(visit_two)["preferences"], [])
                self.assertEqual(
                    memory.retrieve_interest_context(visit_two, "tent")["known_preferences"], []
                )

    def test_dialogue_retrieval_does_not_pad_with_unrelated_previous_answer(self):
        with tempfile.TemporaryDirectory() as directory:
            with MuseumMemory(Path(directory) / "memory.db") as memory:
                visit_id = memory.start_visit()
                memory.add_event(
                    visit_id, "孩子提问：介绍一下故宫。小派回答：故宫是古老的宫殿。",
                    "dialogue", speech_transcript="介绍一下故宫",
                )
                unrelated = memory.retrieve_dialogue_context(visit_id, "你可以看到我的脸吗")
                related = memory.retrieve_dialogue_context(visit_id, "故宫里有什么")
                self.assertEqual(unrelated["relevant_events"], [])
                self.assertEqual(len(related["relevant_events"]), 1)


if __name__ == "__main__":
    unittest.main()
