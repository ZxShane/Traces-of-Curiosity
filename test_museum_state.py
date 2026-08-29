import unittest

from museum_state import TourStateMachine


class MuseumStateTest(unittest.TestCase):
    def setUp(self):
        self.state = TourStateMachine(
            {"interest_dwell_seconds": 10, "proactive_cooldown_seconds": 0},
            {"exhibits": {"dino": {"intro": "这是恐龙。", "question": "你注意到它的牙齿了吗？"}}},
        )

    def test_new_exhibit_explains_then_dwell_asks(self):
        first = self.state.update({
            "zone_id": "zone_a", "exhibit_id": "dino", "child_present": True,
            "child_facing_exhibit": True,
        }, now=100)
        self.assertEqual(first.kind, "explain")
        second = self.state.update({
            "zone_id": "zone_a", "exhibit_id": "dino", "child_present": True,
            "child_facing_exhibit": True,
        }, now=111)
        self.assertEqual(second.kind, "ask")

    def test_no_child_no_proactive_action(self):
        action = self.state.update({"exhibit_id": "dino", "child_present": False}, now=10)
        self.assertIsNone(action)


if __name__ == "__main__":
    unittest.main()
