import random
import unittest

from roadshow_callouts import RoadshowCalloutPolicy


class RoadshowCalloutPolicyTest(unittest.TestCase):
    def settings(self):
        return {
            "enabled": True,
            "interval_min_seconds": 9,
            "interval_max_seconds": 11,
            "gaze_cooldown_seconds": 30,
            "roam_phrases": ["漫游一", "漫游二"],
            "gaze_phrases": ["看我一", "看我二"],
        }

    def test_roaming_uses_random_nine_to_eleven_walking_seconds(self):
        policy = RoadshowCalloutPolicy(self.settings(), random.Random(7))
        self.assertGreaterEqual(policy.walk_target_seconds, 9.0)
        self.assertLessEqual(policy.walk_target_seconds, 11.0)
        self.assertIsNone(policy.update(100.0, True, False))
        action = None
        for step in range(1, 13):
            action = policy.update(100.0 + step, True, False)
            if action is not None:
                break
        self.assertEqual(action.kind, "roadshow_roam")
        self.assertEqual(action.priority, 60)

    def test_gaze_calls_once_until_person_leaves_and_respects_cooldown(self):
        policy = RoadshowCalloutPolicy(self.settings(), random.Random(3))
        first = policy.update(10.0, True, True)
        self.assertEqual(first.kind, "roadshow_gaze")
        self.assertIsNone(policy.update(11.0, True, True))
        self.assertIsNone(policy.update(12.0, True, False))
        self.assertIsNone(policy.update(13.0, True, True))
        policy.update(39.0, True, False)
        second = policy.update(40.0, True, True)
        self.assertEqual(second.kind, "roadshow_gaze")
        self.assertNotEqual(first.text, second.text)

    def test_stopping_roam_resets_the_timer(self):
        policy = RoadshowCalloutPolicy(self.settings(), random.Random(5))
        policy.update(0.0, True, False)
        policy.update(1.0, True, False)
        before_stop = policy.walk_seconds
        policy.update(5.0, False, False)
        policy.update(20.0, False, False)
        self.assertEqual(policy.walk_seconds, before_stop)

    def test_separate_walks_accumulate_instead_of_resetting(self):
        settings = self.settings()
        settings["interval_min_seconds"] = 10
        settings["interval_max_seconds"] = 10
        policy = RoadshowCalloutPolicy(settings, random.Random(1))
        policy.update(0.0, True, False)
        for second in range(1, 4):
            self.assertIsNone(policy.update(float(second), True, False))
        policy.update(4.0, False, False)
        policy.update(20.0, False, False)
        for second in range(21, 28):
            action = policy.update(float(second), True, False)
        self.assertEqual(action.kind, "roadshow_roam")

    def test_gaze_callout_only_happens_while_walking(self):
        policy = RoadshowCalloutPolicy(self.settings(), random.Random(2))
        self.assertIsNone(policy.update(0.0, False, True))
        action = policy.update(1.0, True, True)
        self.assertEqual(action.kind, "roadshow_gaze")


if __name__ == "__main__":
    unittest.main()
