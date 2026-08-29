import math
import random
import unittest

from head_gaze import GazeTarget, SocialGazePlanner


class SocialGazePlannerTests(unittest.TestCase):
    def settings(self):
        return {
            "max_engagement_seconds": 20.0,
            "avert_seconds": 4.0,
            "target_lost_seconds": 1.0,
            "yaw_limit_deg": 45.0,
            "pitch_down_deg": -25.0,
            "pitch_up_deg": 35.0,
            "random_interval_min_seconds": 2.5,
            "random_interval_max_seconds": 5.0,
        }

    def test_tracks_then_forces_aversion_at_twenty_seconds(self):
        planner = SocialGazePlanner(self.settings(), random.Random(7))
        target = GazeTarget(0.75, 0.40, 0.9)
        _, _, state = planner.update(100.0, target)
        self.assertEqual(state, "tracking_person")
        for step in range(1, 40):
            _, _, state = planner.update(100.0 + step * 0.5, target)
        self.assertEqual(state, "tracking_person")
        yaw, pitch, state = planner.update(120.0, target)
        self.assertEqual(state, "averting")
        self.assertLess(yaw, 0.0)  # Target was right, so look away to the left.
        self.assertLessEqual(abs(yaw), math.radians(45.0))
        self.assertLessEqual(pitch, math.radians(35.0))

    def test_random_look_stays_inside_safe_limits(self):
        planner = SocialGazePlanner(self.settings(), random.Random(3))
        for index in range(30):
            yaw, pitch, state = planner.update(float(index), None)
            self.assertEqual(state, "random")
            self.assertLessEqual(abs(yaw), math.radians(45.0))
            self.assertGreaterEqual(pitch, math.radians(-25.0))
            self.assertLessEqual(pitch, math.radians(35.0))


if __name__ == "__main__":
    unittest.main()
