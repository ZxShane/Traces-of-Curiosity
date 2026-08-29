#!/usr/bin/env python3

import unittest

from head_pitch import HEAD_PITCH_JOINT, PitchScanPlanner


class PitchScanPlannerTests(unittest.TestCase):
    def test_only_pitch_joint_is_named(self):
        self.assertEqual(HEAD_PITCH_JOINT, "head_pitch_joint")
        self.assertNotIn("yaw", HEAD_PITCH_JOINT)

    def test_scan_sequence_and_timing(self):
        planner = PitchScanPlanner([0.0, 0.2, 0.0, -0.2], 1.5, 0.25)
        planner.reset(10.0)
        self.assertEqual(planner.due_angle(10.0), 0.0)
        self.assertIsNone(planner.due_angle(11.4))
        self.assertEqual(planner.due_angle(11.5), 0.2)
        self.assertEqual(planner.due_angle(13.0), 0.0)
        self.assertEqual(planner.due_angle(14.5), -0.2)

    def test_angles_are_hard_limited(self):
        planner = PitchScanPlanner([1.0, -1.0], 1.0, 0.25)
        self.assertEqual(planner.angles, [0.25, -0.25])


if __name__ == "__main__":
    unittest.main()
