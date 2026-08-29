#!/usr/bin/env python3
import math
import unittest

from follow_core import ControllerConfig, FollowController


class FollowControllerTests(unittest.TestCase):
    def setUp(self):
        self.controller = FollowController(ControllerConfig())

    def test_target_in_deadbands_stops(self):
        vx, wz = self.controller.update(1.50, 0.02, 1.0)
        self.assertAlmostEqual(vx, 0.0)
        self.assertAlmostEqual(wz, 0.0)

    def test_far_target_moves_forward_with_slew_limit(self):
        vx, wz = self.controller.update(3.0, 0.0, 1.0)
        self.assertGreater(vx, 0.0)
        self.assertLessEqual(vx, 0.031)
        self.assertEqual(wz, 0.0)

    def test_close_target_reverses_slowly(self):
        vx, _ = self.controller.update(0.8, 0.0, 1.0)
        self.assertLess(vx, 0.0)
        self.assertGreaterEqual(vx, -0.031)

    def test_target_right_requests_negative_yaw(self):
        _, wz = self.controller.update(1.5, 0.5, 1.0)
        self.assertLess(wz, 0.0)
        self.assertGreaterEqual(wz, -0.071)

    def test_large_heading_error_turns_before_walking(self):
        vx, wz = self.controller.update(4.0, -2.0, 1.0)
        self.assertEqual(vx, 0.0)
        self.assertGreater(wz, 0.0)

    def test_invalid_measurement_stops_and_resets(self):
        self.controller.update(3.0, 0.0, 1.0)
        self.assertEqual(self.controller.update(float("nan"), 0.0, 1.1), (0.0, 0.0))
        self.assertEqual(self.controller.update(-1.0, 0.0, 1.2), (0.0, 0.0))

    def test_commands_never_exceed_limits(self):
        now = 1.0
        vx = wz = 0.0
        for _ in range(100):
            vx, wz = self.controller.update(10.0, 10.0, now)
            now += 0.1
        self.assertLessEqual(abs(vx), self.controller.cfg.max_forward_mps)
        self.assertLessEqual(abs(wz), self.controller.cfg.max_yaw_rps)


if __name__ == "__main__":
    unittest.main(verbosity=2)
