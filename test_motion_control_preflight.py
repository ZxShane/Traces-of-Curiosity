import unittest

from check_motion_control import validate_health


class MotionControlPreflightTests(unittest.TestCase):
    def test_accepts_ready_robot(self):
        ok, _ = validate_health({
            "ok": True, "motor_online": True, "fsm_state": 5, "robot_ready": True
        })
        self.assertTrue(ok)

    def test_rejects_offline_motor(self):
        ok, message = validate_health({
            "ok": True, "motor_online": False, "fsm_state": 5, "robot_ready": False
        })
        self.assertFalse(ok)
        self.assertIn("电机", message)

    def test_rejects_non_default_fsm(self):
        ok, message = validate_health({
            "ok": True, "motor_online": True, "fsm_state": 8, "robot_ready": False
        })
        self.assertFalse(ok)
        self.assertIn("FSM", message)


if __name__ == "__main__":
    unittest.main()
