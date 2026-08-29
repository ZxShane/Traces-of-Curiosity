#!/usr/bin/env python3
"""Safe, pitch-only head scanning for person enrollment."""

import time
from typing import Dict, List, Optional


HEAD_PITCH_JOINT = "head_pitch_joint"


class PitchScanPlanner:
    """Cycle through bounded pitch angles without representing a yaw axis."""

    def __init__(self, angles_rad: List[float], step_interval_s: float, max_abs_rad: float):
        if not angles_rad:
            raise ValueError("head pitch scan requires at least one angle")
        if step_interval_s <= 0:
            raise ValueError("head pitch step interval must be positive")
        self.max_abs_rad = abs(float(max_abs_rad))
        self.angles = [self.clamp(value) for value in angles_rad]
        self.step_interval_s = float(step_interval_s)
        self.index = 0
        self.next_at = 0.0

    def clamp(self, angle_rad: float) -> float:
        return max(-self.max_abs_rad, min(self.max_abs_rad, float(angle_rad)))

    def reset(self, now: float):
        self.index = 0
        self.next_at = float(now)

    def due_angle(self, now: float) -> Optional[float]:
        if float(now) < self.next_at:
            return None
        angle = self.angles[self.index]
        self.index = (self.index + 1) % len(self.angles)
        self.next_at = float(now) + self.step_interval_s
        return angle


class HeadPitchController:
    """Send only head_pitch_joint commands; dry mode performs no ROS writes."""

    VALID_MODES = ("off", "dry", "enabled")

    def __init__(self, settings: Dict, mode: str):
        if mode not in self.VALID_MODES:
            raise ValueError("unknown head pitch mode: {}".format(mode))
        self.settings = settings
        self.mode = mode
        self.center_rad = float(settings.get("center_rad", 0.0))
        self.transition_s = float(settings.get("transition_s", 0.9))
        self.planner = PitchScanPlanner(
            settings.get("scan_angles_rad", [0.0, 0.22, 0.0, -0.22, 0.0]),
            float(settings.get("step_interval_s", 1.4)),
            float(settings.get("max_abs_rad", 0.25)),
        )
        self.client = None
        self.rospy = None
        self.goal_type = None
        self.joint_state_type = None

    def connect(self):
        if self.mode == "off":
            print("HEAD_PITCH_OFF", flush=True)
            return
        if self.mode == "dry":
            print("HEAD_PITCH_DRY_RUN joint={}".format(HEAD_PITCH_JOINT), flush=True)
            return

        import actionlib
        import rospy
        from sensor_msgs.msg import JointState
        from sim2real_msg.msg import lowlevel_controllerAction, lowlevel_controllerGoal

        if not rospy.core.is_initialized():
            rospy.init_node("person_enrollment_head_pitch", anonymous=True, disable_signals=True)
        action_name = str(
            self.settings.get("action_name", "/sim2real_master_node/lowlevel_controller")
        )
        client = actionlib.SimpleActionClient(action_name, lowlevel_controllerAction)
        timeout = float(self.settings.get("server_timeout_s", 3.0))
        if not client.wait_for_server(rospy.Duration(timeout)):
            raise RuntimeError(
                "head pitch action server unavailable: {} (no head command sent)".format(
                    action_name
                )
            )
        self.client = client
        self.rospy = rospy
        self.goal_type = lowlevel_controllerGoal
        self.joint_state_type = JointState
        print("HEAD_PITCH_CONNECTED {}".format(action_name), flush=True)

    def start_stage(self, now: Optional[float] = None):
        self.planner.reset(time.monotonic() if now is None else now)
        self.update(time.monotonic() if now is None else now)

    def update(self, now: Optional[float] = None) -> bool:
        if self.mode == "off":
            return False
        angle = self.planner.due_angle(time.monotonic() if now is None else now)
        if angle is None:
            return False
        self.command(angle)
        return True

    def command(self, angle_rad: float):
        angle = self.planner.clamp(angle_rad)
        if self.mode == "dry":
            print(
                "HEAD_PITCH_DRY_COMMAND joint={} angle_rad={:.3f}".format(
                    HEAD_PITCH_JOINT, angle
                ),
                flush=True,
            )
            return
        if self.mode != "enabled" or self.client is None:
            return

        # Deliberately construct a one-joint message. Yaw and every body joint
        # are absent, so the low-level controller cannot alter them here.
        joint = self.joint_state_type()
        joint.name = [HEAD_PITCH_JOINT]
        joint.position = [angle]
        goal = self.goal_type()
        goal.group = "head_pitch_enrollment"
        goal.type = 3  # smoothstep
        goal.duration = self.transition_s
        goal.robotOutput.append(joint)
        self.client.send_goal(goal)
        print("HEAD_PITCH_COMMAND angle_rad={:.3f}".format(angle), flush=True)

    def center(self, wait: bool = False):
        if self.mode == "off":
            return
        self.command(self.center_rad)
        if wait and self.mode == "enabled" and self.client is not None:
            timeout = self.transition_s + 1.0
            self.client.wait_for_result(self.rospy.Duration(timeout))

    def close(self):
        self.center(wait=True)
