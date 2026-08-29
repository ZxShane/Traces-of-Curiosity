#!/usr/bin/env python3
"""Pure control logic for the Mini Pi+ person follower.

This module deliberately has no ROS, camera, or neural-network dependencies so
the safety-related behavior can be unit tested on any machine.
"""

from dataclasses import dataclass
import math
from typing import Optional, Tuple


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


@dataclass
class ControllerConfig:
    target_distance_m: float = 1.50
    distance_deadband_m: float = 0.15
    angle_deadband_deg: float = 5.0
    kp_linear: float = 0.55
    kp_yaw: float = 1.20
    max_forward_mps: float = 0.18
    max_reverse_mps: float = 0.08
    max_yaw_rps: float = 0.30
    max_linear_accel_mps2: float = 0.30
    max_yaw_accel_rps2: float = 0.70
    ema_alpha: float = 0.35
    yaw_sign: float = -1.0
    turn_in_place_angle_deg: float = 15.0


class FollowController:
    """P controller with deadbands, low-pass filtering, and slew limits."""

    def __init__(self, config: ControllerConfig):
        self.cfg = config
        self._distance: Optional[float] = None
        self._lateral: Optional[float] = None
        self._last_time: Optional[float] = None
        self._last_vx = 0.0
        self._last_wz = 0.0

    def reset(self) -> None:
        self._distance = None
        self._lateral = None
        self._last_time = None
        self._last_vx = 0.0
        self._last_wz = 0.0

    @staticmethod
    def stop_command() -> Tuple[float, float]:
        return 0.0, 0.0

    def update(self, distance_m: float, lateral_m: float, now: float) -> Tuple[float, float]:
        if not (math.isfinite(distance_m) and math.isfinite(lateral_m)) or distance_m <= 0.0:
            self.reset()
            return self.stop_command()

        alpha = clamp(self.cfg.ema_alpha, 0.0, 1.0)
        if self._distance is None:
            self._distance = distance_m
            self._lateral = lateral_m
        else:
            self._distance = alpha * distance_m + (1.0 - alpha) * self._distance
            self._lateral = alpha * lateral_m + (1.0 - alpha) * self._lateral

        distance_error = self._distance - self.cfg.target_distance_m
        if abs(distance_error) <= self.cfg.distance_deadband_m:
            desired_vx = 0.0
        else:
            desired_vx = self.cfg.kp_linear * distance_error
        desired_vx = clamp(desired_vx, -self.cfg.max_reverse_mps, self.cfg.max_forward_mps)

        angle = math.atan2(self._lateral, self._distance)
        # A small humanoid is safer turning first than walking a tight arc at
        # maximum forward and yaw speed simultaneously.
        if abs(math.degrees(angle)) >= self.cfg.turn_in_place_angle_deg:
            desired_vx = 0.0
        if abs(math.degrees(angle)) <= self.cfg.angle_deadband_deg:
            desired_wz = 0.0
        else:
            desired_wz = self.cfg.yaw_sign * self.cfg.kp_yaw * angle
        desired_wz = clamp(desired_wz, -self.cfg.max_yaw_rps, self.cfg.max_yaw_rps)

        if self._last_time is None:
            # Start gently even if the first observation has a large error.
            dt = 0.1
        else:
            dt = clamp(now - self._last_time, 0.01, 0.5)

        max_dv = self.cfg.max_linear_accel_mps2 * dt
        max_dw = self.cfg.max_yaw_accel_rps2 * dt
        vx = self._last_vx + clamp(desired_vx - self._last_vx, -max_dv, max_dv)
        wz = self._last_wz + clamp(desired_wz - self._last_wz, -max_dw, max_dw)

        self._last_time = now
        self._last_vx = vx
        self._last_wz = wz
        return vx, wz
