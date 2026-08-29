#!/usr/bin/env python3
"""Safe two-axis social gaze using YOLO pose and Bird's neck ROS topic."""

import math
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


HEAD_YAW_JOINT = "head_yaw_joint"
HEAD_PITCH_JOINT = "head_pitch_joint"


@dataclass(frozen=True)
class GazeTarget:
    x: float
    y: float
    confidence: float


class YoloPoseGazeDetector:
    """Approximate looking-at-camera from visible frontal face keypoints."""

    def __init__(self, model_path: str, image_size: int = 320, confidence: float = 0.35):
        import torch
        from ultralytics import YOLO
        from vision_compat import ensure_torchvision_nms

        ensure_torchvision_nms()
        self.model_path = os.path.expanduser(model_path)
        self.model = YOLO(self.model_path)
        self.image_size = int(image_size)
        self.confidence = float(confidence)
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.half = bool(torch.cuda.is_available())

    def detect(self, jpeg: bytes) -> Optional[GazeTarget]:
        import cv2
        import numpy as np

        image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return None
        results = self.model.predict(
            source=image, imgsz=self.image_size, conf=0.25, device=self.device,
            half=self.half, verbose=False,
        )
        if not results:
            return None
        result = results[0]
        if result.keypoints is None or result.boxes is None:
            return None
        xy = result.keypoints.xy.detach().float().cpu().numpy()
        conf = result.keypoints.conf
        if conf is None:
            return None
        scores = conf.detach().float().cpu().numpy()
        boxes = result.boxes.xyxy.detach().float().cpu().numpy()
        height, width = image.shape[:2]
        candidates = []
        for points, point_scores, box in zip(xy, scores, boxes):
            # COCO pose: nose, left eye, right eye, left ear, right ear.
            if len(points) < 5 or min(point_scores[0], point_scores[1], point_scores[2]) < self.confidence:
                continue
            nose, left_eye, right_eye = points[0], points[1], points[2]
            x1, y1, x2, y2 = box
            box_width = max(1.0, x2 - x1)
            eye_span = abs(float(left_eye[0] - right_eye[0]))
            if eye_span < 0.035 * box_width:
                continue
            eye_left, eye_right = sorted((float(left_eye[0]), float(right_eye[0])))
            if not (eye_left - 0.45 * eye_span <= float(nose[0]) <= eye_right + 0.45 * eye_span):
                continue
            ear_visible = int(point_scores[3] >= self.confidence) + int(point_scores[4] >= self.confidence)
            facing_score = float(min(point_scores[0], point_scores[1], point_scores[2]))
            if ear_visible == 0 and facing_score < 0.60:
                continue
            center_x = float((nose[0] + left_eye[0] + right_eye[0]) / 3.0) / max(1, width)
            center_y = float((nose[1] + left_eye[1] + right_eye[1]) / 3.0) / max(1, height)
            area = max(0.0, float((x2 - x1) * (y2 - y1))) / max(1.0, width * height)
            centrality = 1.0 - min(1.0, abs(center_x - 0.5) * 1.5)
            rank = facing_score + min(0.5, area) + 0.15 * centrality
            candidates.append((rank, GazeTarget(center_x, center_y, facing_score)))
        return max(candidates, key=lambda item: item[0])[1] if candidates else None


class SocialGazePlanner:
    """Track a frontal face for at most 20 s, otherwise choose random looks."""

    def __init__(self, settings: Dict[str, Any], rng: Optional[random.Random] = None):
        self.max_engagement_s = float(settings.get("max_engagement_seconds", 20.0))
        self.avert_s = float(settings.get("avert_seconds", 4.0))
        self.lost_timeout_s = float(settings.get("target_lost_seconds", 1.0))
        self.yaw_limit = math.radians(float(settings.get("yaw_limit_deg", 45.0)))
        self.pitch_down = math.radians(float(settings.get("pitch_down_deg", -25.0)))
        self.pitch_up = math.radians(float(settings.get("pitch_up_deg", 35.0)))
        self.yaw_gain = math.radians(float(settings.get("yaw_gain_deg", 24.0)))
        self.pitch_gain = math.radians(float(settings.get("pitch_gain_deg", 18.0)))
        self.random_min_s = float(settings.get("random_interval_min_seconds", 2.5))
        self.random_max_s = float(settings.get("random_interval_max_seconds", 5.0))
        self.rng = rng or random.Random()
        self.yaw = 0.0
        self.pitch = 0.0
        self.engaged_since = 0.0
        self.last_target_at = 0.0
        self.avert_until = 0.0
        self.next_random_at = 0.0
        self.random_target = (0.0, 0.0)
        self.state = "random"

    def _random_look(self, now: float, away_from_x: Optional[float] = None) -> None:
        if away_from_x is None:
            yaw = self.rng.uniform(-0.78 * self.yaw_limit, 0.78 * self.yaw_limit)
        else:
            direction = -1.0 if away_from_x >= 0.5 else 1.0
            yaw = direction * self.rng.uniform(0.45 * self.yaw_limit, 0.82 * self.yaw_limit)
        pitch = self.rng.uniform(max(self.pitch_down, math.radians(-15)), min(self.pitch_up, math.radians(22)))
        self.random_target = (yaw, pitch)
        self.next_random_at = now + self.rng.uniform(self.random_min_s, self.random_max_s)

    def update(self, now: float, target: Optional[GazeTarget]) -> Tuple[float, float, str]:
        if target is not None and now >= self.avert_until:
            if self.engaged_since <= 0.0 or now - self.last_target_at > self.lost_timeout_s:
                self.engaged_since = now
            self.last_target_at = now
            if now - self.engaged_since >= self.max_engagement_s:
                self.avert_until = now + self.avert_s
                self.engaged_since = 0.0
                self._random_look(now, away_from_x=target.x)
                self.yaw, self.pitch = self.random_target
                self.state = "averting"
            else:
                self.yaw += (target.x - 0.5) * self.yaw_gain
                self.pitch += (0.5 - target.y) * self.pitch_gain
                self.state = "tracking_person"
        else:
            if target is None and now - self.last_target_at > self.lost_timeout_s:
                self.engaged_since = 0.0
            if now >= self.next_random_at:
                self._random_look(now)
            target_yaw, target_pitch = self.random_target
            self.yaw += (target_yaw - self.yaw) * 0.30
            self.pitch += (target_pitch - self.pitch) * 0.30
            self.state = "averting" if now < self.avert_until else "random"
        self.yaw = max(-self.yaw_limit, min(self.yaw_limit, self.yaw))
        self.pitch = max(self.pitch_down, min(self.pitch_up, self.pitch))
        return self.yaw, self.pitch, self.state


class HeadGazeController:
    VALID_MODES = ("off", "dry", "enabled")

    def __init__(self, settings: Dict[str, Any], mode: str):
        if mode not in self.VALID_MODES:
            raise ValueError("unknown head gaze mode: {}".format(mode))
        self.settings = settings
        self.mode = mode
        self.planner = SocialGazePlanner(settings)
        self.topic = str(settings.get("topic", "/pi_plus_absolute"))
        self.publish_hz = max(1.0, float(settings.get("publish_hz", 5.0)))
        self.last_publish_at = 0.0
        self.publisher = None
        self.JointState = None
        self.rospy = None

    def connect(self) -> None:
        if self.mode == "off":
            print("HEAD_GAZE_OFF", flush=True)
            return
        if self.mode == "dry":
            print("HEAD_GAZE_DRY_RUN topic={}".format(self.topic), flush=True)
            return
        import rospy
        from sensor_msgs.msg import JointState
        self.rospy = rospy
        self.JointState = JointState
        self.publisher = rospy.Publisher(self.topic, JointState, queue_size=1)
        deadline = time.monotonic() + float(self.settings.get("connection_timeout_seconds", 3.0))
        while self.publisher.get_num_connections() <= 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        if self.publisher.get_num_connections() <= 0:
            raise RuntimeError("head topic has no subscriber: {}".format(self.topic))
        print("HEAD_GAZE_CONNECTED {}".format(self.topic), flush=True)

    def update(self, now: float, target: Optional[GazeTarget]) -> str:
        yaw, pitch, state = self.planner.update(now, target)
        if now - self.last_publish_at < 1.0 / self.publish_hz:
            return state
        self.last_publish_at = now
        self.command(yaw, pitch, state)
        return state

    def command(self, yaw: float, pitch: float, state: str = "manual") -> None:
        if self.mode == "dry":
            print(
                "HEAD_GAZE_DRY_COMMAND state={} yaw_deg={:.1f} pitch_deg={:.1f}".format(
                    state, math.degrees(yaw), math.degrees(pitch)
                ), flush=True,
            )
            return
        if self.mode != "enabled" or self.publisher is None:
            return
        message = self.JointState()
        message.header.stamp = self.rospy.Time.now()
        message.name = [HEAD_YAW_JOINT, HEAD_PITCH_JOINT]
        message.position = [float(yaw), float(pitch)]
        self.publisher.publish(message)

    def center(self) -> None:
        self.planner.yaw = 0.0
        self.planner.pitch = 0.0
        self.command(0.0, 0.0, "center")

    def close(self) -> None:
        self.center()
