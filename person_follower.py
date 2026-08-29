#!/usr/bin/env python3
"""Safe-by-default RGB-D person following node for Mini Pi+.

Without --enable-motion this node only publishes the planned velocity on a
diagnostic topic. It never publishes to the robot command topic in dry-run mode.
"""

import argparse
import json
import math
import os
import signal
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pyrealsense2 as rs
import rospy
import torch
import yaml
from geometry_msgs.msg import PointStamped, Twist
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
from ultralytics import YOLO

from appearance import AppearanceEncoder, load_profile, person_crop, profile_similarity
from follow_core import ControllerConfig, FollowController
from safety_core import PersonPosition, SafetyLatch, detect_front_person
from voice_prompts import VoicePrompts
from vision_compat import ensure_torchvision_nms


class PersonFollower:
    def __init__(
        self, settings: Dict, enable_motion: bool, duration_s: float,
        profile_name: Optional[str] = None,
    ):
        self.settings = settings
        self.enable_motion = enable_motion
        self.duration_s = duration_s
        self.started_at = time.monotonic()
        self.active_track_id: Optional[int] = None
        self.last_seen_at = 0.0
        self.frame_count = 0
        self.last_frame_at = time.monotonic()
        self.fps = 0.0
        self.profile_name = profile_name
        self.identity_similarity: Optional[float] = None
        self.verify_failures = 0
        self.was_tracking = False
        self.has_ever_tracked = False
        self.voice = VoicePrompts(enabled=bool(profile_name))
        self.safety_latch = SafetyLatch(int(settings["safety"].get("person_clear_frames", 5)))

        rospy.init_node("person_follower", anonymous=False)
        self.planned_pub = rospy.Publisher(
            settings["topics"]["planned_cmd"], Twist, queue_size=1
        )
        self.status_pub = rospy.Publisher(
            settings["topics"]["status"], String, queue_size=1, latch=True
        )
        self.target_pub = rospy.Publisher(
            settings["topics"]["target"], PointStamped, queue_size=1
        )
        self.image_pub = rospy.Publisher(
            settings["topics"]["debug_image"], CompressedImage, queue_size=1
        )
        self.perception_pub = rospy.Publisher(
            settings["topics"].get("perception", "/person_follow/perception"),
            String, queue_size=1,
        )
        self.command_pub = None
        if enable_motion:
            self.command_pub = rospy.Publisher(
                settings["topics"]["command"], Twist, queue_size=1
            )

        control_cfg = ControllerConfig(**settings["control"])
        self.controller = FollowController(control_cfg)

        if ensure_torchvision_nms():
            rospy.logwarn(
                "torchvision C++ NMS is unavailable; using the pure PyTorch Jetson fallback"
            )

        model_path = os.path.expanduser(settings["detector"]["model"])
        rospy.loginfo("Loading detector: %s", model_path)
        self.model = YOLO(model_path)
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.use_half = bool(settings["detector"].get("half", True) and torch.cuda.is_available())

        self.appearance_encoder = None
        self.profile_embeddings = None
        self.profile_centroid = None
        if profile_name:
            self.appearance_encoder = AppearanceEncoder(settings["reid"]["model"])
            (
                self.profile_embeddings,
                self.profile_centroid,
                profile_metadata,
                loaded_path,
            ) = load_profile(settings["reid"]["profiles_dir"], profile_name)
            rospy.loginfo(
                "Loaded appearance profile '%s' (%d embeddings): %s",
                profile_name, len(self.profile_embeddings), loaded_path,
            )

        self.pipeline = rs.pipeline()
        camera_cfg = rs.config()
        serial = str(settings["camera"].get("serial", "")).strip()
        if serial:
            camera_cfg.enable_device(serial)
        width = int(settings["camera"]["width"])
        height = int(settings["camera"]["height"])
        fps = int(settings["camera"]["fps"])
        camera_cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        camera_cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        profile = self.pipeline.start(camera_cfg)
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)

        # Discard auto-exposure transients.
        for _ in range(int(settings["camera"].get("warmup_frames", 15))):
            self.pipeline.wait_for_frames(3000)

        rospy.on_shutdown(self.shutdown)
        mode = "MOTION ENABLED" if enable_motion else "DRY RUN (no robot command publisher)"
        rospy.logwarn("Person follower mode: %s", mode)
        self.publish_status("ready", reason=mode)

    def publish_status(self, state: str, **extra) -> None:
        payload = {
            "state": state,
            "motion_enabled": self.enable_motion,
            "track_id": self.active_track_id,
            "fps": round(self.fps, 1),
            "profile": self.profile_name,
            "identity_similarity": (
                round(self.identity_similarity, 3)
                if self.identity_similarity is not None else None
            ),
        }
        payload.update(extra)
        self.status_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))

    @staticmethod
    def twist(vx: float = 0.0, wz: float = 0.0) -> Twist:
        msg = Twist()
        msg.linear.x = float(vx)
        msg.angular.z = float(wz)
        return msg

    def publish_command(self, vx: float, wz: float) -> None:
        msg = self.twist(vx, wz)
        self.planned_pub.publish(msg)
        if self.command_pub is not None:
            self.command_pub.publish(msg)

    def publish_stop(self, reason: str) -> None:
        self.publish_command(0.0, 0.0)
        self.controller.reset()
        self.publish_status("stopped", reason=reason)

    def extract_people(self, result) -> List[Dict]:
        people: List[Dict] = []
        boxes = result.boxes
        if boxes is None or len(boxes) == 0 or boxes.id is None:
            return people
        xyxy = boxes.xyxy.detach().cpu().numpy()
        ids = boxes.id.detach().cpu().numpy().astype(int)
        confs = boxes.conf.detach().cpu().numpy()
        for box, track_id, confidence in zip(xyxy, ids, confs):
            people.append({
                "box": tuple(float(v) for v in box),
                "track_id": int(track_id),
                "confidence": float(confidence),
            })
        return people

    def identity_score(self, person: Dict, image: np.ndarray) -> float:
        crop = person_crop(image, person["box"])
        feature = self.appearance_encoder.encode(crop)
        return profile_similarity(feature, self.profile_embeddings, self.profile_centroid)

    def select_target(self, people: List[Dict], image: np.ndarray) -> Optional[Dict]:
        if not people:
            return None
        if self.active_track_id is not None:
            for person in people:
                if person["track_id"] == self.active_track_id:
                    if self.appearance_encoder is not None:
                        every = max(1, int(self.settings["reid"]["verify_every_n_frames"]))
                        if self.frame_count % every == 0:
                            score = self.identity_score(person, image)
                            self.identity_similarity = score
                            person["identity_similarity"] = score
                            if score < float(self.settings["reid"]["min_similarity"]):
                                self.verify_failures += 1
                                if self.verify_failures >= int(self.settings["reid"]["max_verify_failures"]):
                                    rospy.logwarn("Rejected active track_id=%d after ReID verification", self.active_track_id)
                                    self.active_track_id = None
                                return None
                            self.verify_failures = 0
                    return person
            # Keep the identity lock during a short occlusion. Do not immediately
            # jump to a different visible track ID.
            return None

        height, width = image.shape[:2]
        center_x = width / 2.0

        if self.appearance_encoder is not None:
            scored = []
            for person in people:
                try:
                    score_value = self.identity_score(person, image)
                    person["identity_similarity"] = score_value
                    scored.append((score_value, person))
                except Exception as exc:
                    rospy.logwarn_throttle(3.0, "ReID feature error: %s", exc)
            if not scored:
                return None
            scored.sort(key=lambda item: item[0], reverse=True)
            best_score, target = scored[0]
            second_score = scored[1][0] if len(scored) > 1 else -1.0
            self.identity_similarity = best_score
            min_score = float(self.settings["reid"]["min_similarity"])
            min_margin = float(self.settings["reid"]["min_margin"])
            if best_score < min_score or best_score - second_score < min_margin:
                rospy.logwarn_throttle(
                    2.0, "Identity uncertain: best=%.3f second=%.3f", best_score, second_score
                )
                return None
            self.active_track_id = target["track_id"]
            self.verify_failures = 0
            rospy.loginfo(
                "Acquired enrolled person track_id=%d similarity=%.3f",
                self.active_track_id, best_score,
            )
            return target

        def score(person: Dict) -> float:
            x1, y1, x2, y2 = person["box"]
            box_center = (x1 + x2) / 2.0
            center_cost = abs(box_center - center_x) / max(center_x, 1.0)
            area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / float(width * height)
            return center_cost - min(area_ratio, 0.5)

        target = min(people, key=score)
        self.active_track_id = target["track_id"]
        rospy.loginfo("Acquired person track_id=%d", self.active_track_id)
        return target

    def target_position(
        self, target: Dict, depth_m: np.ndarray, intrinsics
    ) -> Optional[Tuple[float, float, int, int]]:
        x1, y1, x2, y2 = target["box"]
        h, w = depth_m.shape
        x1 = int(np.clip(x1, 0, w - 1))
        x2 = int(np.clip(x2, x1 + 1, w))
        y1 = int(np.clip(y1, 0, h - 1))
        y2 = int(np.clip(y2, y1 + 1, h))

        # Use the inner torso: it has fewer background pixels than the whole box.
        bw, bh = x2 - x1, y2 - y1
        rx1 = int(x1 + 0.30 * bw)
        rx2 = int(x1 + 0.70 * bw)
        ry1 = int(y1 + 0.20 * bh)
        ry2 = int(y1 + 0.70 * bh)
        roi = depth_m[ry1:ry2, rx1:rx2]
        min_depth = float(self.settings["safety"]["min_depth_m"])
        max_depth = float(self.settings["safety"]["max_depth_m"])
        valid = roi[np.isfinite(roi) & (roi >= min_depth) & (roi <= max_depth)]
        min_pixels = int(self.settings["safety"]["min_depth_pixels"])
        if valid.size < min_pixels:
            return None

        distance = float(np.median(valid))
        cx = int((x1 + x2) / 2)
        cy = int(y1 + 0.45 * bh)
        point = rs.rs2_deproject_pixel_to_point(intrinsics, [cx, cy], distance)
        lateral = float(point[0])
        return distance, lateral, cx, cy

    def locate_people(
        self, people: List[Dict], depth_m: np.ndarray, intrinsics
    ) -> Tuple[List[PersonPosition], Dict[int, Tuple[float, float, int, int]]]:
        positions: List[PersonPosition] = []
        by_track: Dict[int, Tuple[float, float, int, int]] = {}
        for person in people:
            located = self.target_position(person, depth_m, intrinsics)
            if located is None:
                continue
            distance, lateral, cx, cy = located
            track_id = int(person["track_id"])
            by_track[track_id] = (distance, lateral, cx, cy)
            positions.append(PersonPosition(
                track_id=track_id,
                distance_m=distance,
                lateral_m=lateral,
                confidence=float(person.get("confidence", 1.0)),
                is_target=track_id == self.active_track_id,
            ))
        return positions, by_track

    def publish_perception(
        self, positions: List[PersonPosition], safety_stop: bool,
        nearest: Optional[PersonPosition], robot_moving: bool,
    ) -> None:
        payload = {
            "timestamp": time.time(),
            "safety_stop": bool(safety_stop),
            "robot_moving": bool(robot_moving),
            "reason": "front_person_too_close" if safety_stop else "front_corridor_clear",
            "people": [
                {
                    "track_id": item.track_id,
                    "distance_m": round(item.distance_m, 3),
                    "lateral_m": round(item.lateral_m, 3),
                    "confidence": round(item.confidence, 3),
                    "is_target": item.is_target,
                }
                for item in positions
            ],
            "nearest_front_person": None if nearest is None else {
                "track_id": nearest.track_id,
                "distance_m": round(nearest.distance_m, 3),
                "lateral_m": round(nearest.lateral_m, 3),
            },
        }
        self.perception_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))

    def publish_debug_image(
        self, image: np.ndarray, people: List[Dict], target: Optional[Dict],
        target_data: Optional[Tuple[float, float, int, int]], vx: float, wz: float,
    ) -> None:
        every = max(1, int(self.settings["debug"].get("publish_every_n_frames", 3)))
        if self.frame_count % every:
            return
        canvas = image.copy()
        for person in people:
            x1, y1, x2, y2 = (int(v) for v in person["box"])
            selected = target is not None and person["track_id"] == target["track_id"]
            color = (0, 255, 0) if selected else (120, 120, 120)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            cv2.putText(canvas, "ID {} {:.2f}".format(person["track_id"], person["confidence"]),
                        (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            if "identity_similarity" in person:
                cv2.putText(
                    canvas, "ReID {:.2f}".format(person["identity_similarity"]),
                    (x1, min(canvas.shape[0] - 6, y2 + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
                )
        if target_data is not None:
            distance, lateral, cx, cy = target_data
            cv2.circle(canvas, (cx, cy), 5, (0, 0, 255), -1)
            label = "D={:.2f}m X={:.2f}m vx={:.2f} wz={:.2f}".format(
                distance, lateral, vx, wz
            )
            cv2.putText(canvas, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (0, 255, 255), 2)
        ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            msg = CompressedImage()
            msg.header.stamp = rospy.Time.now()
            msg.format = "jpeg"
            msg.data = encoded.tobytes()
            self.image_pub.publish(msg)

    def run(self) -> None:
        detector = self.settings["detector"]
        loop_hz = float(self.settings["runtime"]["control_rate_hz"])
        min_period = 1.0 / max(loop_hz, 1.0)
        last_processed = 0.0

        while not rospy.is_shutdown():
            if self.duration_s > 0 and time.monotonic() - self.started_at >= self.duration_s:
                rospy.loginfo("Requested test duration completed")
                break

            frames = self.pipeline.wait_for_frames(3000)
            now = time.monotonic()
            if now - last_processed < min_period:
                continue
            last_processed = now

            aligned = self.align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                self.publish_stop("camera_frame_missing")
                continue

            color = np.asanyarray(color_frame.get_data())
            depth_m = np.asanyarray(depth_frame.get_data()).astype(np.float32) * self.depth_scale
            intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics

            result = self.model.track(
                color,
                persist=True,
                tracker=detector["tracker"],
                classes=[0],
                conf=float(detector["confidence"]),
                iou=float(detector["iou"]),
                imgsz=int(detector["image_size"]),
                device=self.device,
                half=self.use_half,
                verbose=False,
            )[0]
            people = self.extract_people(result)
            target = self.select_target(people, color)
            target_data = None
            vx = wz = 0.0
            motion_requested = False

            positions, positions_by_track = self.locate_people(people, depth_m, intrinsics)
            safety_cfg = self.settings["safety"]
            safety_decision = detect_front_person(
                positions,
                stop_distance_m=float(safety_cfg.get("front_person_stop_distance_m", 1.0)),
                corridor_half_width_m=float(safety_cfg.get("front_corridor_half_width_m", 0.45)),
                min_confidence=float(safety_cfg.get("front_person_min_confidence", 0.35)),
            )
            safety_stop = self.safety_latch.update(safety_decision.blocked)

            if target is not None:
                target_data = positions_by_track.get(int(target["track_id"]))
            if target_data is not None:
                distance, lateral, _, _ = target_data
                self.last_seen_at = now
                vx, wz = self.controller.update(distance, lateral, now)
                motion_requested = abs(vx) > 0.01 or abs(wz) > 0.02
                if safety_stop:
                    vx = wz = 0.0
                    self.controller.reset()
                self.publish_command(vx, wz)
                point = PointStamped()
                point.header.stamp = rospy.Time.now()
                point.header.frame_id = "camera_color_optical_frame"
                point.point.x = lateral
                point.point.y = 0.0
                point.point.z = distance
                self.target_pub.publish(point)
                if safety_stop:
                    nearest = safety_decision.nearest
                    self.publish_status(
                        "safety_stop", reason="front_person_too_close",
                        obstacle_distance_m=(round(nearest.distance_m, 3) if nearest else None),
                        distance_m=round(distance, 3), lateral_m=round(lateral, 3), vx=0.0, wz=0.0,
                    )
                else:
                    self.publish_status(
                        "tracking", distance_m=round(distance, 3),
                        lateral_m=round(lateral, 3), vx=round(vx, 3), wz=round(wz, 3),
                    )
                if not self.was_tracking:
                    if self.has_ever_tracked:
                        self.voice.play("target_found")
                    self.was_tracking = True
                    self.has_ever_tracked = True
            else:
                # Never continue a previous motion command through a missed frame.
                reason = "identity_uncertain" if people and self.profile_name else "target_or_depth_missing"
                self.publish_stop(reason)
                timeout_s = float(self.settings["runtime"]["reacquire_timeout_s"])
                if self.active_track_id is not None and (
                    not self.last_seen_at or now - self.last_seen_at > timeout_s
                ):
                    self.active_track_id = None
                if self.was_tracking and now - self.last_seen_at > timeout_s:
                    self.voice.play("target_lost")
                    self.was_tracking = False

            if safety_stop and target_data is None:
                self.publish_command(0.0, 0.0)
                self.controller.reset()
            self.publish_perception(
                positions, safety_stop, safety_decision.nearest, motion_requested
            )

            self.frame_count += 1
            elapsed = now - self.last_frame_at
            if elapsed > 0:
                instant = 1.0 / elapsed
                self.fps = 0.15 * instant + 0.85 * self.fps if self.fps else instant
            self.last_frame_at = now
            self.publish_debug_image(color, people, target, target_data, vx, wz)

        self.publish_stop("normal_exit")

    def shutdown(self) -> None:
        try:
            for _ in range(3):
                self.publish_command(0.0, 0.0)
                time.sleep(0.03)
        except Exception:
            pass
        try:
            self.pipeline.stop()
        except Exception:
            pass


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mini Pi+ RGB-D person follower")
    parser.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "config.yaml"))
    parser.add_argument(
        "--enable-motion", action="store_true",
        help="publish commands to /cmd_vel_follow; absent by default for safety",
    )
    parser.add_argument("--duration", type=float, default=0.0, help="stop after N seconds (0=forever)")
    parser.add_argument("--profile", default=None, help="enrolled appearance profile name")
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args(rospy.myargv(argv=sys.argv)[1:])
    with open(args.config, "r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)
    follower = PersonFollower(settings, args.enable_motion, args.duration, args.profile)
    follower.run()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (rospy.ROSInterruptException, KeyboardInterrupt):
        sys.exit(0)
