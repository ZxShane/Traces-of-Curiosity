#!/usr/bin/env python3
"""Unified museum coordinator: caption, tour state, proactive speech and memory."""

import argparse
import json
import os
import queue
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from inference_lock import InferenceLease
from cognitive_report import (
    build_cognitive_report, CloudCognitiveReportGenerator, CognitiveReportTask,
)
from exhibit_recognition import ExhibitMatch, ExhibitRecognizer
from head_gaze import HeadGazeController, YoloPoseGazeDetector
from interest_collaboration import (
    CloudInterestReviewer, CloudReviewTask, DialogueInterestGate, InterestCandidate,
    InterestGate, InterestPhotoStore,
)
from local_qwen_client import build_payload, parse_json_object, request_json, response_text
from museum_memory import MuseumMemory
from museum_state import ProactiveAction, TourStateMachine
from parent_portal import ParentPortalMoment, ParentPortalReport, ParentPortalUploader
from roadshow_callouts import RoadshowCalloutPolicy


class FrameWindow:
    def __init__(self, capacity: int = 90):
        self.capacity = max(4, int(capacity))
        self._lock = threading.Lock()
        self._latest: Optional[bytes] = None
        self._sequence = 0
        self._samples: List[Tuple[float, bytes]] = []
        self._history: List[Tuple[float, bytes]] = []

    def update(self, jpeg: bytes) -> None:
        if not jpeg:
            return
        with self._lock:
            self._latest = jpeg
            self._sequence += 1
            self._history.append((time.monotonic(), jpeg))
            self._history = self._history[-self.capacity:]

    def sample_latest(self, captured_at: float) -> bool:
        with self._lock:
            if self._latest is None:
                return False
            self._samples.append((captured_at, self._latest))
            self._samples = self._samples[-self.capacity:]
            return True

    def take_window(self, since: float) -> List[Tuple[float, bytes]]:
        with self._lock:
            return [(stamp, jpeg) for stamp, jpeg in self._samples if stamp >= since]

    def latest(self) -> Optional[bytes]:
        with self._lock:
            return self._latest

    def recent(self, count: int = 6, seconds: float = 4.0) -> List[Tuple[float, bytes]]:
        now = time.monotonic()
        with self._lock:
            values = [item for item in self._history if item[0] >= now - seconds]
        if not values:
            return []
        count = max(1, int(count))
        if len(values) <= count:
            return values
        import numpy as np
        indexes = np.linspace(0, len(values) - 1, count, dtype=int)
        return [values[int(index)] for index in indexes]


class ExhibitObservationPolicy:
    """Debounce YOLO retrieval so one noisy frame never triggers narration."""

    def __init__(self, confirm_frames: int = 3, absent_frames: int = 3):
        self.confirm_frames = max(1, int(confirm_frames))
        self.absent_frames = max(1, int(absent_frames))
        self.candidate_id: Optional[str] = None
        self.candidate_count = 0
        self.absent_count = 0
        self.current_id: Optional[str] = None

    def update(self, exhibit_id: Optional[str]) -> Tuple[Optional[str], bool, bool]:
        value = str(exhibit_id or "").strip() or None
        acquired = False
        lost = False
        if value is None:
            self.candidate_id = None
            self.candidate_count = 0
            self.absent_count += 1
            if self.current_id and self.absent_count >= self.absent_frames:
                self.current_id = None
                lost = True
            return self.current_id, acquired, lost
        self.absent_count = 0
        if value == self.candidate_id:
            self.candidate_count += 1
        else:
            self.candidate_id = value
            self.candidate_count = 1
        if self.candidate_count >= self.confirm_frames and value != self.current_id:
            self.current_id = value
            acquired = True
        return self.current_id, acquired, lost


def _thumbnail(jpeg: bytes):
    import cv2
    import numpy as np

    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("无法解码摄像头 JPEG")
    return cv2.resize(image, (64, 36), interpolation=cv2.INTER_AREA)


def select_keyframes(
    frames: List[Tuple[float, bytes]], max_frames: int = 4, difference_threshold: float = 6.0
) -> List[Tuple[float, bytes]]:
    if not frames:
        return []
    import numpy as np

    selected = [frames[0]]
    last_thumb = _thumbnail(frames[0][1])
    for frame in frames[1:]:
        thumb = _thumbnail(frame[1])
        difference = float(np.mean(np.abs(thumb.astype(np.int16) - last_thumb.astype(np.int16))))
        if difference >= difference_threshold:
            selected.append(frame)
            last_thumb = thumb
    if selected[-1][0] != frames[-1][0]:
        selected.append(frames[-1])
    if len(selected) <= max_frames:
        return selected
    indexes = np.linspace(0, len(selected) - 1, max_frames, dtype=int)
    return [selected[int(index)] for index in indexes]


def event_prompt(
    catalog: Dict[str, Any], duration: float, recognition: Optional[ExhibitMatch] = None
) -> str:
    catalog_text = json.dumps(catalog, ensure_ascii=False)
    if recognition is None:
        recognition_text = "轻量视觉特征检索不可用，只能保守参考展馆目录。"
    elif not recognition.accepted:
        recognition_text = "轻量视觉匹配不确定（{}），exhibit_id必须为null。".format(
            recognition.reason
        )
    else:
        recognition_text = "轻量视觉候选：{}。exhibit_id只能从这些候选ID中选择或为null。".format(
            json.dumps([candidate.__dict__ for candidate in recognition.candidates], ensure_ascii=False)
        )
    return """这些图片按时间顺序来自机器人最近约{:.0f}秒的摄像头画面。
请客观判断可见事件，并结合展馆目录识别当前展区和展品。无法确定时对应ID必须为null，
不要杜撰。不要通过外貌猜测年龄、身份或情绪；child_present只表示画面中是否存在
正在参观的目标儿童，child_facing_exhibit只根据身体朝向作保守判断。兴趣只能根据持续观察、
指向、靠近、重复返回或明确互动等可见行为判断，不能根据表情猜测；一次路过应给低分。

展馆目录：{}

轻量视觉检索结果：{}

只输出JSON：
{{
  "caption":"简洁中文事件描述",
  "zone_id":null,
  "exhibit_id":null,
  "child_present":false,
  "child_facing_exhibit":false,
  "engagement_cues":[],
  "interest_score":0.0,
  "interest_subject":"若有充分证据，填写具体感兴趣对象，否则为空",
  "interest_reasons":[],
  "interest_frame_index":-1,
  "suggested_narration":"若适合主动讲解则给出不超过70字中文，否则为空",
  "suggested_question":"若适合向儿童提问则给出一句自然问题，否则为空",
  "salience":0.5
}}""".format(duration, catalog_text, recognition_text)


def preference_prompt(events: List[Dict[str, Any]]) -> str:
    view = [
        {"event_id": item["event_id"], "caption": item["caption"],
         "speech_transcript": item["speech_transcript"], "exhibit_id": item["exhibit_id"]}
        for item in events
    ]
    return """请从本次参观事件中保守提取儿童明确表达或由多条证据支持的偏好。
一次停留或一次看向展品不足以断言长期偏好；证据不足必须返回空数组。
不要推断敏感属性、性格或情绪。只输出JSON：
{{"preferences":[{{"statement":"例如：孩子明确表示喜欢恐龙", "category":"preference",
"confidence":0.8, "evidence_event_ids":["event_xxx"]}}]}}
事件：{}""".format(json.dumps(view, ensure_ascii=False))


class MuseumAssistant:
    def __init__(self, config: Dict[str, Any]):
        import rospy
        from sensor_msgs.msg import CompressedImage
        from std_msgs.msg import String

        self.rospy = rospy
        self.String = String
        self.config = config
        self.stop_event = threading.Event()
        self.frames = FrameWindow(capacity=int(config["caption"].get("buffer_frames", 90)))
        self.state = TourStateMachine(config["policy"], config.get("catalog", {}))
        self.memory = MuseumMemory(Path(config["memory"]["database"]).expanduser())
        self.visit_id = self.memory.start_visit({"source": "museum_assistant"})
        self.last_safety_alert = 0.0
        self.last_odometry_at = 0.0
        self.odometry_moving = False
        self.event_count = 0
        self.target_track_id: Optional[int] = None
        self.last_target_seen = 0.0
        self.target_visible_since = 0.0
        self._last_keyframes: List[Tuple[float, bytes]] = []
        interest_cfg = dict(config.get("interest", {}))
        self.interest_enabled = bool(interest_cfg.get("enabled", True))
        self.require_media_consent = bool(interest_cfg.get("require_media_consent", True))
        self.media_consent = not self.require_media_consent
        self.interest_gate = InterestGate(interest_cfg)
        self.dialogue_interest_gate = DialogueInterestGate(interest_cfg)
        self.dialogue_interest_signals: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=20)
        self.dialogue_window: List[Dict[str, Any]] = []
        self.pending_interest_windows: Dict[str, Dict[str, Any]] = {}
        photo_dir = Path(str(interest_cfg.get(
            "photo_dir", "~/Desktop/zhaoxian/memory/interest_photos"
        ))).expanduser()
        self.interest_photos = InterestPhotoStore(photo_dir)
        self.cloud_reviewer = CloudInterestReviewer(dict(config.get("cloud_interest", {})))
        self.parent_portal = ParentPortalUploader(
            dict(config.get("parent_portal", {})), logger=rospy
        )
        self.last_parent_report_at = 0.0
        self.report_generator = CloudCognitiveReportGenerator(
            dict(config.get("cognitive_report", {}))
        )
        self.exhibit_recognizer = None
        recognition_cfg = dict(config.get("exhibit_recognition", {}))
        if bool(recognition_cfg.get("enabled", False)):
            index_path = Path(str(recognition_cfg.get("index", ""))).expanduser()
            if not index_path.is_absolute():
                index_path = Path(config.get("_config_dir", ".")) / index_path
            recognition_cfg["index"] = str(index_path)
            if index_path.is_file():
                try:
                    self.exhibit_recognizer = ExhibitRecognizer(recognition_cfg)
                except Exception as exc:
                    rospy.logwarn("Exhibit recognizer unavailable: %s", exc)
            else:
                rospy.logwarn("Exhibit feature index missing: %s", index_path)
        observer_cfg = dict(config.get("observer", {}))
        self.observer_interval = max(0.5, float(observer_cfg.get("detect_interval_seconds", 1.5)))
        self.gaze_interval = max(0.12, float(observer_cfg.get("gaze_interval_seconds", 0.25)))
        self.observation_policy = ExhibitObservationPolicy(
            int(observer_cfg.get("confirm_frames", 3)),
            int(observer_cfg.get("absent_frames", 3)),
        )
        self.last_observation_at = 0.0
        self.last_gaze_at = 0.0
        self.last_gaze_state = ""
        self.last_semantic_attempt = 0.0
        roadshow_cfg = dict(config.get("roadshow", {}))
        self.roadshow = RoadshowCalloutPolicy(roadshow_cfg)
        self.roadshow_speech_ttl = max(
            3.0, float(roadshow_cfg.get("speech_ttl_seconds", 12.0))
        )
        self.perception_moving_until = 0.0
        self.commanded_moving_until = 0.0
        head_cfg = dict(config.get("social_gaze", config.get("head_scan", {})))
        if not head_cfg:
            head_cfg = {
                "topic": "/pi_plus_absolute",
                "yaw_limit_deg": 45.0,
                "pitch_down_deg": -25.0,
                "pitch_up_deg": 35.0,
                "max_engagement_seconds": 20.0,
                "avert_seconds": 4.0,
                "publish_hz": 5.0,
            }
        head_mode = str(os.environ.get(
            "XIAOPAI_HEAD_SCAN_MODE", head_cfg.get("mode", "dry")
        )).strip().lower()
        self.head = HeadGazeController(head_cfg, head_mode)
        try:
            self.head.connect()
        except Exception as exc:
            rospy.logwarn("Head observation unavailable; continuing without head commands: %s", exc)
            self.head = HeadGazeController(head_cfg, "off")
            self.head.connect()
        self.gaze_detector = None
        pose_model = Path(str(observer_cfg.get(
            "pose_model", "~/Desktop/zhaoxian/models/yolo11n-pose.pt"
        ))).expanduser()
        if pose_model.is_file():
            try:
                self.gaze_detector = YoloPoseGazeDetector(
                    str(pose_model), int(observer_cfg.get("pose_image_size", 320)),
                    float(observer_cfg.get("face_keypoint_confidence", 0.35)),
                )
            except Exception as exc:
                rospy.logwarn("YOLO pose gaze unavailable; random head behavior only: %s", exc)
        else:
            rospy.logwarn("YOLO pose model missing; random head behavior only: %s", pose_model)
        self.speech_pub = rospy.Publisher(config["topics"]["speech_request"], String, queue_size=10)
        self.status_pub = rospy.Publisher(config["topics"]["status"], String, queue_size=1, latch=True)
        self.image_sub = rospy.Subscriber(
            config["topics"]["image"], CompressedImage,
            lambda message: self.frames.update(bytes(message.data)), queue_size=1, buff_size=2 ** 22,
        )
        self.perception_sub = rospy.Subscriber(
            config["topics"]["perception"], String, self._on_perception, queue_size=1
        )
        self.zone_sub = rospy.Subscriber(
            config["topics"]["zone_hint"], String,
            lambda message: self.state.apply_zone_hint(message.data.strip()), queue_size=1,
        )
        self.consent_sub = rospy.Subscriber(
            str(interest_cfg.get("consent_topic", "/museum/media_consent")),
            String, self._on_media_consent, queue_size=1,
        )
        self.dialogue_interest_sub = rospy.Subscriber(
            str(config["topics"].get("dialogue_interest", "/museum/interest_signal")),
            String, self._on_dialogue_interest, queue_size=10,
        )
        self.odom_sub = None
        odometry_topic = str(config["topics"].get("odometry", "")).strip()
        if odometry_topic:
            try:
                from nav_msgs.msg import Odometry
                self.odom_sub = rospy.Subscriber(
                    odometry_topic, Odometry, self._on_odometry, queue_size=1
                )
            except ImportError:
                rospy.logwarn("nav_msgs unavailable; safety speech will use commanded motion only")
        self.cmd_vel_sub = None
        command_velocity_topic = str(
            config["topics"].get("command_velocity", "/cmd_vel")
        ).strip()
        if command_velocity_topic:
            try:
                from geometry_msgs.msg import Twist
                self.cmd_vel_sub = rospy.Subscriber(
                    command_velocity_topic, Twist, self._on_command_velocity, queue_size=1
                )
            except ImportError:
                rospy.logwarn("geometry_msgs unavailable; roadshow roaming needs /odom")

    def _publish_status(self, state: str, **extra: Any) -> None:
        payload = {"state": state, "visit_id": self.visit_id,
                   "zone_id": self.state.zone_id, "exhibit_id": self.state.exhibit_id}
        payload.update(extra)
        self.status_pub.publish(self.String(data=json.dumps(payload, ensure_ascii=False)))

    def _request_speech(
        self, action: ProactiveAction, expires_in_seconds: Optional[float] = None,
    ) -> None:
        payload = {"text": action.text, "kind": action.kind, "priority": action.priority,
                   "zone_id": action.zone_id, "exhibit_id": action.exhibit_id,
                   "created_at": datetime.now(timezone.utc).isoformat()}
        if expires_in_seconds is not None:
            payload["expires_at_unix"] = time.time() + max(1.0, float(expires_in_seconds))
        self.speech_pub.publish(self.String(data=json.dumps(payload, ensure_ascii=False)))

    def _is_roaming(self, now: float) -> bool:
        odometry_fresh = now - self.last_odometry_at <= 1.0
        moving = (
            (odometry_fresh and self.odometry_moving)
            or now < self.perception_moving_until
            or now < self.commanded_moving_until
        )
        return bool(moving and self.state.exhibit_id is None)

    def _update_roadshow_callout(self, now: float, person_facing_camera: bool) -> None:
        action = self.roadshow.update(
            now, self._is_roaming(now), bool(person_facing_camera)
        )
        if action is None:
            return
        self._request_speech(
            ProactiveAction(action.kind, action.text, action.priority,
                            self.state.zone_id, self.state.exhibit_id),
            expires_in_seconds=self.roadshow_speech_ttl,
        )
        self._publish_status(
            "roadshow_callout", kind=action.kind,
            person_facing_camera=bool(person_facing_camera), text=action.text,
        )

    def _update_social_gaze(self, now: float) -> None:
        target = None
        jpeg = self.frames.latest()
        if jpeg is not None and self.gaze_detector is not None:
            try:
                target = self.gaze_detector.detect(jpeg)
            except Exception as exc:
                self.rospy.logwarn_throttle(10.0, "YOLO pose gaze failed: %s", exc)
        state = self.head.update(now, target)
        self._update_roadshow_callout(now, target is not None)
        if state != self.last_gaze_state:
            self.last_gaze_state = state
            self._publish_status(
                "head_gaze", behavior=state, person_facing_camera=target is not None,
                target_x=round(target.x, 3) if target is not None else None,
                target_y=round(target.y, 3) if target is not None else None,
            )

    def _observe_scene(self, now: float) -> None:
        jpeg = self.frames.latest()
        if jpeg is None or self.exhibit_recognizer is None:
            self._publish_status("searching_exhibit", reason="no_frame_or_index")
            return
        try:
            match = self.exhibit_recognizer.match_jpeg(jpeg, self.state.zone_id)
        except Exception as exc:
            self.rospy.logwarn_throttle(10.0, "Exhibit observation failed: %s", exc)
            match = None
        detected_id = (
            match.best.exhibit_id
            if match is not None and match.accepted and match.best is not None else None
        )
        stable_id, acquired, lost = self.observation_policy.update(detected_id)
        if stable_id is None:
            if lost:
                self.state.exhibit_id = None
                self.memory.update_location(self.visit_id, self.state.zone_id, None)
            self._publish_status(
                "searching_exhibit",
                recognition_reason=match.reason if match is not None else "recognition_error",
            )
            return

        exhibit = dict(self.config.get("catalog", {}).get("exhibits", {}).get(stable_id, {}))
        zone_id = str(exhibit.get("zone_id") or self.state.zone_id or "").strip() or None
        self.state.zone_id = zone_id
        self.state.exhibit_id = stable_id
        if acquired:
            self.state.exhibit_since = now
        self.memory.update_location(self.visit_id, zone_id, stable_id)
        self._publish_status(
            "exhibit_visible", exhibit_id=stable_id,
            similarity=round(float(match.best.similarity), 4) if match and match.best else None,
        )
        if not acquired or stable_id in self.state.explained:
            return
        cooldown = float(self.config.get("policy", {}).get("proactive_cooldown_seconds", 45.0))
        if now - self.state.last_proactive_at < cooldown:
            return
        intro = str(exhibit.get("intro") or "").strip()
        if not intro:
            return
        self.state.explained.add(stable_id)
        self.state.last_proactive_at = now
        action = ProactiveAction("explain", intro, 30, zone_id, stable_id)
        event_id = self.memory.add_event(
            self.visit_id, intro, "exhibit_introduction",
            zone_id=zone_id, exhibit_id=stable_id, salience=0.9,
            evidence={
                "trigger": "exhibit_detected",
                "recognition_reason": match.reason if match is not None else "",
                "similarity": float(match.best.similarity) if match and match.best else None,
            },
        )
        self.memory.update_progress(
            self.visit_id, stable_id, 1, True,
            dwell_seconds=self.state.dwell_seconds(now),
        )
        self._request_speech(action)
        self._publish_status("exhibit_introduction", event_id=event_id, exhibit_id=stable_id)
        self.event_count += 1
        self._extract_semantic_memory()
        self._submit_parent_report()

    def _on_odometry(self, message) -> None:
        twist = message.twist.twist
        self.odometry_moving = (
            abs(float(twist.linear.x)) > 0.03 or abs(float(twist.linear.y)) > 0.03
            or abs(float(twist.angular.z)) > 0.05
        )
        self.last_odometry_at = time.monotonic()

    def _on_command_velocity(self, message) -> None:
        moving = (
            abs(float(message.linear.x)) > 0.03
            or abs(float(message.linear.y)) > 0.03
            or abs(float(message.angular.z)) > 0.05
        )
        self.commanded_moving_until = time.monotonic() + 1.0 if moving else 0.0

    def _on_perception(self, message) -> None:
        try:
            data = json.loads(message.data)
        except (TypeError, ValueError):
            return
        now = time.monotonic()
        if bool(data.get("robot_moving", False)):
            self.perception_moving_until = now + 1.0
        target = next(
            (person for person in data.get("people", []) if bool(person.get("is_target", False))),
            None,
        )
        if target is not None:
            if self.target_visible_since <= 0.0:
                self.target_visible_since = now
            try:
                self.target_track_id = int(target.get("track_id"))
            except (TypeError, ValueError):
                self.target_track_id = None
            self.last_target_seen = now
        else:
            self.target_visible_since = 0.0
        if not bool(data.get("safety_stop", False)):
            return
        odometry_fresh = now - self.last_odometry_at <= 1.0
        robot_moving = bool(data.get("robot_moving", False)) or (
            odometry_fresh and self.odometry_moving
        )
        if bool(self.config["safety"].get("speak_only_while_moving", True)) and not robot_moving:
            return
        cooldown = float(self.config["safety"].get("alert_cooldown_seconds", 5.0))
        if now - self.last_safety_alert < cooldown:
            return
        self.last_safety_alert = now
        self._request_speech(ProactiveAction(
            "safety", str(self.config["safety"].get("speech", "前方有人，请稍等。")), 0,
            self.state.zone_id, self.state.exhibit_id,
        ))

    def _on_media_consent(self, message) -> None:
        value = str(message.data).strip().lower()
        if value.startswith("{"):
            try:
                value = str(json.loads(value).get("granted", False)).lower()
            except (TypeError, ValueError):
                value = "false"
        self.media_consent = value in {"1", "true", "yes", "on", "granted", "同意"}
        self._publish_status("media_consent", granted=self.media_consent)

    def _on_dialogue_interest(self, message) -> None:
        try:
            value = json.loads(message.data)
            if not isinstance(value, dict):
                return
            self.dialogue_interest_signals.put_nowait(value)
        except (TypeError, ValueError, queue.Full):
            return

    def _analyze_window(self, frames: List[Tuple[float, bytes]], duration: float) -> Dict[str, Any]:
        keyframes = select_keyframes(
            frames, int(self.config["caption"]["max_keyframes"]),
            float(self.config["caption"]["difference_threshold"]),
        )
        if not keyframes:
            raise RuntimeError("caption 窗口没有可用画面")
        recognition = None
        if self.exhibit_recognizer is not None:
            recognition = self.exhibit_recognizer.match_jpeg(
                keyframes[-1][1], self.state.zone_id
            )
        payload = build_payload(
            event_prompt(self.config.get("catalog", {}), duration, recognition),
            [item[1] for item in keyframes], model=str(self.config["qwen"]["model"]),
            max_tokens=int(self.config["qwen"]["event_max_tokens"]), temperature=0.1,
        )
        response = request_json(str(self.config["qwen"]["url"]), payload,
                                float(self.config["qwen"]["timeout_seconds"]))
        event = parse_json_object(response_text(response))
        self._last_keyframes = keyframes
        if recognition is not None:
            allowed_ids = {
                candidate.exhibit_id for candidate in recognition.candidates
            } if recognition.accepted else set()
            if str(event.get("exhibit_id") or "") not in allowed_ids:
                event["exhibit_id"] = None
            event["feature_match"] = {
                "accepted": recognition.accepted,
                "reason": recognition.reason,
                "margin": round(recognition.margin, 4),
                "candidates": [candidate.__dict__ for candidate in recognition.candidates],
            }
        event["keyframe_count"] = len(keyframes)
        return event

    def _capture_interest_if_needed(self, event: Dict[str, Any], event_id: str) -> None:
        if not self.interest_enabled or not self._last_keyframes:
            return
        recent_seconds = float(self.config.get("interest", {}).get("target_recent_seconds", 3.0))
        now = time.monotonic()
        target_recent = now - self.last_target_seen <= recent_seconds
        target_visible_seconds = (
            now - self.target_visible_since if self.target_visible_since > 0.0 else 0.0
        )
        candidate = self.interest_gate.evaluate(
            event, min(self.state.dwell_seconds(), target_visible_seconds),
            target_recent=target_recent,
        )
        if candidate is None:
            return
        if self.require_media_consent and not self.media_consent:
            self._publish_status(
                "interest_detected_no_photo", subject=candidate.subject,
                reason="media_consent_required",
            )
            return
        index = candidate.frame_index
        if index < 0 or index >= len(self._last_keyframes):
            index = len(self._last_keyframes) - 1
        jpeg = self._last_keyframes[index][1]
        self._store_interest_photo(
            candidate, event_id, jpeg,
            {"caption": str(event.get("caption") or ""), "source": "visual"},
        )

    def _store_interest_photo(
        self, candidate: InterestCandidate, event_id: str, jpeg: bytes,
        extra_context: Dict[str, Any],
    ) -> None:
        captured_at = datetime.now(timezone.utc)
        photo_path = self.interest_photos.save(jpeg, captured_at)
        self.interest_gate.mark_captured(candidate.exhibit_id)
        cloud_status = "pending" if self.cloud_reviewer.enabled else "edge_only"
        moment_id = self.memory.add_interest_moment(
            self.visit_id, event_id, captured_at.isoformat(), candidate.exhibit_id,
            candidate.subject, candidate.score, candidate.reasons, str(photo_path),
            self.target_track_id, cloud_status,
        )
        context = {
            "visit_id": self.visit_id, "event_id": event_id,
            "exhibit_id": candidate.exhibit_id, "subject": candidate.subject,
            "edge_score": candidate.score, "reasons": candidate.reasons,
            "target_track_id": self.target_track_id,
        }
        context.update(extra_context)
        if self.cloud_reviewer.enabled and not self.cloud_reviewer.submit(
            CloudReviewTask(moment_id, jpeg, context)
        ):
            self.memory.update_interest_review(
                moment_id, "queue_full", 0.0, candidate.subject,
                "云端复核队列已满，照片保留在本地", "",
            )
        self._publish_status(
            "interest_photo_saved", moment_id=moment_id, subject=candidate.subject,
            edge_score=round(candidate.score, 3), cloud_status=cloud_status,
        )

    def _drain_dialogue_interest(self) -> None:
        while True:
            try:
                signal_value = self.dialogue_interest_signals.get_nowait()
            except queue.Empty:
                return
            exhibit_id = self.state.exhibit_id
            exhibit = dict(self.config.get("catalog", {}).get("exhibits", {}).get(exhibit_id, {})) \
                if exhibit_id else {}
            candidate = self.dialogue_interest_gate.evaluate(
                signal_value, exhibit_id, str(exhibit.get("name") or "")
            )
            signal_value["received_at"] = datetime.now(timezone.utc).isoformat()
            signal_value["edge_candidate"] = None if candidate is None else {
                "subject": candidate.subject, "score": candidate.score,
                "reasons": candidate.reasons,
            }
            self.dialogue_window.append(signal_value)
            self.dialogue_window = self.dialogue_window[-20:]
            event_id = str(signal_value.get("event_id") or "").strip()
            if event_id:
                frames = self.frames.recent(count=6, seconds=4.0)
                event = {
                    "caption": "孩子说：{}".format(str(signal_value.get("transcript") or "")),
                    "exhibit_id": exhibit_id,
                    "interest_score": candidate.score if candidate is not None else 0.0,
                    "interest_subject": candidate.subject if candidate is not None else "",
                    "interest_reasons": candidate.reasons if candidate is not None else [],
                }
                self._submit_interest_window(event, event_id, frames)

    def _submit_interest_window(
        self, event: Dict[str, Any], event_id: str,
        keyframes: List[Tuple[float, bytes]],
    ) -> None:
        dialogues = self.dialogue_window
        self.dialogue_window = []
        if not self.interest_enabled or not keyframes:
            return
        if self.require_media_consent and not self.media_consent:
            self._publish_status("interest_window_skipped", reason="media_consent_required")
            return
        if not self.cloud_reviewer.enabled:
            self._publish_status("interest_window_skipped", reason="cloud_review_disabled")
            return
        exhibit_id = str(event.get("exhibit_id") or self.state.exhibit_id or "").strip() or None
        transcript_query = " ".join(
            str(item.get("transcript") or "") for item in dialogues
        ).strip()
        memory_context = self.memory.retrieve_interest_context(
            self.visit_id, exhibit_id,
            "{} {}".format(str(event.get("caption") or ""), transcript_query),
            limit=int(self.config.get("cloud_interest", {}).get("memory_context_events", 8)),
        )
        edge_scores = [
            float(item["edge_candidate"]["score"])
            for item in dialogues if item.get("edge_candidate")
        ]
        edge_score = max([float(event.get("interest_score", 0.0))] + edge_scores)
        subject = str(event.get("interest_subject") or "").strip()
        if not subject and exhibit_id:
            exhibit = self.config.get("catalog", {}).get("exhibits", {}).get(exhibit_id, {})
            subject = str(exhibit.get("name") or "").strip()
        review_id = "window_" + event_id
        context = {
            "source": "event_triggered_dialogue",
            "duration_seconds": 4.0,
            "visit_id": self.visit_id, "event_id": event_id,
            "zone_id": self.state.zone_id, "exhibit_id": exhibit_id,
            "subject": subject, "edge_score": edge_score,
            "visual_event": event, "dialogues": dialogues,
            "retrieved_memory": memory_context,
            "target_track_id": self.target_track_id,
            "decision_instruction": "请独立决定是否感兴趣；端侧分数只作参考，不是结论。",
        }
        images = [jpeg for _, jpeg in keyframes]
        self.pending_interest_windows[review_id] = {
            "event_id": event_id, "exhibit_id": exhibit_id or "dialogue_interest",
            "subject": subject, "edge_score": edge_score,
            "reasons": list(event.get("interest_reasons", [])),
            "images": images, "target_track_id": self.target_track_id,
        }
        if not self.cloud_reviewer.submit(CloudReviewTask(review_id, images, context)):
            self.pending_interest_windows.pop(review_id, None)
            self._publish_status("interest_window_deferred", reason="cloud_queue_full")
            return
        self._publish_status(
            "interest_window_pending", review_id=review_id,
            keyframe_count=len(images), dialogue_count=len(dialogues),
        )

    def _drain_cloud_reviews(self) -> None:
        delete_rejected = bool(
            self.config.get("interest", {}).get("delete_cloud_rejected", True)
        )
        for result in self.cloud_reviewer.drain():
            pending = self.pending_interest_windows.pop(result.moment_id, None)
            if pending is not None:
                if result.status != "confirmed":
                    self._publish_status(
                        "interest_window_review", review_id=result.moment_id,
                        cloud_status=result.status, confidence=round(result.confidence, 3),
                        interest_intent=result.interest_intent,
                        strong_evidence_count=result.strong_evidence_count,
                        reason=result.reason,
                    )
                    continue
                exhibit_id = str(pending["exhibit_id"])
                if not self.interest_gate.capture_allowed(exhibit_id):
                    self._publish_status(
                        "interest_window_review", review_id=result.moment_id,
                        cloud_status="duplicate_cooldown", confidence=round(result.confidence, 3),
                    )
                    continue
                images = list(pending["images"])
                index = result.frame_index
                if index < 0 or index >= len(images):
                    index = len(images) - 1
                captured_at = datetime.now(timezone.utc)
                photo_path = self.interest_photos.save(images[index], captured_at)
                self.interest_gate.mark_captured(exhibit_id)
                subject = result.subject or str(pending["subject"])
                moment_id = self.memory.add_interest_moment(
                    self.visit_id, str(pending["event_id"]), captured_at.isoformat(),
                    exhibit_id, subject, float(pending["edge_score"]),
                    list(pending["reasons"]), str(photo_path),
                    pending["target_track_id"], "confirmed",
                )
                self.memory.update_interest_review(
                    moment_id, "confirmed", result.confidence,
                    subject, result.reason, result.caption,
                )
                self._upload_parent_moment(
                    moment_id, photo_path, captured_at.isoformat(), exhibit_id,
                    subject, result.confidence, result.reason, result.caption,
                )
                self._submit_parent_report(force=True)
                self._publish_status(
                    "interest_photo_saved", moment_id=moment_id, subject=subject,
                    cloud_status="confirmed", confidence=round(result.confidence, 3),
                    interest_intent=result.interest_intent,
                    strong_evidence_count=result.strong_evidence_count,
                    selected_frame_index=index,
                )
                continue
            self.memory.update_interest_review(
                result.moment_id, result.status, result.confidence,
                result.subject, result.reason, result.caption,
            )
            row = self.memory.interest_moment(result.moment_id)
            if result.status == "confirmed" and row:
                self._upload_parent_moment(
                    result.moment_id, Path(str(row["photo_path"])),
                    str(row["captured_at"]), str(row["exhibit_id"]),
                    result.subject or str(row["subject"]), result.confidence,
                    result.reason, result.caption,
                )
            if result.status == "rejected" and delete_rejected and row:
                try:
                    Path(str(row["photo_path"])).unlink(missing_ok=True)
                except OSError as exc:
                    self.rospy.logwarn("Unable to delete rejected interest photo: %s", exc)
            self._publish_status(
                "interest_cloud_review", moment_id=result.moment_id,
                cloud_status=result.status, confidence=round(result.confidence, 3),
                subject=result.subject,
            )

    def _upload_parent_moment(
        self, moment_id: str, photo_path: Path, captured_at: str,
        exhibit_id: str, subject: str, confidence: float,
        reason: str, caption: str,
    ) -> None:
        if not self.parent_portal.enabled:
            return
        submitted = self.parent_portal.submit(ParentPortalMoment(
            moment_id=moment_id,
            photo_path=Path(photo_path),
            metadata={
                "visit_id": self.visit_id,
                "captured_at": captured_at,
                "exhibit_id": exhibit_id,
                "subject": subject,
                "summary": caption or reason,
                "reason": reason,
                "confidence": confidence,
            },
        ))
        if not submitted:
            self._publish_status("parent_portal_upload_deferred", moment_id=moment_id)

    def _submit_parent_report(self, force: bool = False) -> None:
        if not self.parent_portal.enabled:
            return
        interval = max(10.0, float(
            self.config.get("parent_portal", {}).get("report_min_interval_seconds", 30.0)
        ))
        now = time.monotonic()
        if not force and now - self.last_parent_report_at < interval:
            return
        memory = self.memory.visit_summary(self.visit_id)
        catalog = self.config.get("catalog", {})
        task = CognitiveReportTask(self.visit_id, memory, catalog)
        if self.report_generator.enabled:
            submitted = self.report_generator.submit(task)
        else:
            submitted = self.parent_portal.submit_report(ParentPortalReport(
                self.visit_id, build_cognitive_report(memory, catalog)
            ))
        if submitted:
            self.last_parent_report_at = now
        else:
            self._publish_status("parent_report_upload_deferred", visit_id=self.visit_id)

    def _drain_parent_reports(self) -> None:
        for result in self.report_generator.drain():
            submitted = self.parent_portal.submit_report(
                ParentPortalReport(result.visit_id, result.report)
            )
            self._publish_status(
                "parent_report_ready" if submitted else "parent_report_upload_deferred",
                visit_id=result.visit_id, report_status=result.status,
                reason=result.error,
            )

    def _save_event(self, event: Dict[str, Any], started_at: str, ended_at: str) -> str:
        zone_id = str(event.get("zone_id") or "").strip() or self.state.zone_id
        exhibit_id = str(event.get("exhibit_id") or "").strip() or None
        event_id = self.memory.add_event(
            self.visit_id, str(event.get("caption") or "画面中没有明显事件。"),
            "visual_caption", started_at, ended_at, zone_id=zone_id, exhibit_id=exhibit_id,
            salience=float(event.get("salience", 0.5)), evidence=event,
        )
        action = self.state.update(event)
        self.memory.update_location(self.visit_id, self.state.zone_id, self.state.exhibit_id)
        if self.state.exhibit_id:
            self.memory.update_progress(
                self.visit_id, self.state.exhibit_id,
                self.state.narration_step(self.state.exhibit_id),
                self.state.exhibit_id in self.state.explained,
                question_increment=1 if action and action.kind == "ask" else 0,
                dwell_seconds=self.state.dwell_seconds(),
            )
        if action:
            self._request_speech(action)
        return event_id

    def _extract_semantic_memory(self) -> None:
        """Derive semantic memory immediately after new episodic rows appear."""
        events = self.memory.pending_preference_events(
            int(self.config["memory"].get("semantic_batch", 6))
        )
        if not events:
            return
        with InferenceLease(blocking=False) as _lease:
            payload = build_payload(
                preference_prompt(events), [], model=str(self.config["qwen"]["model"]),
                max_tokens=int(self.config["qwen"]["preference_max_tokens"]), temperature=0.0,
            )
            response = request_json(str(self.config["qwen"]["url"]), payload,
                                    float(self.config["qwen"]["timeout_seconds"]))
            parsed = parse_json_object(response_text(response))
        self.memory.apply_preferences(
            [item["event_id"] for item in events], list(parsed.get("preferences", []))
        )

    def run(self) -> None:
        self._publish_status("ready", mode="event_driven")
        rate = self.rospy.Rate(10)
        while not self.rospy.is_shutdown() and not self.stop_event.is_set():
            now = time.monotonic()
            self._drain_cloud_reviews()
            self._drain_parent_reports()
            self._drain_dialogue_interest()
            if now - self.last_gaze_at >= self.gaze_interval:
                try:
                    self._update_social_gaze(now)
                except Exception as exc:
                    self.rospy.logwarn("Head gaze update failed: %s", exc)
                self.last_gaze_at = now
            if now - self.last_observation_at >= self.observer_interval:
                try:
                    self._observe_scene(now)
                except Exception as exc:
                    self.rospy.logerr("Scene observation failed: %s", exc)
                    self._publish_status("observer_error", reason=str(exc))
                self.last_observation_at = now
            if now - self.last_semantic_attempt >= 1.0:
                try:
                    self._extract_semantic_memory()
                except RuntimeError:
                    # Voice Q&A owns the local Qwen while a child is speaking.
                    pass
                except Exception as exc:
                    self.rospy.logwarn("Semantic memory deferred: %s", exc)
                self.last_semantic_attempt = now
            rate.sleep()

    def close(self) -> None:
        self.stop_event.set()
        try:
            self.head.close()
        except Exception as exc:
            self.rospy.logwarn("Unable to center head during shutdown: %s", exc)
        self.cloud_reviewer.close()
        self._drain_cloud_reviews()
        try:
            self.memory.finish_visit(self.visit_id)
            self._submit_parent_report(force=True)
            self.report_generator.close()
            self._drain_parent_reports()
            self.parent_portal.close()
        finally:
            self.memory.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="小派展馆参观助手")
    parser.add_argument("--config", default=str(Path(__file__).with_name("museum_config.yaml")))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        with Path(args.config).expanduser().open("r", encoding="utf-8") as source:
            config = yaml.safe_load(source)
        config["_config_dir"] = str(Path(args.config).expanduser().resolve().parent)
        import rospy
        rospy.init_node("museum_assistant", anonymous=False, disable_signals=True)
        assistant = MuseumAssistant(config)
        signal.signal(signal.SIGINT, lambda *_: assistant.stop_event.set())
        signal.signal(signal.SIGTERM, lambda *_: assistant.stop_event.set())
        try:
            assistant.run()
        finally:
            assistant.close()
        return 0
    except Exception as exc:
        print("错误：{}".format(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
