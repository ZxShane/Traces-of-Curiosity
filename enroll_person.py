#!/usr/bin/env python3
"""Voice-guided, motor-independent person appearance enrollment."""

import argparse
import os
import sys
import time
from typing import Dict, List

import cv2
import numpy as np
import pyrealsense2 as rs
import torch
import yaml
from ultralytics import YOLO

from appearance import AppearanceEncoder, person_crop, save_profile
from enrollment_lock import choose_enrollment_candidate, guidance_prompt_for_problem
from head_pitch import HeadPitchController
from vision_compat import ensure_torchvision_nms
from voice_prompts import VoicePrompts


STAGES = [
    ("front", "front"),
    ("left", "left"),
    ("right", "right"),
    ("back", "back"),
]


class StageTimeout(RuntimeError):
    """A recoverable stage timeout that carries already captured samples."""

    def __init__(self, stage_name, features, last_problem, required):
        self.features = list(features)
        self.last_problem = last_problem
        super().__init__(
            "stage '{}' paused: collected {}/{} samples; last_problem={}".format(
                stage_name, len(features), required, last_problem or "unknown"
            )
        )


class GuidedEnrollment:
    def __init__(self, settings: Dict, profile_name: str, voice_enabled: bool, head_motion: str):
        self.settings = settings
        self.profile_name = profile_name
        self.voice = VoicePrompts(enabled=voice_enabled)
        self.head = HeadPitchController(settings.get("head_pitch", {}), head_motion)
        ensure_torchvision_nms()
        self.detector = YOLO(os.path.expanduser(settings["detector"]["model"]))
        self.encoder = AppearanceEncoder(settings["reid"]["model"])
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        camera = settings["camera"]
        if str(camera.get("serial", "")).strip():
            cfg.enable_device(str(camera["serial"]))
        cfg.enable_stream(
            rs.stream.depth, int(camera["width"]), int(camera["height"]),
            rs.format.z16, int(camera["fps"]),
        )
        cfg.enable_stream(
            rs.stream.color, int(camera["width"]), int(camera["height"]),
            rs.format.bgr8, int(camera["fps"]),
        )
        profile = self.pipeline.start(cfg)
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)
        for _ in range(int(camera.get("warmup_frames", 15))):
            self.pipeline.wait_for_frames(3000)
        self.identity_features = []

    def detect_people(self, image: np.ndarray) -> List[Dict]:
        detector = self.settings["detector"]
        result = self.detector.predict(
            image, classes=[0], conf=float(detector["confidence"]),
            iou=float(detector["iou"]), imgsz=int(detector["image_size"]),
            device=self.device, half=bool(detector.get("half", True) and torch.cuda.is_available()),
            verbose=False,
        )[0]
        if result.boxes is None:
            return []
        people = []
        for box, confidence in zip(
            result.boxes.xyxy.detach().cpu().numpy(),
            result.boxes.conf.detach().cpu().numpy(),
        ):
            people.append({
                "box": tuple(float(value) for value in box),
                "confidence": float(confidence),
            })
        return people

    def valid_sample(self, image: np.ndarray, depth_m: np.ndarray, person: Dict):
        enroll = self.settings["enrollment"]
        height, width = image.shape[:2]
        x1, y1, x2, y2 = person["box"]
        center_offset = abs(((x1 + x2) * 0.5 / float(width)) - 0.5)
        if center_offset > float(enroll.get("center_zone_half_width_ratio", 0.22)):
            return None, None, "outside_enrollment_zone"
        cx, cy = int((x1 + x2) / 2), int(y1 + 0.45 * (y2 - y1))
        radius = 12
        roi = depth_m[max(0, cy-radius):min(height, cy+radius),
                      max(0, cx-radius):min(width, cx+radius)]
        valid = roi[np.isfinite(roi) & (roi > 0)]
        if valid.size < 20:
            return None, None, "depth_missing"
        distance = float(np.median(valid))
        if distance < float(enroll["min_distance_m"]):
            return None, distance, "distance_too_close"
        if distance > float(enroll["max_distance_m"]):
            return None, distance, "distance_too_far"
        if (y2 - y1) / float(height) < float(enroll["min_box_height_ratio"]):
            return None, distance, "person_too_small"
        # Reject strongly clipped bodies because their embeddings are inconsistent.
        if x1 < 3 or y1 < 3 or x2 > width - 3 or y2 > height - 3:
            return None, distance, "person_clipped"
        crop = person_crop(image, person["box"])
        return self.encoder.encode(crop), distance, "ok"

    def collect_stage(self, stage_name: str, prompt_name: str, initial_features=None) -> np.ndarray:
        enroll = self.settings["enrollment"]
        required = int(enroll["samples_per_stage"])
        deadline = time.monotonic() + float(enroll["max_stage_time_s"])
        not_before = time.monotonic() + float(enroll["stage_duration_s"])
        features = list(initial_features or [])
        last_capture = 0.0
        last_problem = ""
        self.voice.play(prompt_name, min_repeat_interval_s=0.0)
        time.sleep(0.7)
        self.head.start_stage()

        while time.monotonic() < deadline:
            self.head.update()
            frames = self.align.process(self.pipeline.wait_for_frames(3000))
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue
            image = np.asanyarray(color_frame.get_data())
            depth_m = np.asanyarray(depth_frame.get_data()).astype(np.float32) * self.depth_scale
            now = time.monotonic()
            if len(features) >= required:
                if now >= not_before:
                    self.voice.play("stage_done", min_repeat_interval_s=0.0)
                    return np.stack(features[:required]).astype(np.float32)
                continue
            if now - last_capture < 0.22:
                continue
            people = self.detect_people(image)
            candidates = []
            reasons = []
            for person in people:
                feature, distance, reason = self.valid_sample(image, depth_m, person)
                reasons.append(reason)
                if feature is not None:
                    x1, _, x2, _ = person["box"]
                    candidates.append({
                        "person": person,
                        "feature": feature,
                        "distance_m": distance,
                        "center_offset": abs(((x1 + x2) * 0.5 / image.shape[1]) - 0.5),
                    })
            selected, reason, similarity = choose_enrollment_candidate(
                candidates,
                self.identity_features,
                float(enroll.get("lock_min_similarity", 0.58)),
                float(enroll.get("lock_min_margin", 0.04)),
                float(enroll.get("initial_center_tolerance_ratio", 0.10)),
            )
            if selected is None:
                if not people:
                    last_problem = "no_person"
                elif len(people) > 1:
                    last_problem = "passerby_pause:" + reason
                    self.voice.play("passer_paused", min_repeat_interval_s=6.0)
                else:
                    last_problem = reasons[0] if reasons else reason
                    prompt = guidance_prompt_for_problem(last_problem)
                    if prompt is not None:
                        self.voice.play(prompt, min_repeat_interval_s=4.0)
                continue
            feature = selected["feature"]
            features.append(feature)
            self.identity_features.append(feature)
            last_capture = now
            suffix = "" if similarity is None else " similarity={:.3f}".format(similarity)
            ignored = max(0, len(people) - 1)
            print(
                "ENROLL_STAGE {} {}/{} ignored_people={}{}".format(
                    stage_name, len(features), required, ignored, suffix
                ),
                flush=True,
            )
            if len(features) >= required and now >= not_before:
                self.voice.play("stage_done", min_repeat_interval_s=0.0)
                return np.stack(features[:required]).astype(np.float32)

        guidance_prompt = guidance_prompt_for_problem(last_problem)
        if guidance_prompt is not None:
            self.voice.play(guidance_prompt, min_repeat_interval_s=0.0)
        elif last_problem.startswith("passerby_pause"):
            self.voice.play("passer_paused", min_repeat_interval_s=0.0)
        else:
            self.voice.play("no_person", min_repeat_interval_s=0.0)
        raise StageTimeout(stage_name, features, last_problem, required)

    def run(self):
        self.voice.play("enroll_start", min_repeat_interval_s=0.0)
        stage_features = {}
        try:
            self.head.connect()
            for stage_name, prompt_name in STAGES:
                attempts = int(self.settings["enrollment"].get("max_stage_retries", 1)) + 1
                partial_features = []
                for attempt in range(attempts):
                    try:
                        stage_features[stage_name] = self.collect_stage(
                            stage_name, prompt_name, partial_features
                        )
                        break
                    except StageTimeout as error:
                        partial_features = error.features
                        if attempt + 1 >= attempts:
                            raise
                        print(
                            "ENROLL_RESUME {} attempt={} progress={}/{}".format(
                                stage_name, attempt + 2, len(partial_features),
                                int(self.settings["enrollment"]["samples_per_stage"]),
                            ),
                            flush=True,
                        )
            path = save_profile(
                self.settings["reid"]["profiles_dir"], self.profile_name, stage_features
            )
            self.voice.play("enroll_complete", min_repeat_interval_s=0.0)
            print("ENROLL_COMPLETE {}".format(path), flush=True)
            return path
        except Exception:
            self.voice.play("enroll_failed", min_repeat_interval_s=0.0)
            raise
        finally:
            try:
                self.head.close()
            finally:
                self.pipeline.stop()


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Voice-guided Mini Pi+ person enrollment")
    parser.add_argument("profile", nargs="?", default="owner")
    parser.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "config.yaml"))
    parser.add_argument("--no-voice", action="store_true")
    parser.add_argument(
        "--head-motion", choices=HeadPitchController.VALID_MODES, default="dry",
        help="off: no scan; dry: log pitch only; enabled: move only head_pitch_joint",
    )
    return parser.parse_args(argv)


def main():
    args = parse_args(sys.argv[1:])
    with open(args.config, "r", encoding="utf-8") as file:
        settings = yaml.safe_load(file)
    enrollment = GuidedEnrollment(
        settings, args.profile, not args.no_voice, args.head_motion
    )
    enrollment.run()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
