#!/usr/bin/env python3
"""Motor-independent RealSense preview with optional person/depth overlays."""

import argparse
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List

import cv2
import numpy as np
import pyrealsense2 as rs
import torch
import yaml
from ultralytics import YOLO

from vision_compat import ensure_torchvision_nms


INDEX_HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>小派摄像头</title>
<style>
body{margin:0;background:#111;color:#eee;font-family:system-ui;text-align:center}
h2{margin:14px 0 5px}.hint{color:#aaa;margin:0 0 12px}
img{max-width:96vw;max-height:82vh;border:1px solid #444;border-radius:8px}
</style></head><body><h2>小派摄像头实时画面</h2>
<p class="hint">绿色区域是人员录入区；关闭终端中的程序即可停止摄像头。</p>
<img id="preview" alt="等待摄像头画面">
<script>
const image = document.getElementById('preview');
function loadLatest() {
  image.onload = () => setTimeout(loadLatest, 0);
  image.onerror = () => setTimeout(loadLatest, 300);
  image.src = '/frame.jpg?t=' + Date.now();
}
loadLatest();
</script></body></html>"""


class FrameState:
    def __init__(self):
        self.condition = threading.Condition()
        self.jpeg = None
        self.version = 0
        self.stopped = False

    def update(self, jpeg: bytes):
        with self.condition:
            self.jpeg = jpeg
            self.version += 1
            self.condition.notify_all()

    def stop(self):
        with self.condition:
            self.stopped = True
            self.condition.notify_all()

    def latest(self):
        with self.condition:
            self.condition.wait_for(lambda: self.jpeg is not None or self.stopped, timeout=3.0)
            return self.jpeg, self.version


def make_handler(state: FrameState):
    class PreviewHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = INDEX_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/frame.jpg"):
                jpeg, version = state.latest()
                if jpeg is None:
                    self.send_error(503, "camera frame not ready")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpeg)))
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                self.send_header("Pragma", "no-cache")
                self.send_header("X-Frame-Version", str(version))
                self.end_headers()
                self.wfile.write(jpeg)
                return
            if self.path != "/stream.mjpg":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            version = -1
            try:
                while True:
                    with state.condition:
                        state.condition.wait_for(
                            lambda: state.version != version or state.stopped, timeout=2.0
                        )
                        if state.stopped:
                            return
                        jpeg = state.jpeg
                        version = state.version
                    if jpeg is None:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                    self.wfile.write("Content-Length: {}\r\n\r\n".format(len(jpeg)).encode())
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                return

        def log_message(self, _format, *_args):
            return

    return PreviewHandler


def detect_people(detector, image: np.ndarray, settings: Dict, device) -> List[Dict]:
    result = detector.predict(
        image,
        classes=[0],
        conf=float(settings["confidence"]),
        iou=float(settings["iou"]),
        imgsz=int(settings["image_size"]),
        device=device,
        half=bool(settings.get("half", True) and torch.cuda.is_available()),
        verbose=False,
    )[0]
    if result.boxes is None:
        return []
    return [
        {"box": tuple(float(value) for value in box), "confidence": float(confidence)}
        for box, confidence in zip(
            result.boxes.xyxy.detach().cpu().numpy(),
            result.boxes.conf.detach().cpu().numpy(),
        )
    ]


class DetectionWorker:
    """Run YOLO on only the newest pending image, never a backlog."""

    def __init__(self, detector, settings, device):
        self.detector = detector
        self.settings = settings
        self.device = device
        self.condition = threading.Condition()
        self.pending = None
        self.people = []
        self.fps = 0.0
        self.stopped = False
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def submit(self, image):
        with self.condition:
            # Replacing this slot is intentional: stale frames have no value.
            self.pending = image.copy()
            self.condition.notify()

    def snapshot(self):
        with self.condition:
            return list(self.people), self.fps

    def stop(self):
        with self.condition:
            self.stopped = True
            self.condition.notify_all()
        self.thread.join(timeout=3.0)

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.pending is not None or self.stopped)
                if self.stopped:
                    return
                image = self.pending
                self.pending = None
            started = time.monotonic()
            try:
                people = detect_people(self.detector, image, self.settings, self.device)
            except Exception as error:
                print("DETECTION_ERROR {}".format(error), flush=True)
                people = []
            elapsed = max(time.monotonic() - started, 1e-6)
            with self.condition:
                instant_fps = 1.0 / elapsed
                self.fps = instant_fps if self.fps == 0 else 0.8 * self.fps + 0.2 * instant_fps
                self.people = people


def person_distance(depth_m: np.ndarray, box) -> float:
    height, width = depth_m.shape
    x1, y1, x2, y2 = box
    cx = int(np.clip((x1 + x2) * 0.5, 0, width - 1))
    cy = int(np.clip(y1 + 0.45 * (y2 - y1), 0, height - 1))
    roi = depth_m[max(0, cy - 12):min(height, cy + 12),
                  max(0, cx - 12):min(width, cx + 12)]
    valid = roi[np.isfinite(roi) & (roi > 0)]
    return float(np.median(valid)) if valid.size >= 20 else float("nan")


def draw_overlay(image, depth_m, people, center_half_width, fps, detection_fps):
    height, width = image.shape[:2]
    zone_left = int(width * (0.5 - center_half_width))
    zone_right = int(width * (0.5 + center_half_width))
    overlay = image.copy()
    cv2.rectangle(overlay, (zone_left, 0), (zone_right, height - 1), (0, 180, 0), 2)
    cv2.putText(overlay, "ENROLLMENT ZONE", (zone_left + 6, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)
    for index, person in enumerate(people, 1):
        x1, y1, x2, y2 = (int(value) for value in person["box"])
        center_x = (x1 + x2) // 2
        in_zone = zone_left <= center_x <= zone_right
        color = (0, 255, 0) if in_zone else (0, 200, 255)
        distance = person_distance(depth_m, person["box"])
        distance_text = "-- m" if not np.isfinite(distance) else "{:.2f} m".format(distance)
        label = "person {}  {}  {:.0f}%".format(
            index, distance_text, person["confidence"] * 100.0
        )
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        cv2.putText(overlay, label, (x1, max(20, y1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)
    cv2.putText(overlay, "people={}  camera={:.1f}fps  detect={:.1f}fps  Q/ESC: quit".format(
                    len(people), fps, detection_fps),
                (10, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                (255, 255, 255), 2, cv2.LINE_AA)
    return overlay


def run(args):
    with open(args.config, "r", encoding="utf-8") as file:
        settings = yaml.safe_load(file)
    ensure_torchvision_nms()
    detector = None if args.no_detection else YOLO(os.path.expanduser(settings["detector"]["model"]))
    device = 0 if torch.cuda.is_available() else "cpu"
    detection_worker = None
    if detector is not None:
        detection_worker = DetectionWorker(detector, settings["detector"], device)
        detection_worker.start()

    pipeline = rs.pipeline()
    config = rs.config()
    camera = settings["camera"]
    if str(camera.get("serial", "")).strip():
        config.enable_device(str(camera["serial"]))
    config.enable_stream(rs.stream.depth, int(camera["width"]), int(camera["height"]),
                         rs.format.z16, int(camera["fps"]))
    config.enable_stream(rs.stream.color, int(camera["width"]), int(camera["height"]),
                         rs.format.bgr8, int(camera["fps"]))
    profile = pipeline.start(config)
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    align = rs.align(rs.stream.color)

    state = FrameState()
    server = ThreadingHTTPServer((args.bind, args.port), make_handler(state))
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    stop_event = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop_event.set())
    signal.signal(signal.SIGINT, lambda *_: stop_event.set())
    print("CAMERA_PREVIEW_READY http://{}:{}".format(args.bind, args.port), flush=True)
    print("This program only reads the camera; it does not publish motor commands.", flush=True)

    frame_index = 0
    last_time = time.monotonic()
    fps = 0.0
    try:
        while not stop_event.is_set():
            frames = align.process(pipeline.wait_for_frames(3000))
            color_frame, depth_frame = frames.get_color_frame(), frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue
            image = np.asanyarray(color_frame.get_data())
            depth_m = np.asanyarray(depth_frame.get_data()).astype(np.float32) * depth_scale
            frame_index += 1
            if detection_worker is not None and (frame_index - 1) % max(1, args.detect_every) == 0:
                detection_worker.submit(image)
            if detection_worker is None:
                people, detection_fps = [], 0.0
            else:
                people, detection_fps = detection_worker.snapshot()
            now = time.monotonic()
            instant_fps = 1.0 / max(now - last_time, 1e-6)
            fps = instant_fps if fps == 0 else 0.9 * fps + 0.1 * instant_fps
            last_time = now
            display = draw_overlay(
                image, depth_m, people,
                float(settings["enrollment"].get("center_zone_half_width_ratio", 0.22)),
                fps, detection_fps,
            )
            ok, jpeg = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
            if ok:
                state.update(jpeg.tobytes())
            if args.window:
                cv2.imshow("Mini Pi+ Camera Preview", display)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    finally:
        state.stop()
        if detection_worker is not None:
            detection_worker.stop()
        server.shutdown()
        server.server_close()
        pipeline.stop()
        if args.window:
            cv2.destroyAllWindows()


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Mini Pi+ camera web/window preview")
    parser.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "config.yaml"))
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--window", action="store_true", help="also show a window on the Pi desktop")
    parser.add_argument("--no-detection", action="store_true", help="show raw camera without YOLO")
    parser.add_argument("--detect-every", type=int, default=3)
    parser.add_argument("--jpeg-quality", type=int, default=65)
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args(sys.argv[1:]))
