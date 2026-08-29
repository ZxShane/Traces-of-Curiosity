#!/usr/bin/env python3
"""Publish RealSense color frames for visual QA without tracking or motor control."""

import argparse
import time

import cv2
import numpy as np
import pyrealsense2 as rs
import rospy
import yaml
from sensor_msgs.msg import CompressedImage


DEFAULT_TOPIC = "/xiaopai/camera/color/compressed"


def parse_args():
    parser = argparse.ArgumentParser(description="XiaoPai camera-only ROS publisher")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--publish-fps", type=float, default=10.0)
    parser.add_argument("--jpeg-quality", type=int, default=85)
    parser.add_argument("--duration", type=float, default=0.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.publish_fps <= 0:
        raise ValueError("--publish-fps must be greater than zero")
    if not 30 <= args.jpeg_quality <= 100:
        raise ValueError("--jpeg-quality must be between 30 and 100")

    with open(args.config, "r", encoding="utf-8") as config_file:
        camera = dict(yaml.safe_load(config_file)["camera"])

    rospy.init_node("xiaopai_camera_only", anonymous=False)
    publisher = rospy.Publisher(args.topic, CompressedImage, queue_size=1)
    pipeline = rs.pipeline()
    config = rs.config()
    serial = str(camera.get("serial", "")).strip()
    if serial:
        config.enable_device(serial)
    config.enable_stream(
        rs.stream.color,
        int(camera["width"]),
        int(camera["height"]),
        rs.format.bgr8,
        int(camera["fps"]),
    )

    started = time.monotonic()
    next_publish = started
    period = 1.0 / args.publish_fps
    frame_count = 0
    profile = pipeline.start(config)
    try:
        for _ in range(int(camera.get("warmup_frames", 15))):
            pipeline.wait_for_frames(3000)
        rospy.logwarn("Camera-only mode: no detection, tracking, or motor command publisher")
        rospy.loginfo("Publishing RealSense color frames on %s", args.topic)
        while not rospy.is_shutdown():
            if args.duration > 0 and time.monotonic() - started >= args.duration:
                break
            frames = pipeline.wait_for_frames(3000)
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            now = time.monotonic()
            if now < next_publish:
                continue
            next_publish = max(next_publish + period, now)
            image = np.asanyarray(color_frame.get_data())
            ok, encoded = cv2.imencode(
                ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality]
            )
            if not ok:
                rospy.logwarn_throttle(5.0, "Failed to encode a camera frame")
                continue
            message = CompressedImage()
            message.header.stamp = rospy.Time.now()
            message.header.frame_id = "camera_color_optical_frame"
            message.format = "jpeg"
            message.data = encoded.tobytes()
            publisher.publish(message)
            frame_count += 1
        rospy.loginfo("Camera-only publisher stopped after %d frames", frame_count)
        return 0
    finally:
        pipeline.stop()


if __name__ == "__main__":
    raise SystemExit(main())
