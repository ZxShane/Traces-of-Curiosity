#!/usr/bin/env python3
"""Run voice-guided enrollment, then transition into profile-locked following."""

import argparse
import os
import subprocess
import sys

from voice_prompts import VoicePrompts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", nargs="?", default="owner")
    parser.add_argument("--enable-motion", action="store_true")
    parser.add_argument("--skip-enrollment", action="store_true")
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--head-motion", choices=("off", "dry", "enabled"), default="dry")
    args = parser.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))

    if not args.skip_enrollment:
        result = subprocess.run([
            sys.executable, os.path.join(root, "enroll_person.py"), args.profile,
            "--head-motion", args.head_motion,
        ])
        if result.returncode != 0:
            return result.returncode

    command = [
        sys.executable, os.path.join(root, "person_follower.py"),
        "--profile", args.profile,
    ]
    if args.duration > 0:
        command.extend(["--duration", str(args.duration)])
    if args.enable_motion:
        command.append("--enable-motion")
    os.execv(sys.executable, command)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        VoicePrompts().play("cancelled", min_repeat_interval_s=0.0)
        sys.exit(130)
