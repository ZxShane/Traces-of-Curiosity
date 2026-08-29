#!/usr/bin/env python3
"""Read-only preflight for Xiaopai's existing lease-based walking gateway."""

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path


HEALTH_URL = "http://127.0.0.1:18765/health"
SHUYU_DIR = Path(os.environ.get("XIAOPAI_SHUYU_DIR", "~/Desktop/shuyu")).expanduser()
TOKEN_FILE = SHUYU_DIR / "remote_control" / "control_secret"


def validate_health(payload):
    if not isinstance(payload, dict) or not payload.get("ok"):
        return False, "走路控制网关返回异常"
    if not payload.get("motor_online"):
        return False, "电机反馈不在线，请先确认电机已上电"
    if int(payload.get("fsm_state", -1)) != 5:
        return False, "机器人尚未进入可行走状态（FSM 不是 5）"
    if not payload.get("robot_ready"):
        return False, "机器人走路控制尚未就绪"
    return True, "走路控制已就绪"


def main():
    if not TOKEN_FILE.is_file():
        print("错误：缺少走路控制令牌文件", file=sys.stderr)
        return 1
    request = urllib.request.Request(
        HEALTH_URL,
        headers={"X-Control-Token": TOKEN_FILE.read_text(encoding="utf-8").strip()},
    )
    try:
        with urllib.request.urlopen(request, timeout=4.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, ValueError, urllib.error.URLError) as exc:
        print("错误：无法连接走路控制网关：{}".format(exc), file=sys.stderr)
        return 1
    ok, message = validate_health(payload)
    if not ok:
        print("错误：{}".format(message), file=sys.stderr)
        return 1
    print(
        "{}（电机在线，FSM={}，当前动作={}）".format(
            message, payload.get("fsm_state"), payload.get("active_action", "stop")
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
