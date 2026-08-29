#!/usr/bin/env bash
set -eo pipefail

source /opt/ros/noetic/setup.bash
if [[ -f "$HOME/sim2real/install/setup.bash" ]]; then
  source "$HOME/sim2real/install/setup.bash"
fi

PROJECT_DIR="$HOME/Desktop/zhaoxian"
VOICE_DIR="$PROJECT_DIR/voice_vision_chat"
PYTHON="$HOME/Desktop/shuyu/pi_wake_demo/.venv/bin/python"
CAMERA_TOPIC="/xiaopai/camera/color/compressed"
CAMERA_PID=""
VIEWER_PID=""
MUSEUM_PID=""
APP_PID=""
CLEANED_UP=0

cd "$PROJECT_DIR"
mkdir -p logs

cleanup() {
  [[ "$CLEANED_UP" == "1" ]] && return
  CLEANED_UP=1
  trap - INT TERM

  # Signal every process first, then wait for them together. A slow cloud upload
  # or ROS shutdown must not leave the camera occupied indefinitely.
  for pid in "$APP_PID" "$MUSEUM_PID" "$VIEWER_PID"; do
    [[ -n "$pid" ]] && kill -TERM "$pid" 2>/dev/null || true
  done
  [[ -n "$CAMERA_PID" ]] && kill -INT "$CAMERA_PID" 2>/dev/null || true

  for _ in {1..25}; do
    local alive=0
    for pid in "$APP_PID" "$MUSEUM_PID" "$VIEWER_PID" "$CAMERA_PID"; do
      if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        alive=1
      fi
    done
    [[ "$alive" == "0" ]] && break
    sleep 0.2
  done

  for pid in "$APP_PID" "$MUSEUM_PID" "$VIEWER_PID" "$CAMERA_PID"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -KILL "$pid" 2>/dev/null || true
    fi
    [[ -n "$pid" ]] && wait "$pid" 2>/dev/null || true
  done

  # All memory writers are stopped now. Clear episodic/semantic memory,
  # interest photos and the last dialogue audio before returning to the shell.
  if ! python3 "$PROJECT_DIR/clear_session_memory.py" --project-dir "$PROJECT_DIR"; then
    echo "警告：退出时清空记忆失败，请手动运行 clear_session_memory.py。" >&2
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# A ROS master can retain a dead publisher registration after an unclean exit.
# Treat the camera as ready only after receiving a real frame, not merely after
# seeing the node/topic name in `rostopic info`.
camera_has_frame() {
  local wait_seconds="${1:-2}"
  python3 -c '
import sys
import rospy
from sensor_msgs.msg import CompressedImage
rospy.init_node("xiaopai_camera_ready_probe", anonymous=True, disable_signals=True)
rospy.wait_for_message(sys.argv[1], CompressedImage, timeout=float(sys.argv[2]))
' "$CAMERA_TOPIC" "$wait_seconds" >/dev/null 2>&1
}

if ! camera_has_frame 2; then
  ./run_camera_only.sh > logs/realtime_camera.log 2>&1 &
  CAMERA_PID=$!
fi

if ! camera_has_frame 15; then
  echo "独立摄像头没有在 15 秒内就绪，请查看 logs/realtime_camera.log" >&2
  if [[ -n "$CAMERA_PID" ]]; then
    tail -20 logs/realtime_camera.log >&2 || true
  fi
  exit 1
fi

python3 "$VOICE_DIR/services.py" start
export PYTHONUNBUFFERED=1
export DISPLAY="${DISPLAY:-:0}"
export PI_WAKE_INPUT_DEVICE="${PI_WAKE_INPUT_DEVICE:-HK-MIC}"
export XIAOPAI_SHUYU_DIR="${XIAOPAI_SHUYU_DIR:-$HOME/Desktop/shuyu}"
if [[ -z "${XAUTHORITY:-}" && -r /run/user/1000/gdm/Xauthority ]]; then
  export XAUTHORITY=/run/user/1000/gdm/Xauthority
fi

if [[ "${XIAOPAI_MUSEUM_ASSISTANT:-0}" != "0" ]]; then
  if pgrep -f "python3 .*museum_assistant.py" >/dev/null 2>&1; then
    MUSEUM_PID="$(pgrep -o -f "python3 .*museum_assistant.py")"
    echo "参观助手已经运行，一键程序已接管，并会在退出时统一停止。"
  else
    ./run_museum_assistant.sh > logs/realtime_museum_assistant.log 2>&1 &
    MUSEUM_PID=$!
    sleep 2
    if ! kill -0 "$MUSEUM_PID" 2>/dev/null; then
      echo "参观助手启动失败，请查看 logs/realtime_museum_assistant.log" >&2
      wait "$MUSEUM_PID" 2>/dev/null || true
      exit 1
    fi
    echo "场景观察已启动：展品识别、正面注视跟随、随机打量和事件记忆已接入。"
  fi
fi

if [[ "${XIAOPAI_VIDEO_WINDOW:-1}" != "0" ]] && command -v rqt_image_view >/dev/null 2>&1; then
  rqt_image_view -t "$CAMERA_TOPIC" > logs/realtime_video_window.log 2>&1 &
  VIEWER_PID=$!
  echo "实时摄像头画面窗口已打开。"
else
  echo "未打开视频窗口；可检查 rqt_image_view，或确认 XIAOPAI_VIDEO_WINDOW 没有设为 0。"
fi

echo "实时视频对话已启动。请说：小派小派"
"$PYTHON" "$VOICE_DIR/app.py" --auto-start &
APP_PID=$!
wait "$APP_PID"
