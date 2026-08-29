#!/usr/bin/env bash
set -eo pipefail

source /opt/ros/noetic/setup.bash
if [[ -f "$HOME/sim2real/install/setup.bash" ]]; then
  source "$HOME/sim2real/install/setup.bash"
fi

cd "$HOME/Desktop/zhaoxian"
mkdir -p logs
CAMERA_TOPIC="/xiaopai/camera/color/compressed"
CAMERA_PID=""

cleanup() {
  if [[ -n "$CAMERA_PID" ]] && kill -0 "$CAMERA_PID" 2>/dev/null; then
    kill -INT "$CAMERA_PID" 2>/dev/null || true
    wait "$CAMERA_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if ! rostopic info "$CAMERA_TOPIC" 2>/dev/null | grep -q "/xiaopai_camera_only"; then
  ./run_camera_only.sh > logs/camera_only.log 2>&1 &
  CAMERA_PID=$!
fi

for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
  if rostopic info "$CAMERA_TOPIC" 2>/dev/null | grep -q "/xiaopai_camera_only"; then
    break
  fi
  sleep 1
done
if ! rostopic info "$CAMERA_TOPIC" 2>/dev/null | grep -q "/xiaopai_camera_only"; then
  echo "独立摄像头没有在 15 秒内就绪，请查看 logs/camera_only.log" >&2
  exit 1
fi

python3 voice_vision_chat/services.py start
"$HOME/Desktop/shuyu/pi_wake_demo/.venv/bin/python" \
  voice_vision_chat/vision_voice_smoke.py "$@"
