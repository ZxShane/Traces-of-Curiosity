#!/usr/bin/env bash
set -eo pipefail

source /opt/ros/noetic/setup.bash
if [[ -f "$HOME/sim2real/install/setup.bash" ]]; then
  source "$HOME/sim2real/install/setup.bash"
fi

cd "$HOME/Desktop/zhaoxian"

CAMERA_CHILD=""
STOP_REQUESTED=0

stop_camera() {
  STOP_REQUESTED=1
  if [[ -n "$CAMERA_CHILD" ]] && kill -0 "$CAMERA_CHILD" 2>/dev/null; then
    kill -INT "$CAMERA_CHILD" 2>/dev/null || true
  fi
}
trap stop_camera INT TERM

while [[ "$STOP_REQUESTED" == "0" ]]; do
  python3 camera_only_publisher.py "$@" &
  CAMERA_CHILD=$!
  set +e
  wait "$CAMERA_CHILD"
  CAMERA_STATUS=$?
  set -e
  CAMERA_CHILD=""
  if [[ "$STOP_REQUESTED" == "1" || "$CAMERA_STATUS" == "0" ]]; then
    break
  fi
  echo "摄像头发布进程异常退出（状态 $CAMERA_STATUS），1 秒后重试。" >&2
  sleep 1
done
