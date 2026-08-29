#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${XIAOPAI_PROJECT_DIR:-$HOME/Desktop/zhaoxian}"
RUN_DIR="$PROJECT_DIR/run"
mkdir -p "$RUN_DIR"
LOCK_FILE="$RUN_DIR/xiaopai_ai.lock"

if pgrep -f "voice_vision_chat/app.py" >/dev/null 2>&1; then
  echo "检测到语音视觉对话程序已经运行。请先在原窗口停止，再执行一键启动。" >&2
  exit 1
fi

export XIAOPAI_MUSEUM_ASSISTANT=1
export XIAOPAI_VIDEO_WINDOW="${XIAOPAI_VIDEO_WINDOW:-1}"
export XIAOPAI_HEAD_SCAN_MODE="${XIAOPAI_HEAD_SCAN_MODE:-dry}"

echo "正在启动小派 AI 全功能模式……"
echo "程序1：YOLO 展品观察、正面注视检测、头部上下左右社交凝视。"
echo "程序2：语音唤醒、说话前后6帧问答、事件驱动记忆。"
if [[ "$XIAOPAI_HEAD_SCAN_MODE" == "enabled" ]]; then
  echo "头部观察：真实 yaw + pitch 舵机命令已启用。"
else
  echo "头部观察：${XIAOPAI_HEAD_SCAN_MODE}（不会发送真实舵机命令）。"
fi
echo "按 Ctrl+C 可统一停止本次启动的摄像头、画面窗口和参观助手。"

# --close keeps the lock descriptor in flock itself instead of leaking it to
# museum background workers. Exit code 75 is reserved for a busy lock.
set +e
flock --exclusive --nonblock --close --conflict-exit-code 75 \
  "$LOCK_FILE" "$PROJECT_DIR/run_realtime_video_chat.sh" "$@"
status=$?
set -e
if [[ "$status" == "75" ]]; then
  echo "小派 AI 已经在运行，请不要重复启动。" >&2
fi
exit "$status"
