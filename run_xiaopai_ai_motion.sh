#!/usr/bin/env bash
set -euo pipefail

source /opt/ros/noetic/setup.bash
if [[ -f "$HOME/sim2real/install/setup.bash" ]]; then
  source "$HOME/sim2real/install/setup.bash"
fi

PROJECT_DIR="$HOME/Desktop/zhaoxian"
MOTION_SERVICE="xiaopai-remote-control.service"
cd "$PROJECT_DIR"

if ! rosnode ping -c 1 /sim2real_master_node >/dev/null 2>&1; then
  echo "错误：机器人底层控制节点未运行，请先恢复 sim2real_master。" >&2
  exit 1
fi

if ! systemctl is-active --quiet "$MOTION_SERVICE"; then
  echo "走路控制网关未运行，正在启动……"
  if ! sudo -n systemctl start "$MOTION_SERVICE"; then
    echo "错误：无法启动走路控制网关，请检查 $MOTION_SERVICE。" >&2
    exit 1
  fi
  sleep 1
fi

python3 "$PROJECT_DIR/check_motion_control.py"

echo "一键模式：AI、常开摄像头、女童语音、头部上下左右和走路遥控均已启用。"
echo "行走由现有网页/手柄控制；未收到持续控制包时会自动停车。"
export XIAOPAI_HEAD_SCAN_MODE="${XIAOPAI_MOTION_HEAD_MODE:-enabled}"
exec "$PROJECT_DIR/run_xiaopai_ai.sh" "$@"
