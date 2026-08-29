#!/usr/bin/env bash
set -u

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHUYU_DIR="${XIAOPAI_SHUYU_DIR:-$HOME/Desktop/shuyu}"
PYTHON="$SHUYU_DIR/pi_wake_demo/.venv/bin/python"
LOG_FILE="$APP_DIR/app.log"

cd "$APP_DIR" || exit 1
export PYTHONUNBUFFERED=1
export DISPLAY="${DISPLAY:-:0}"
export PI_WAKE_INPUT_DEVICE="${PI_WAKE_INPUT_DEVICE:-HK-MIC}"
export XIAOPAI_SHUYU_DIR="$SHUYU_DIR"

if [ -r /opt/ros/noetic/setup.bash ]; then
  # shellcheck disable=SC1091
  source /opt/ros/noetic/setup.bash
fi

if [ -z "${XAUTHORITY:-}" ] && [ -r /run/user/1000/gdm/Xauthority ]; then
  export XAUTHORITY=/run/user/1000/gdm/Xauthority
fi

"$PYTHON" "$APP_DIR/services.py" start >>"$LOG_FILE" 2>&1
exec "$PYTHON" "$APP_DIR/app.py" >>"$LOG_FILE" 2>&1
