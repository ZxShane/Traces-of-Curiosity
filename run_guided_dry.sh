#!/usr/bin/env bash
set -euo pipefail

source /opt/ros/noetic/setup.bash
if [[ -f "$HOME/sim2real/install/setup.bash" ]]; then
  source "$HOME/sim2real/install/setup.bash"
fi

cd "$HOME/Desktop/zhaoxian"
if [[ $# -eq 0 ]]; then
  set -- owner
fi
exec python3 guided_follow.py "$@"
