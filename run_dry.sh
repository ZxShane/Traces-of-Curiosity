#!/usr/bin/env bash
set -euo pipefail

source /opt/ros/noetic/setup.bash
if [[ -f "$HOME/sim2real/install/setup.bash" ]]; then
  source "$HOME/sim2real/install/setup.bash"
fi

cd "$HOME/Desktop/zhaoxian"
exec python3 person_follower.py "$@"
