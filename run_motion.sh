#!/usr/bin/env bash
set -euo pipefail

source /opt/ros/noetic/setup.bash
if [[ -f "$HOME/sim2real/install/setup.bash" ]]; then
  source "$HOME/sim2real/install/setup.bash"
fi

cd "$HOME/Desktop/zhaoxian"
echo "WARNING: motion output to /cmd_vel_follow is enabled."
exec python3 person_follower.py --enable-motion "$@"
