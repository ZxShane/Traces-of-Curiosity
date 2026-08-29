#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/noetic/setup.bash

PREFERENCE_ART_PID=""
MUSEUM_PID=""
CLEANED_UP=0

python3 "$SCRIPT_DIR/preference_art.py" \
  --config "$SCRIPT_DIR/museum_config.yaml" --watch \
  --interval "$(python3 -c 'import sys,yaml; print((yaml.safe_load(open(sys.argv[1])) or {}).get("preference_art",{}).get("watch_interval_seconds",15))' "$SCRIPT_DIR/museum_config.yaml")" &
PREFERENCE_ART_PID=$!

cleanup() {
  [[ "$CLEANED_UP" == "1" ]] && return
  CLEANED_UP=1
  trap - INT TERM
  for pid in "$MUSEUM_PID" "$PREFERENCE_ART_PID"; do
    [[ -n "$pid" ]] && kill -TERM "$pid" 2>/dev/null || true
  done
  for _ in {1..25}; do
    local alive=0
    for pid in "$MUSEUM_PID" "$PREFERENCE_ART_PID"; do
      [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null && alive=1
    done
    [[ "$alive" == "0" ]] && break
    sleep 0.2
  done
  for pid in "$MUSEUM_PID" "$PREFERENCE_ART_PID"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -KILL "$pid" 2>/dev/null || true
    fi
    [[ -n "$pid" ]] && wait "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

python3 "$SCRIPT_DIR/museum_assistant.py" --config "$SCRIPT_DIR/museum_config.yaml" "$@" &
MUSEUM_PID=$!
wait "$MUSEUM_PID"
