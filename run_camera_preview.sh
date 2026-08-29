#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/Desktop/zhaoxian"
exec python3 camera_preview.py "$@"
