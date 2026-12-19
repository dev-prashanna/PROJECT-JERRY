#!/usr/bin/env bash
# Start the JERRY OpenCode exploration session (supervised, PWM 200).
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$project_dir${PYTHONPATH:+:$PYTHONPATH}"
exec "$project_dir/.venv-jerry/bin/python" -m jerry_opencode.launcher
