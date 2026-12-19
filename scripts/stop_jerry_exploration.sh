#!/usr/bin/env bash
# Stop the JERRY OpenCode exploration session and halt the robot motors.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$project_dir${PYTHONPATH:+:$PYTHONPATH}"
exec "$project_dir/.venv-jerry/bin/python" -c "
from jerry_opencode.launcher import stop_explorer
import json
print(json.dumps(stop_explorer(), indent=2))
"
