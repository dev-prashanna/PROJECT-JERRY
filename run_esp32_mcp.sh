#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"
python_bin="${ESP32_MCP_PYTHON:-$project_dir/.venv-jerry/bin/python}"
exec "$python_bin" -m esp32_mcp.server
