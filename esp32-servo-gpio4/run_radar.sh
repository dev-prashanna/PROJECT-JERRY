#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
processing_bin="${PROCESSING_BIN:-$HOME/.local/opt/processing-4.5.8/Processing/bin/Processing}"

if [[ ! -x "$processing_bin" ]]; then
  echo "Processing not found at $processing_bin; set PROCESSING_BIN to its executable." >&2
  exit 1
fi

exec "$processing_bin" cli --sketch="$project_dir/RadarDisplay" --run
