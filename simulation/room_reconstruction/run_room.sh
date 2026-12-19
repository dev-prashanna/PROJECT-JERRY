#!/usr/bin/env bash
set -euo pipefail
room_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
robot=false
bridge=false
headless=false
for option in "$@"; do
  case "$option" in
    --robot) robot=true ;;
    --ros-bridge) robot=true; bridge=true ;;
    --headless) headless=true ;;
    -h|--help) echo 'Usage: run_room.sh [--robot | --ros-bridge] [--headless]'; exit 0 ;;
    *) echo "Unknown option: $option" >&2; exit 2 ;;
  esac
done
if [[ -f /opt/ros/jazzy/setup.bash ]]; then
  set +u
  source /opt/ros/jazzy/setup.bash
  set -u
fi
if [[ -f "$room_dir/../gui_environment.sh" ]]; then
  source "$room_dir/../gui_environment.sh"
fi
export GZ_SIM_RESOURCE_PATH="$room_dir/assets${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"
export SDF_PATH="$room_dir/assets${SDF_PATH:+:$SDF_PATH}"
export GZ_PARTITION="${GZ_PARTITION:-captured_room_training}"
export GZ_IP="${GZ_IP:-127.0.0.1}"
world_file="$room_dir/worlds/captured_room.sdf"
if $robot; then
  world_file="$room_dir/worlds/captured_room_vbmd.sdf"
  if [[ ! -f "$world_file" ]]; then
    echo 'Robot world is available in the project workspace; the portable ZIP includes the standalone room.' >&2
    exit 1
  fi
fi
if $bridge; then
  launch_args=("world:=$world_file" 'autonomy:=false')
  if $headless; then launch_args+=('headless:=true'); fi
  exec "$room_dir/../run_gazebo.sh" "${launch_args[@]}"
fi
gz_args=(sim -r -v 2)
if $headless; then gz_args+=(-s --headless-rendering); fi
exec gz "${gz_args[@]}" "$world_file"
