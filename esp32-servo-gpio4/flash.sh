#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
device_link="/dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0"

if [[ ! -e "$device_link" ]]; then
  echo "ESP32 serial device is not connected: $device_link" >&2
  exit 1
fi

port="$(readlink -f "$device_link")"
exec pio run -d "$project_dir" -t upload --upload-port "$port"
