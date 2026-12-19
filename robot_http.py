"""Simple HTTP client for the routes implemented in robot.main.cpp.

Examples:
    python3 robot_http.py --url http://192.168.1.50 sensors
    python3 robot_http.py --url http://192.168.1.50 move forward --seconds 0.5
    python3 robot_http.py --url http://192.168.1.50 speed --motor 1 --value 120
    python3 robot_http.py --url http://192.168.1.50 stop
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import ProxyHandler, build_opener
from urllib.request import Request


# The ESP32 is on the local network. Environment HTTP proxies can intercept
# requests to private addresses, so connect to the board directly.
DIRECT_HTTP = build_opener(ProxyHandler({}))


@dataclass(frozen=True)
class SensorValues:
    ldr_value: int
    pitch: float
    roll: float
    yaw: float


class RobotHTTP:
    def __init__(self, base_url: str, timeout: float = 2.0, *, safety_firmware: bool = False):
        parsed = urlsplit(base_url)
        if parsed.scheme != "http" or not parsed.netloc or parsed.path not in ("", "/"):
            raise ValueError("Use a robot base URL such as http://192.168.1.50")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.safety_firmware = safety_firmware
        self._sequence = int(time.time() * 1000) * 1000

    def _get(self, path: str, **params: int) -> str:
        url = self.base_url + "/" + path
        if params:
            url += "?" + urlencode(params)
        try:
            headers = {"X-Jerry-Control": "1"} if self.safety_firmware and path in (
                "forward", "backward", "left", "right", "setSpeed1", "setSpeed2") else {}
            with DIRECT_HTTP.open(Request(url, headers=headers), timeout=self.timeout) as response:
                return response.read().decode("utf-8")
        except (HTTPError, URLError, TimeoutError) as exc:
            raise ConnectionError(f"Robot request failed ({path}): {exc}") from exc

    def sensors(self) -> SensorValues:
        """Read the latest LDR and MPU6050 values from /getSensorData."""
        data = json.loads(self._get("getSensorData"))
        return SensorValues(
            ldr_value=int(data["ldrValue"]),
            pitch=float(data["pitch"]),
            roll=float(data["roll"]),
            yaw=float(data["yaw"]),
        )

    def set_speed(self, motor: int, value: int) -> str:
        """Set PWM for motor 1 or 2, from 0 to 255."""
        if motor not in (1, 2) or not 0 <= value <= 255:
            raise ValueError("motor must be 1 or 2 and value must be 0..255")
        return self._get(f"setSpeed{motor}", speed=value)

    def stop(self) -> str:
        if self.safety_firmware:
            self._sequence = max(self._sequence + 1, int(time.time() * 1000) * 1000)
            return self._get("stop", seq=self._sequence)
        return self._get("stop")

    def start(self, direction: str, duration_ms: int | None = None) -> str:
        """Send one movement command; the caller must send stop afterward."""
        if direction not in ("forward", "backward", "left", "right"):
            raise ValueError("direction must be forward, backward, left, or right")
        if duration_ms is not None:
            if not self.safety_firmware:
                raise ValueError("duration_ms requires safety firmware")
            if isinstance(duration_ms, bool) or not isinstance(duration_ms, int) or not 100 <= duration_ms <= 5000:
                raise ValueError("duration_ms must be an integer from 100 to 5000")
        if self.safety_firmware:
            self._sequence = max(self._sequence + 1, int(time.time() * 1000) * 1000)
            params = {'seq': self._sequence}
            if duration_ms is not None:
                params['duration_ms'] = duration_ms
            return self._get(direction, **params)
        return self._get(direction)

    def safety_status(self) -> dict:
        """Read the safety firmware's live guard and obstacle state."""
        return json.loads(self._get("getSensorData"))

    def distances(self) -> dict:
        """Read current ultrasonic telemetry; invalid readings are null."""
        return json.loads(self._get("distances"))

    def move(self, direction: str, seconds: float) -> str:
        """Move for a bounded interval, then request stop even if interrupted."""
        if direction not in ("forward", "backward", "left", "right"):
            raise ValueError("direction must be forward, backward, left, or right")
        if not math.isfinite(seconds) or not 0 < seconds <= 5:
            raise ValueError("seconds must be greater than 0 and at most 5")
        try:
            reply = self.start(direction)
            time.sleep(seconds)
            return reply
        finally:
            self.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Control the HTTP firmware in robot.main.cpp")
    parser.add_argument("--url", default=os.environ.get("VBMD_ROBOT_URL"),
                        help="Robot address, such as http://192.168.1.50 (or set VBMD_ROBOT_URL)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("sensors", help="Print LDR, pitch, roll, and yaw as JSON")
    sub.add_parser("stop", help="Stop both motors")
    move = sub.add_parser("move", help="Move briefly, then stop")
    move.add_argument("direction", choices=("forward", "backward", "left", "right"))
    move.add_argument("--seconds", type=float, default=0.5)
    speed = sub.add_parser("speed", help="Set one motor PWM")
    speed.add_argument("--motor", type=int, choices=(1, 2), required=True)
    speed.add_argument("--value", type=int, required=True)
    args = parser.parse_args()
    if not args.url:
        parser.error("set --url or VBMD_ROBOT_URL")
    robot = RobotHTTP(args.url)
    try:
        if args.command == "sensors":
            print(json.dumps(robot.sensors().__dict__, indent=2))
        elif args.command == "stop":
            print(robot.stop())
        elif args.command == "speed":
            print(robot.set_speed(args.motor, args.value))
        else:
            print(robot.move(args.direction, args.seconds))
    except (ConnectionError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.exit(1, f"robot_http: {exc}\n")


if __name__ == "__main__":
    main()
