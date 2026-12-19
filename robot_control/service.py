"""Small HTTP bridge from local programs to the ESP32 wireless controller."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import threading

from .sensors import SensorError
from .wireless import WirelessRobotController


class RobotService(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, robot):
        self.robot = robot
        self.move_lock = threading.Lock()
        super().__init__(address, RobotRequestHandler)


class RobotRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def reply(self, code, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/status":
            return self.reply(404, {"error": "Unknown endpoint"})
        try:
            self.reply(200, self.server.robot.status())
        except SensorError as error:
            self.reply(503, {"error": str(error)})

    def do_POST(self):
        if self.path not in ("/move", "/stop"):
            return self.reply(404, {"error": "Unknown endpoint"})
        if self.path == "/stop":
            try:
                return self.reply(200, self.server.robot.stop())
            except SensorError as error:
                return self.reply(503, {"error": str(error)})

        try:
            size = int(self.headers.get("Content-Length", "-1"))
            if not 0 <= size <= 4096:
                raise ValueError("Request body must be at most 4096 bytes")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object")
            direction = data.get("direction")
            speed = data.get("speed", 100)
            speed_b = data.get("speed_b")
            seconds = data.get("seconds", 0.5)
            if direction not in ("forward", "backward", "left", "right"):
                raise ValueError("Invalid direction")
            pwm = (speed,) if speed_b is None else (speed, speed_b)
            if any(type(value) is not int or not 0 <= value <= 255 for value in pwm):
                raise ValueError("speed and speed_b must be integers from 0 to 255")
            if speed == 0 and speed_b in (None, 0):
                raise ValueError("At least one motor speed must be nonzero")
            if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or not 0 < seconds <= 10:
                raise ValueError("seconds must be greater than 0 and at most 10")
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            return self.reply(400, {"error": str(error)})

        if not self.server.move_lock.acquire(blocking=False):
            return self.reply(409, {"error": "A move is already in progress"})
        try:
            self.server.robot.arm()
            result = self.server.robot.move(direction, speed=speed, speed_b=speed_b, duration=seconds)
            self.reply(200, {"ok": True, "last_move": result})
        except SensorError as error:
            self.reply(503, {"error": str(error)})
        finally:
            self.server.move_lock.release()


def main():
    parser = argparse.ArgumentParser(description="HTTP bridge for ESP32 robot movement")
    parser.add_argument("--robot-url", default="http://192.168.1.89", help="ESP32 dashboard URL")
    parser.add_argument("--host", default="127.0.0.1", help="Listen address; use 0.0.0.0 for other computers")
    parser.add_argument("--listen-port", type=int, default=8767)
    args = parser.parse_args()
    robot = WirelessRobotController(args.robot_url)
    try:
        server = RobotService((args.host, args.listen_port), robot)
        print(f"Robot API listening on http://{args.host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    finally:
        try:
            robot.close()
        except SensorError:
            pass  # The ESP32 watchdog still stops movement if the link is down.


if __name__ == "__main__":
    main()
