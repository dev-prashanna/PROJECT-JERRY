"""Live terminal controller for the HTTP webserver in robot.main.cpp.

Run: python3 robot_live_control.py
Enter the ESP32's IP address when prompted. Readings refresh every 0.8 seconds.
Edit on_sensor_data() to add your own logic using each new sensor sample.
"""
from __future__ import annotations

import argparse
import math
import os
import select
import shlex
import sys
from threading import Timer
import time

from robot_http import RobotHTTP, SensorValues

POLL_SECONDS = 0.8  # The firmware refreshes its sensor values every 800 ms.
MAX_MOVE_SECONDS = 10.0
DIRECTIONS = {"f": "forward", "b": "backward", "l": "left", "r": "right"}


def on_sensor_data(values: SensorValues) -> None:
    """Called for every reading. Add your own sensor-based behavior here."""
    print(f"\nLDR: {values.ldr_value:4d} | pitch: {values.pitch:+7.2f}° | "
          f"roll: {values.roll:+7.2f}° | yaw: {values.yaw:+7.2f}°")


class LiveController:
    def __init__(self, robot: RobotHTTP, poll_seconds: float = POLL_SECONDS):
        if not math.isfinite(poll_seconds) or poll_seconds <= 0:
            raise ValueError("poll interval must be positive")
        self.robot = robot
        self.poll_seconds = poll_seconds
        self.move_deadline: float | None = None
        self.next_poll = 0.0
        self.move_timer: Timer | None = None

    def stop(self) -> None:
        # Clear the timer even if the stop request fails; never resume motion.
        self.move_deadline = None
        if self.move_timer is not None:
            self.move_timer.cancel()
            self.move_timer = None
        print(self.robot.stop())

    def timed_stop(self) -> None:
        try:
            self.stop()
        except ConnectionError as exc:
            print("Could not confirm timed motor stop:", exc, file=sys.stderr)

    def command(self, line: str) -> bool:
        """Process one command; return False to exit the console."""
        words = shlex.split(line.lower())
        if not words:
            return True
        action = DIRECTIONS.get(words[0], words[0])
        if action in ("forward", "backward", "left", "right"):
            if len(words) > 2:
                raise ValueError("Use: forward [seconds]")
            seconds = float(words[1]) if len(words) == 2 else 0.5
            if not math.isfinite(seconds) or not 0 < seconds <= MAX_MOVE_SECONDS:
                raise ValueError(f"Movement duration must be greater than 0 and at most {MAX_MOVE_SECONDS:g} seconds")
            # Stop an earlier movement before changing direction.
            if self.move_deadline is not None:
                self.stop()
            print(self.robot.start(action))
            self.move_deadline = time.monotonic() + seconds
            self.move_timer = Timer(seconds, self.timed_stop)
            self.move_timer.daemon = True
            self.move_timer.start()
            return True
        if action in ("stop", "s"):
            self.stop()
            return True
        if action == "speed":
            if len(words) != 3:
                raise ValueError("Use: speed <motor 1|2> <PWM 0..255>")
            print(self.robot.set_speed(int(words[1]), int(words[2])))
            return True
        if action == "sensors":
            on_sensor_data(self.robot.sensors())
            return True
        if action in ("quit", "exit", "q"):
            return False
        if action == "help":
            print("Commands: forward/f [seconds], backward/b [seconds], left/l [seconds], "
                  "right/r [seconds], stop/s, speed <1|2> <0..255>, sensors, quit")
            return True
        raise ValueError("Unknown command. Type help for the command list")

    def run(self) -> None:
        print("Connected to", self.robot.base_url)
        print("Type help for commands. Sensor values refresh every", self.poll_seconds, "seconds.")
        self.stop()
        try:
            while True:
                now = time.monotonic()
                if self.move_deadline is not None and now >= self.move_deadline:
                    self.stop()
                if now >= self.next_poll:
                    try:
                        on_sensor_data(self.robot.sensors())
                    except (ConnectionError, ValueError, KeyError) as exc:
                        # A lost sensor connection while moving must stop motion.
                        if self.move_deadline is not None:
                            self.stop()
                        print("Sensor read failed:", exc, file=sys.stderr)
                    self.next_poll = time.monotonic() + self.poll_seconds
                    print("robot> ", end="", flush=True)
                deadlines = [self.next_poll]
                if self.move_deadline is not None:
                    deadlines.append(self.move_deadline)
                timeout = max(0.0, min(deadlines) - time.monotonic())
                ready, _, _ = select.select([sys.stdin], [], [], timeout)
                if ready:
                    line = sys.stdin.readline()
                    if not line:
                        break
                    try:
                        if not self.command(line):
                            break
                    except (ValueError, ConnectionError) as exc:
                        print("Command failed:", exc, file=sys.stderr)
                    print("robot> ", end="", flush=True)
        finally:
            # A clean exit or Ctrl+C requests STOP. The firmware itself has no
            # watchdog, so a network failure cannot guarantee a physical stop.
            try:
                self.stop()
            except ConnectionError as exc:
                print("Could not confirm motor stop:", exc, file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.environ.get("VBMD_ROBOT_URL"),
                        help="ESP32 URL; omit to enter its IP address interactively")
    args = parser.parse_args()
    url = args.url or input("ESP32 IP address or URL: ").strip()
    if url and "://" not in url:
        url = "http://" + url
    try:
        LiveController(RobotHTTP(url)).run()
    except (KeyboardInterrupt, ConnectionError, ValueError) as exc:
        if not isinstance(exc, KeyboardInterrupt):
            parser.exit(1, f"robot_live_control: {exc}\n")


if __name__ == "__main__":
    main()
