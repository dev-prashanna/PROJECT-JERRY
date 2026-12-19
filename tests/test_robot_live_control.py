"""Interactive controller command and timed-stop behavior."""
import time

import pytest

from robot_live_control import LiveController
from robot_http import SensorValues


class FakeRobot:
    base_url = "http://robot.test"

    def __init__(self):
        self.calls = []

    def start(self, direction):
        self.calls.append(("start", direction))
        return "moving"

    def stop(self):
        self.calls.append(("stop",))
        return "stopped"

    def set_speed(self, motor, value):
        self.calls.append(("speed", motor, value))
        return "set"

    def sensors(self):
        self.calls.append(("sensors",))
        return SensorValues(100, 1.0, 2.0, -0.97)


def test_commands_and_timed_stop():
    robot = FakeRobot()
    controller = LiveController(robot)
    assert controller.command("speed 1 120")
    assert controller.command("sensors")
    assert controller.command("f 0.05")
    time.sleep(.12)
    assert robot.calls == [("speed", 1, 120), ("sensors",), ("start", "forward"), ("stop",)]
    assert controller.move_deadline is None
    assert controller.command("quit") is False


def test_bad_command_never_starts_motor():
    robot = FakeRobot()
    controller = LiveController(robot)
    with pytest.raises(ValueError):
        controller.command("forward 11")
    with pytest.raises(ValueError):
        controller.command("spin")
    assert robot.calls == []
