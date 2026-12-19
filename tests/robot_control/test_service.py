import json
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from robot_control.service import RobotService


class FakeRobot:
    def __init__(self):
        self.calls = []

    def status(self):
        self.calls.append("status")
        return {"motor": {"armed": False}}

    def arm(self):
        self.calls.append("arm")

    def move(self, direction, *, speed, speed_b, duration):
        self.calls.append((direction, speed, speed_b, duration))
        self.stop()
        return {"action": direction}

    def stop(self):
        self.calls.append("stop")
        return {"ok": True, "armed": False}


class RobotServiceTests(unittest.TestCase):
    def setUp(self):
        self.robot = FakeRobot()
        self.server = RobotService(("127.0.0.1", 0), self.robot)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(1)

    def request(self, method, path, data=None):
        body = None if data is None else json.dumps(data).encode()
        request = Request(self.base + path, data=body, method=method,
                          headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=2) as response:
                return response.status, json.load(response)
        except HTTPError as error:
            return error.code, json.load(error)

    def test_move_is_armed_bounded_and_stopped(self):
        code, data = self.request("POST", "/move", {
            "direction": "forward", "speed": 80, "speed_b": 90, "seconds": 0.2})
        self.assertEqual(code, 200)
        self.assertTrue(data["ok"])
        self.assertEqual(self.robot.calls, ["arm", ("forward", 80, 90, 0.2), "stop"])

    def test_invalid_move_never_arms(self):
        for data in ({"direction": "forward", "seconds": 0},
                     {"direction": "left", "speed": 256},
                     {"direction": "right", "speed": 0}):
            code, _ = self.request("POST", "/move", data)
            self.assertEqual(code, 400)
        self.assertEqual(self.robot.calls, [])

    def test_status_and_stop(self):
        code, data = self.request("GET", "/status")
        self.assertEqual((code, data["motor"]["armed"]), (200, False))
        code, data = self.request("POST", "/stop")
        self.assertEqual((code, data["armed"]), (200, False))
        self.assertEqual(self.robot.calls, ["status", "stop"])
