"""Exercise the HTTP protocol expected by robot.main.cpp without moving hardware."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
import pytest

from robot_http import RobotHTTP


def test_http_commands_and_sensor_values():
    paths = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            paths.append(self.path)
            body = (b'{"ldrValue":1234,"pitch":1.5,"roll":-2.25,"yaw":17.0}'
                    if self.path == '/getSensorData' else b'OK')
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        robot = RobotHTTP(f'http://127.0.0.1:{server.server_port}')
        assert robot.sensors().ldr_value == 1234
        assert robot.sensors().roll == -2.25
        robot.set_speed(1, 120)
        robot.move('left', .01)
        assert paths == ['/getSensorData', '/getSensorData', '/setSpeed1?speed=120', '/left', '/stop']
        with pytest.raises(ValueError):
            robot.set_speed(2, 300)
        with pytest.raises(ValueError):
            robot.move('forward', float('nan'))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_safety_firmware_move_sends_two_second_board_lease():
    paths = []
    headers = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            paths.append(self.path)
            headers.append(self.headers.get('X-Jerry-Control'))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'OK')

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        robot = RobotHTTP(f'http://127.0.0.1:{server.server_port}', safety_firmware=True)
        assert robot.start('forward', 2000) == 'OK'
        assert paths[0].startswith('/forward?seq=')
        assert '&duration_ms=2000' in paths[0]
        assert headers[0] == '1'
        with pytest.raises(ValueError):
            robot.start('forward', 5001)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
