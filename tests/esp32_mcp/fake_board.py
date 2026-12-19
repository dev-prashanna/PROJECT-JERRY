"""Inert HTTP implementation of the installed sketch. No serial or real robot I/O."""
import http.server
import json
import threading
import time
from urllib.parse import parse_qs, urlsplit


class Board:
    def __init__(self):
        self.calls = []
        self.lock = threading.Lock()
        self.start = time.monotonic()
        self.action = 'stop'
        self.speed1 = self.speed2 = 60
        self.applied = (0, 0)
        self.front = 20.
        self.rear = 30.
        self.fail = set()
        self.direction_delay = 0.
        self.read_delay = 0.
        self.extra_telemetry = {}
        board = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                parts = urlsplit(self.path)
                with board.lock:
                    board.calls.append(parts.path)
                if parts.path == '/getSensorData':
                    time.sleep(board.read_delay)
                    body = json.dumps({'front_cm': board.front, 'rear_cm': board.rear,
                                       'front_filtered_cm': board.front, 'rear_filtered_cm': board.rear,
                                       'speed1': board.speed1, 'speed2': board.speed2,
                                       'uptime_ms': int((time.monotonic()-board.start)*1000),
                                       'rssi_dbm': -65, 'ip': '127.0.0.1', **board.extra_telemetry}).encode()
                elif parts.path.startswith('/setSpeed'):
                    channel = int(parts.path[-1])
                    value = int(parse_qs(parts.query)['speed'][0])
                    setattr(board, f'speed{channel}', value)
                    body = f'Speed{channel} set to {value}'.encode()
                elif parts.path == '/stop':
                    board.action, board.applied = 'stop', (0, 0)
                    body = b'Stopped'
                elif parts.path in ('/forward', '/backward', '/left', '/right'):
                    time.sleep(board.direction_delay)
                    board.action, board.applied = parts.path[1:], (board.speed1, board.speed2)
                    label = {'forward': 'Moving Forward', 'backward': 'Moving Backward', 'left': 'Turning Left', 'right': 'Turning Right'}[board.action]
                    body = f'<h1>{label}</h1><a href="/stop">Stop</a>'.encode()
                else:
                    body = b'Not found'
                status = 500 if parts.path in board.fail else 200
                self.send_response(status)
                self.send_header('Content-Type', 'application/json' if parts.path == '/getSensorData' else 'text/plain')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f'http://127.0.0.1:{self.server.server_port}'

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)
