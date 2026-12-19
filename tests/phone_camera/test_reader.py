import http.server
import pathlib
import tempfile
import threading
import time
import unittest

import cv2
import numpy as np
from phone_camera import PhoneCamera
from phone_camera.reader import stream_url


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.stop = threading.Event()
        self.pause = threading.Event()
        self.bad = threading.Event()
        self.token = 'first'
        owner = self
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        image[:, :, 2] = 240
        jpeg = cv2.imencode('.jpg', image)[1].tobytes()
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_): pass
            def do_GET(self):
                if self.path != f'/{owner.token}/stream':
                    self.send_error(404); return
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.end_headers()
                try:
                    while not owner.stop.is_set():
                        if not owner.pause.is_set():
                            payload = b'not a JPEG' if owner.bad.is_set() else jpeg
                            self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' + str(len(payload)).encode() + b'\r\n\r\n' + payload + b'\r\n')
                            self.wfile.flush()
                        owner.stop.wait(.02)
                except (ConnectionError, OSError): pass
        self.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f'http://127.0.0.1:{self.server.server_port}/'
        self.temp = tempfile.TemporaryDirectory()
        self.url_file = pathlib.Path(self.temp.name) / 'url.txt'
        self.url_file.write_text(self.base + self.token + '/')

    def tearDown(self):
        self.stop.set(); self.server.shutdown(); self.server.server_close()
        self.thread.join(2); self.temp.cleanup()

    def camera(self):
        return PhoneCamera(url_file=self.url_file, io_timeout=.2, reconnect_delay=.05)

    def test_latest_frame_and_rgb_and_owned_copy(self):
        with self.camera() as camera:
            first = camera.read(timeout=2)
            self.assertEqual(first.bgr.shape, (48, 64, 3))
            self.assertEqual(first.to_pil().mode, 'RGB')
            red, green, blue = first.to_pil().getpixel((10, 10))
            self.assertGreater(red, 220); self.assertLess(blue, 10)
            first.bgr[:] = 0
            self.assertGreater(camera.read().bgr[10, 10, 2], 220)
            time.sleep(.2)  # Model is busy: it must skip to a recent frame.
            newest = camera.read(after_id=first.frame_id)
            self.assertGreater(newest.frame_id, first.frame_id + 2)
            self.assertLess(newest.age_seconds, .1)
        self.assertFalse(camera._thread.is_alive())
        with self.assertRaises(RuntimeError): camera.read()

    def test_reconnect_reloads_changed_token_from_file(self):
        self.url_file.write_text(self.base + 'expired/')
        with self.camera() as camera:
            with self.assertRaises(TimeoutError): camera.read(timeout=.15)
            self.token = 'second'
            self.url_file.write_text(self.base + self.token + '/')
            self.assertEqual(camera.read(timeout=2).bgr.shape, (48, 64, 3))
            self.assertTrue(camera.diagnostics['connected'])

    def test_stalled_connection_never_returns_stale_frame(self):
        with self.camera() as camera:
            first = camera.read(timeout=2)
            self.pause.set()
            time.sleep(.1)
            with self.assertRaises(TimeoutError): camera.read(timeout=.08, max_age=.03)
            self.pause.clear()
            self.assertGreater(camera.read(timeout=2, after_id=first.frame_id).frame_id, first.frame_id)

    def test_corrupt_jpeg_does_not_become_a_frame(self):
        self.bad.set()
        with self.camera() as camera:
            with self.assertRaises(TimeoutError): camera.read(timeout=.2)
            self.assertEqual(camera.diagnostics['decoded_frames'], 0)
            self.bad.clear()
            self.assertEqual(camera.read(timeout=2).bgr.shape, (48, 64, 3))

    def test_url_normalization(self):
        self.assertEqual(stream_url(self.base+'first/'), self.base+'first/stream')
        self.assertEqual(stream_url(self.base+'first/stream'), self.base+'first/stream')
        with self.assertRaises(ValueError): stream_url('not a URL')

    def test_depth_source_uses_live_phone_and_receive_timestamp(self):
        from realtime_depth_app.src.camera import create_source
        from realtime_depth_app.src.config import AppConfig, validate_config
        cfg = AppConfig()
        cfg.source.type = 'phone'
        cfg.source.url_file = str(self.url_file)
        validate_config(cfg)
        source = create_source(cfg)
        try:
            deadline = time.monotonic() + 2
            frame = None
            while frame is None and time.monotonic() < deadline:
                frame = source.read()
            self.assertIsNotNone(frame)
            self.assertEqual(frame.image.shape, (48, 64, 3))
            self.assertLess(time.time() - frame.t_capture, 1)
            self.assertTrue(source.is_live)
            self.assertTrue(source.reconnectable)
            self.pause.set()
            time.sleep(.05)
            self.assertIsNone(source.read())
        finally:
            source.release()
        self.assertFalse(source._reader._thread.is_alive())

    def test_depth_cli_selects_phone_source(self):
        from realtime_depth_app.main import parse_args, apply_overrides
        from realtime_depth_app.src.config import AppConfig
        cfg = apply_overrides(AppConfig(), parse_args(['--phone-camera']))
        self.assertEqual(cfg.source.type, 'phone')
        self.assertIsNone(cfg.source.url_file)

if __name__ == '__main__': unittest.main()
