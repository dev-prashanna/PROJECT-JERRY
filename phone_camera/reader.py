from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
import urllib.request
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np

DEFAULT_URL_FILE = Path(__file__).resolve().parents[1] / 'url.txt'


def stream_url(value: str) -> str:
    """Accept either the app's viewer link or the full /stream endpoint."""
    parsed = urlsplit(value.strip())
    if parsed.scheme not in ('http', 'https') or not parsed.hostname:
        raise ValueError('Expected the full http://phone:8080/token/ link')
    path = parsed.path.rstrip('/')
    if not path.endswith('/stream'):
        path += '/stream'
    return urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, ''))


@dataclass(frozen=True)
class PhoneFrame:
    bgr: np.ndarray
    frame_id: int
    received_at: float  # Local monotonic receive time, not phone exposure time.
    timestamp: float  # Local wall-clock receive time for existing VLM interfaces.

    @property
    def age_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.received_at)

    def to_pil(self):
        """Independent RGB PIL image, ready for a vision-language model."""
        from PIL import Image
        return Image.fromarray(cv2.cvtColor(self.bgr, cv2.COLOR_BGR2RGB))


class PhoneCamera:
    """One decoder thread and one frame slot. Slow inference never queues frames.

    read() returns a copy. Disconnections clear the slot; stale frames are never
    returned. URL files are reloaded on reconnect, including new app tokens.
    The reader thread alone closes HTTP responses, avoiding close/read races.
    """
    def __init__(self, url: str | None = None, *, url_file=DEFAULT_URL_FILE,
                 io_timeout: float = 2.0, reconnect_delay: float = 0.5):
        if io_timeout <= 0 or reconnect_delay <= 0:
            raise ValueError('Timeout and reconnect delay must be positive')
        self.url = url
        self.url_file = Path(url_file)
        self.io_timeout = io_timeout
        self.reconnect_delay = reconnect_delay
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._thread = None
        self._latest = None
        self._sequence = 0
        self._connected = False
        self._error = None
        self._connections = 0

    def start(self):
        with self._condition:
            if self._stop.is_set():
                raise RuntimeError('This reader is closed; create a new PhoneCamera')
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name='phone-camera', daemon=True)
                self._thread.start()
        return self

    def read(self, *, timeout: float = 5.0, max_age: float = 1.0,
             after_id: int | None = None) -> PhoneFrame:
        if timeout < 0 or max_age <= 0:
            raise ValueError('timeout must be nonnegative and max_age positive')
        self.start()
        deadline = time.monotonic() + timeout
        with self._condition:
            while not self._stop.is_set():
                frame = self._latest
                if (frame is not None and frame.age_seconds <= max_age
                        and (after_id is None or frame.frame_id > after_id)):
                    return PhoneFrame(frame.bgr.copy(), frame.frame_id, frame.received_at, frame.timestamp)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('No fresh phone frame: ' + (self._error or 'waiting for video'))
                self._condition.wait(remaining)
        raise RuntimeError('Phone camera is closed')

    @property
    def diagnostics(self):
        with self._condition:
            return {'connected': self._connected, 'decoded_frames': self._sequence,
                    'connections': self._connections, 'last_error': self._error,
                    'latest_age_s': None if self._latest is None else round(self._latest.age_seconds, 3)}

    def _run(self):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while not self._stop.is_set():
            try:
                target = stream_url(self.url if self.url is not None else self.url_file.read_text())
                with opener.open(target, timeout=self.io_timeout) as response:
                    boundary = response.headers.get_param('boundary')
                    if response.headers.get_content_type() != 'multipart/x-mixed-replace' or not boundary:
                        raise ValueError('The URL did not return an MJPEG stream')
                    delimiter = b'--' + boundary.encode('ascii')
                    with self._condition:
                        self._connected = True
                        self._connections += 1
                    while not self._stop.is_set():
                        line = response.readline(4097)
                        if not line:
                            raise EOFError('Phone ended the stream')
                        if len(line) > 4096:
                            raise ValueError('Oversized multipart line')
                        if line.strip() != delimiter:
                            continue
                        headers = {}
                        for _ in range(32):
                            line = response.readline(4097)
                            if line == b'\r\n':
                                break
                            if not line or len(line) > 4096:
                                raise ValueError('Invalid multipart headers')
                            key, value = line.decode('ascii').split(':', 1)
                            headers[key.lower()] = value.strip()
                        else:
                            raise ValueError('Too many multipart headers')
                        length = int(headers.get('content-length', '0'))
                        if not 0 < length <= 8 * 1024 * 1024:
                            raise ValueError('Invalid JPEG frame length')
                        jpeg = response.read(length)
                        if len(jpeg) != length:
                            raise EOFError('Incomplete JPEG frame')
                        image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if image is None:
                            raise ValueError('JPEG decoding failed')
                        with self._condition:
                            if self._stop.is_set():
                                break
                            self._sequence += 1
                            self._latest = PhoneFrame(image, self._sequence, time.monotonic(), time.time())
                            self._error = None
                            self._condition.notify_all()
            except Exception as error:
                with self._condition:
                    self._error = f'{type(error).__name__}: {error}'
            finally:
                with self._condition:
                    self._connected = False
                    self._latest = None
                    self._condition.notify_all()
            self._stop.wait(self.reconnect_delay)

    def close(self):
        self._stop.set()
        with self._condition:
            self._latest = None
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(self.io_timeout + 1)

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()
