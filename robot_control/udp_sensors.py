"""Read-only, subscribed UDP sensor snapshots; no serial dependency."""
from __future__ import annotations

import json
import math
import socket
import struct
import time
from urllib.parse import urlsplit

from .sensors import SensorClient, SensorError

HEADER = struct.Struct('!4sIIHHI')
SUBSCRIBE = b'JERRY_SENSORS_V1\n'
CHUNK_SIZE = 480


class UdpSensorClient:
    """A single ESP32 subscriber, refreshed every two seconds.

    Each read returns a complete fresh snapshot. Missing fragments are discarded,
    and packet loss never turns a previous snapshot into a new measurement.
    """

    def __init__(self, url=None, *, port=4210, timeout=3):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('timeout must be finite and positive')
        if not 1 <= port <= 65535:
            raise ValueError('UDP port must be between 1 and 65535')
        self._http = SensorClient(url, timeout=timeout)
        host = urlsplit(self._http._base()).hostname
        address = socket.gethostbyname(host)
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.connect((address, port))
        self.timeout = timeout
        self._last_subscribe = None
        self._pending = {}
        self._last_complete = None

    def _subscribe(self):
        now = time.monotonic()
        if self._last_subscribe is None or now-self._last_subscribe >= 2:
            self._socket.send(SUBSCRIBE)
            self._last_subscribe = now

    def read(self):
        deadline = time.monotonic()+self.timeout
        try:
            # A caller may have paused between reads: discard queued old snapshots.
            self._socket.setblocking(False)
            for _ in range(256):
                try:
                    self._socket.recv(2048)
                except BlockingIOError:
                    break
            self._pending.clear()
            while time.monotonic() < deadline:
                self._subscribe()
                self._socket.settimeout(min(.2, max(.001, deadline-time.monotonic())))
                try:
                    packet = self._socket.recv(2048)
                except socket.timeout:
                    continue
                if len(packet) < HEADER.size:
                    continue
                magic, session, sequence, index, count, total = HEADER.unpack_from(packet)
                payload = packet[HEADER.size:]
                if (magic != b'JRY1' or not 0 < total <= 15360
                        or count != (total+CHUNK_SIZE-1)//CHUNK_SIZE
                        or not 0 <= index < count
                        or len(payload) != min(CHUNK_SIZE, total-index*CHUNK_SIZE)):
                    continue
                key = (session, sequence)
                if self._last_complete is not None and session == self._last_complete[0]:
                    delta = (sequence-self._last_complete[1]) & 0xffffffff
                    if delta == 0 or delta >= 0x80000000:
                        continue
                now = time.monotonic()
                self._pending = {k: v for k, v in self._pending.items() if now-v[0] < .5}
                if key not in self._pending:
                    if len(self._pending) >= 4:
                        del self._pending[next(iter(self._pending))]
                    self._pending[key] = (now, count, total, {})
                _, expected_count, expected_total, chunks = self._pending[key]
                if (count, total) != (expected_count, expected_total):
                    del self._pending[key]
                    continue
                chunks[index] = payload
                if len(chunks) != count:
                    continue
                del self._pending[key]
                try:
                    data = json.loads(b''.join(chunks[i] for i in range(count)))
                except (ValueError, UnicodeError):
                    continue
                if (not isinstance(data, dict) or data.get('schema_version') != 1
                        or not isinstance(data.get('sensors'), dict)
                        or any(not isinstance(data['sensors'].get(group), dict)
                               for group in ('ldr', 'dht', 'mpu6050', 'ultrasonic'))):
                    continue
                self._last_complete = key
                return data
        except OSError as error:
            raise SensorError(f'ESP32 UDP telemetry unavailable: {error}') from error
        raise SensorError('ESP32 UDP telemetry timed out; no complete fresh snapshot')

    def stream(self):
        while True:
            yield self.read()

    def configure_dht(self, model):
        return self._http.configure_dht(model)

    def calibrate(self, **kwargs):
        return self._http.calibrate(**kwargs)

    def close(self):
        self._socket.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
