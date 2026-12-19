from __future__ import annotations

import glob
import json
import math
import threading
import time
import serial


class RobotError(RuntimeError):
    """The board rejected a command, lost contact, or reported a safety stop."""


class RobotController:
    """Acknowledged USB control. No movement is sent by connecting or querying.

    arm() is explicit and never retried automatically. move() refreshes a finite
    motion at 100 ms intervals, and always sends STOP on completion or failure.
    The board independently enforces range safety and a 400 ms motion watchdog.
    """
    ACTIONS = {'forward': 'F', 'backward': 'B', 'left': 'L', 'right': 'R',
               'F': 'F', 'B': 'B', 'L': 'L', 'R': 'R'}

    def __init__(self, port: str | None = None, *, timeout: float = .25):
        if not math.isfinite(timeout) or not 0 < timeout <= .3:
            raise ValueError('timeout must be between 0 and 0.3 seconds')
        if port is None:
            ports = glob.glob('/dev/serial/by-id/*CP210*')
            if len(ports) != 1:
                raise RobotError('Pass port= explicitly; exactly one ESP32 CP2102 was not found')
            port = ports[0]
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._counter = 0
        self.timeout = timeout
        self.last_status = None
        self._serial = serial.Serial(port=None, baudrate=115200, timeout=.03, write_timeout=timeout, exclusive=True)
        self._serial.dtr = False
        self._serial.rts = False
        self._serial.port = port
        self._serial.open()
        deadline = time.monotonic() + 3
        try:
            while True:
                try:
                    self.status()
                    self.stop()  # Connection leaves the board disarmed.
                    break
                except RobotError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(.05)
        except BaseException:
            self._serial.close()
            raise

    def _request(self, verb: str, arguments: str = '', *, response_timeout: float | None = None) -> dict:
        with self._lock:
            self._counter = self._counter % 0xffffffff + 1
            request_id = self._counter
            payload = f'{verb} {request_id}' + (f' {arguments}' if arguments else '') + '\n'
            try:
                self._serial.write(payload.encode('ascii'))
                deadline = time.monotonic() + (self.timeout if response_timeout is None else response_timeout)
                line = bytearray()
                while time.monotonic() < deadline:
                    data = self._serial.read(1)
                    if not data:
                        continue
                    if data != b'\n':
                        if len(line) < 8192:
                            line.extend(data)
                        continue
                    try:
                        message = json.loads(line)
                    except (ValueError, UnicodeError):
                        message = None
                    line.clear()
                    if not isinstance(message, dict) or message.get('id') != request_id:
                        continue
                    self.last_status = message
                    if not message.get('ok'):
                        raise RobotError(f"{verb} rejected: {message.get('reason')}; front={message.get('front_raw_cm')} cm, back={message.get('back_raw_cm')} cm")
                    return message
            except (serial.SerialException, OSError) as error:
                raise RobotError(f'USB communication failed: {error}') from error
            raise RobotError(f'{verb} acknowledgement timed out; board watchdog stops unrefreshed motion')

    def status(self) -> dict:
        return self._request('Q')

    def read_sensors(self) -> dict:
        """Full telemetry over USB; firmware rejects it while motors are armed."""
        return self._request('T', response_timeout=1.0)

    def configure_dht(self, model: int) -> dict:
        if model not in (11,22):
            raise ValueError('DHT model must be 11 or 22')
        return self._request('DHT',str(model))

    def calibrate_sensors(self) -> dict:
        """Request stationary MPU origin calibration; completion is in telemetry."""
        return self._request('CAL')

    def arm(self) -> dict:
        """Arm only after both sensors have three fresh valid readings >=6 cm."""
        result = self._request('ARM')
        if not result.get('armed'):
            raise RobotError('The board did not arm')
        return result

    def stop(self) -> dict:
        self._cancel.set()
        return self._request('STOP')

    def move(self, direction: str, *, speed: int = 100, speed_b: int | None = None, duration: float = .5) -> dict:
        """Drive for a finite duration after explicit arm(); stop/disarm afterward."""
        if direction not in self.ACTIONS:
            raise ValueError('direction must be forward, backward, left, or right')
        secondary = speed if speed_b is None else speed_b
        if any(isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 255 for value in (speed, secondary)) or (speed == 0 and secondary == 0):
            raise ValueError('PWM values must be integers from 0 to 255 with at least one nonzero')
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0:
            raise ValueError('duration must be finite and positive')
        self._cancel.clear()
        end = time.monotonic() + duration
        result = None
        try:
            while not self._cancel.is_set() and time.monotonic() < end:
                arguments = f'{self.ACTIONS[direction]} {speed}'
                if speed_b is not None: arguments += f' {secondary}'
                result = self._request('MOVE', arguments)
                if not result.get('armed') or result.get('action') != self.ACTIONS[direction]:
                    raise RobotError(f"Motion stopped by board: {result.get('reason')}")
                if speed_b is not None and (result.get('pwm_a'), result.get('pwm_b')) != (speed, secondary):
                    raise RobotError('PWM acknowledgement mismatch')
                self._cancel.wait(min(.1, max(0, end - time.monotonic())))
        finally:
            self.stop()
        return result

    def close(self):
        if self._serial.is_open:
            try:
                self.stop()
            finally:
                self._serial.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        try:
            self.close()
        except RobotError:
            if exc_type is None:
                raise
        return False
