"""HTTP adapter for the working reference firmware; never speaks the simulator protocol."""
from __future__ import annotations

import asyncio
from contextlib import suppress
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import time
from urllib.parse import urlsplit
from uuid import uuid4

import anyio
import httpx


class RobotError(RuntimeError):
    pass


def finite(value, name, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f'{name} must be between {minimum} and {maximum}')
    return value


def pwm(value):
    finite(value, 'PWM', 0, 255)
    if not isinstance(value, int):
        raise ValueError('PWM must be an integer')
    return value


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class Robot:
    DIRECTIONS = {'forward': 'Moving Forward', 'backward': 'Moving Backward', 'left': 'Turning Left', 'right': 'Turning Right'}

    def __init__(self, url=None, *, poll_interval=.2, timeout=2., stale_after=1.5, telemetry=True):
        finite(poll_interval, 'poll_interval', .1, 5)
        finite(timeout, 'timeout', .05, 10)
        finite(stale_after, 'stale_after', .1, 30)
        if url is None:
            url = os.environ.get('ESP32_ROBOT_URL')
            if not url:
                file = Path(__file__).resolve().parents[1] / 'robot_url.txt'
                url = file.read_text().strip() if file.exists() else 'http://192.168.1.89'
        parsed = urlsplit(url.strip())
        if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in ('', '/'):
            raise ValueError('Robot URL must be an HTTP(S) origin without credentials or query parameters')
        self.url = url.rstrip('/')
        self.poll_interval, self.stale_after = poll_interval, stale_after
        self.telemetry = telemetry
        self._configured_pwm = None
        self._last_http_ack = None
        # The ESP32 serves one HTTP client at a time. Release each connection
        # promptly so idle telemetry sockets cannot hold up STOP requests.
        self.http = httpx.AsyncClient(base_url=self.url, timeout=timeout, trust_env=False, follow_redirects=False,
                                     headers={'Connection': 'close'},
                                     limits=httpx.Limits(max_connections=6, max_keepalive_connections=0))
        self._read_lock = asyncio.Lock()
        self._control_lock = asyncio.Lock()
        self._latest = None
        self._received = 0.
        self._received_at = None
        self._request_ms = 0.
        self._error = 'Waiting for ESP32'
        self._collector = None
        self._active = None
        self._idle = asyncio.Event()
        self._idle.set()
        self._last_move = None
        self._epoch = 0
        self._last_stop = None
        self._closed = False

    async def start(self):
        if self._closed:
            raise RobotError('Robot controller is closed')
        if self.telemetry and self._collector is None:
            self._collector = asyncio.create_task(self._collect())

    async def _get(self, path, params=None):
        if self.http.is_closed:
            raise RobotError('Robot controller is closed')
        try:
            response = await self.http.get(path, params=params, headers={'Cache-Control': 'no-cache'})
            response.raise_for_status()
            if len(response.content) > 65536:
                raise RobotError('ESP32 response exceeds 64 KiB')
            self._last_http_ack = utc_now()
            return response
        except (httpx.HTTPError, OSError) as error:
            detail = (f'{error.response.status_code}: {error.response.text[:200]}'
                      if isinstance(error, httpx.HTTPStatusError) else str(error) or type(error).__name__)
            raise RobotError(f'ESP32 request {path} failed: {detail}; request was not retried') from error

    @staticmethod
    def _validate(data):
        if not isinstance(data, dict):
            raise RobotError('Expected an ESP32 telemetry object')
        for key in ('front_cm', 'rear_cm', 'front_filtered_cm', 'rear_filtered_cm'):
            if key not in data:
                raise RobotError(f'Missing telemetry field: {key}; use the adapted robot.ino firmware')
            value = data[key]
            if value is not None:
                try:
                    finite(value, key, 0, 400)
                except ValueError as error:
                    raise RobotError(str(error)) from error
        for key in ('speed1', 'speed2'):
            try:
                pwm(data.get(key))
            except ValueError as error:
                raise RobotError(f'Invalid {key}: {error}') from error
        uptime = data.get('uptime_ms')
        if isinstance(uptime, bool) or not isinstance(uptime, int) or not 0 <= uptime <= 0xffffffff:
            raise RobotError('Missing or invalid board uptime_ms')
        if 'motor_action' in data and data['motor_action'] not in ('S', 'F', 'B', 'L', 'R'):
            raise RobotError('Invalid firmware motor_action')
        if 'obstacle_stop_cm' in data:
            try:
                finite(data['obstacle_stop_cm'], 'obstacle_stop_cm', 0, 400)
            except ValueError as error:
                raise RobotError(str(error)) from error
        for key in ('sensor_task_ready', 'front_obstacle', 'rear_obstacle'):
            if key in data and not isinstance(data[key], bool):
                raise RobotError(f'Invalid firmware {key}')
        return data

    async def refresh(self):
        if not self.telemetry:
            raise RobotError('Sensor telemetry is disabled; no sensor request was sent')
        async with self._read_lock:
            started = time.monotonic()
            try:
                response = await self._get('/getSensorData')
                try:
                    data = self._validate(response.json())
                except (ValueError, TypeError) as error:
                    raise RobotError(f'Invalid telemetry JSON: {error}') from error
                self._latest = data
                self._received = time.monotonic()
                self._received_at = utc_now()
                self._request_ms = (self._received - started) * 1000
                self._error = None
                return data
            except RobotError as error:
                self._error = str(error)
                raise

    async def _collect(self):
        while True:
            started = time.monotonic()
            with suppress(RobotError):
                await self.refresh()
            interval = max(1., self.poll_interval) if self._error else self.poll_interval
            await asyncio.sleep(max(0, interval - (time.monotonic() - started)))

    def snapshot(self):
        age = (time.monotonic() - self._received) * 1000 if self._latest else None
        fresh = self._latest is not None and self._error is None and age <= self.stale_after * 1000
        raw = self._latest or {}
        ranges = {}
        for name, key in (('front', 'front'), ('rear', 'rear')):
            value = raw.get(f'{key}_cm') if fresh else None
            valid = value is not None and value > 0
            ranges[name] = {'valid': valid, 'raw_cm': value if valid else None,
                            'filtered_cm': raw.get(f'{key}_filtered_cm') if valid else None,
                            'sample_age_ms': None, 'fault': ('none' if valid else 'no_echo') if fresh else 'telemetry_unavailable'}
        return {'connected': fresh, 'url': self.url, 'received_at': self._received_at,
                'received_age_ms': round(age, 1) if age is not None else None,
                'request_duration_ms': round(self._request_ms, 1), 'error': self._error if self._error else (None if fresh else 'Telemetry is stale'),
                'board_uptime_ms': raw.get('uptime_ms') if fresh else None,
                'rssi_dbm': raw.get('rssi_dbm') if fresh else None,
                'distances_cm': ranges,
                'configured_pwm': {'a': raw.get('speed1'), 'b': raw.get('speed2')} if fresh else None,
                'active_host_command': self._public_move(self._active),
                'last_host_command': self._last_move,
                'last_stop': self._last_stop,
                'firmware_motor_state_available': fresh and 'motor_action' in raw,
                'motor_action': raw.get('motor_action') if fresh else None,
                'firmware_safety': {key: raw.get(key) for key in ('obstacle_stop_cm', 'sensor_task_ready', 'front_obstacle', 'rear_obstacle')} if fresh else None,
                'physical_movement_verified': False,
                'firmware_watchdog': bool(raw.get('motion_lease_supported')) if fresh else False,
                'freshness_note': 'Age describes receipt at the PC. This firmware does not timestamp each sonar sample.'}

    @staticmethod
    def _public_move(move):
        return {key: value for key, value in move.items() if key != 'cancel'} if move else None

    async def status(self):
        if not self.telemetry:
            return {'url': self.url, 'telemetry_enabled': False, 'connected': None,
                    'last_http_acknowledged_at': self._last_http_ack,
                    'configured_pwm': self._configured_pwm,
                    'active_host_command': self._public_move(self._active),
                    'last_host_command': self._last_move, 'last_stop': self._last_stop,
                    'physical_movement_verified': False,
                    'connection_note': 'No background polling. HTTP acknowledgements describe past requests, not current connectivity.'}
        # A running collector owns polling. GUI status calls consume its result
        # rather than enqueueing another HTTP request every refresh.
        if self._collector is not None and not self._collector.done() and self._latest is not None:
            return self.snapshot()
        with suppress(RobotError):
            await self.refresh()
        return self.snapshot()

    async def distances(self):
        if not self.telemetry:
            raise RobotError('Sensor telemetry is disabled; no sensor request was sent')
        if self._latest is None or time.monotonic() - self._received > self.stale_after:
            with suppress(RobotError):
                await self.refresh()
        result = self.snapshot()
        return {key: result[key] for key in ('connected', 'received_at', 'received_age_ms', 'request_duration_ms',
                                             'board_uptime_ms', 'distances_cm', 'error', 'freshness_note')}

    async def _set_pwm(self, a, b):
        self._configured_pwm = None
        for channel, value in ((1, a), (2, b)):
            response = await self._get(f'/setSpeed{channel}', {'speed': value})
            if response.text.strip() != f'Speed{channel} set to {value}':
                raise RobotError(f'PWM channel {channel} was not acknowledged')
        self._configured_pwm = {'a': a, 'b': b}
        return self._configured_pwm

    async def set_pwm(self, pwm_a, pwm_b=None):
        if self._closed:
            raise RobotError('Robot controller is closed')
        a, b = pwm(pwm_a), pwm(pwm_a if pwm_b is None else pwm_b)
        async with self._control_lock:
            if self._active:
                raise RobotError('Stop the current movement before changing PWM. Original firmware applies PWM on the next direction command.')
            if self.telemetry:
                await self.refresh()
            values = await self._set_pwm(a, b)
        if self.telemetry:
            await self.refresh()
        return {'acknowledged': True, 'configured_pwm': values, 'applies': 'next direction command',
                'physical_movement_verified': False}

    async def stop(self):
        # Revoke local permission before any network wait; never wait on the move lock.
        self._epoch += 1
        if self._active:
            self._active['cancel'].set()
        try:
            response = await self._get('/stop')
            if response.text.strip() != 'Stopped':
                raise RobotError('STOP returned an unexpected reply')
            self._last_stop = {'acknowledged': True, 'at': utc_now()}
            return {'stop_acknowledged': True, 'at': self._last_stop['at'], 'physical_movement_verified': False}
        except RobotError as error:
            self._last_stop = {'acknowledged': False, 'at': utc_now(), 'error': str(error)}
            raise RobotError(f'STOP not acknowledged; motor state is unknown: {error}') from error

    async def move(self, direction, duration_s=.5, pwm_a=None, pwm_b=None, max_preparation_s=None):
        preparation_started = time.monotonic()
        if max_preparation_s is not None:
            finite(max_preparation_s, 'max_preparation_s', .01, 2)
        if self._closed:
            raise RobotError('Robot controller is closed')
        if direction not in self.DIRECTIONS:
            raise ValueError('Direction must be forward, backward, left or right')
        finite(duration_s, 'duration_s', .05, 5)
        if pwm_a is not None:
            pwm(pwm_a)
        if pwm_b is not None:
            pwm(pwm_b)
        async with self._control_lock:
            if self._active:
                raise RobotError('A movement is already active; call stop first')
            epoch = self._epoch
            move = {'command_id': uuid4().hex, 'direction': direction, 'requested_duration_s': duration_s,
                    'phase': 'preparing', 'movement_request_acknowledged': False,
                    'started_at': utc_now(), 'cancel': asyncio.Event()}
            self._active = move
            self._idle.clear()
        attempted = False
        error = None
        stop_error = None
        completion = 'duration_elapsed'
        try:
            if self.telemetry:
                data = await self.refresh()
                current_pwm = {'a': data['speed1'], 'b': data['speed2']}
            else:
                current_pwm = self._configured_pwm
            # Collision prevention belongs to the ESP32 safety task, not cached HTTP readings.
            a = (current_pwm['a'] if current_pwm else 200) if pwm_a is None else pwm_a
            b = (current_pwm['b'] if current_pwm else 200) if pwm_b is None and pwm_a is None else (a if pwm_b is None else pwm_b)
            if a == 0 and b == 0:
                raise ValueError('At least one PWM must be above zero')
            move['pwm'] = {'a': a, 'b': b}
            if epoch != self._epoch or move['cancel'].is_set():
                completion = 'operator_stop'
            else:
                if current_pwm != {'a': a, 'b': b}:
                    await self._set_pwm(a, b)
                if epoch != self._epoch or move['cancel'].is_set():
                    completion = 'operator_stop'
                else:
                    if max_preparation_s is not None and time.monotonic()-preparation_started > max_preparation_s:
                        raise RobotError('Movement preparation exceeded perception freshness budget')
                    move['phase'] = 'sending'
                    attempted = True
                    response = await self._get('/' + direction, {'duration_ms': max(50, round(duration_s * 1000))})
                    if f'<h1>{self.DIRECTIONS[direction]}</h1>' not in response.text:
                        raise RobotError('Direction request returned an unexpected acknowledgement')
                    move['movement_request_acknowledged'] = True
                    move['phase'] = 'waiting_to_stop'
                    try:
                        await asyncio.wait_for(move['cancel'].wait(), timeout=duration_s)
                        completion = 'operator_stop'
                    except asyncio.TimeoutError:
                        pass
        except asyncio.CancelledError:
            completion = 'cancelled'
            raise
        except (RobotError, ValueError) as caught:
            error = caught
            completion = 'failed'
        finally:
            # Also STOP after a late/uncertain movement reply or cancellation.
            # STOP remains necessary for legacy boards; newer boards also expire duration_ms locally.
            if attempted:
                with anyio.CancelScope(shield=True):
                    try:
                        await self.stop()
                    except RobotError as caught:
                        stop_error = caught
            move['phase'] = completion
            move['finished_at'] = utc_now()
            move['stop_acknowledged'] = self._last_stop['acknowledged'] if attempted and self._last_stop else None
            move['physical_movement_verified'] = False
            if error:
                move['error'] = str(error)
            if stop_error:
                move['stop_error'] = str(stop_error)
            self._last_move = self._public_move(move)
            self._active = None
            self._idle.set()
        if error or stop_error:
            raise RobotError('; '.join(str(item) for item in (error, stop_error) if item))
        return self._last_move

    async def close(self):
        if self._closed:
            return
        self._closed = True
        if self._collector:
            self._collector.cancel()
            with suppress(asyncio.CancelledError):
                await self._collector
        if self._active:
            with suppress(RobotError):
                await self.stop()
            # Let any late command reply reach its final STOP before closing HTTP.
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._idle.wait(), timeout=5)
        await self.http.aclose()
