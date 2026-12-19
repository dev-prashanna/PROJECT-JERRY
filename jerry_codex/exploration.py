"""A bounded, inspect-before-every-move controller for the physical JERRY.

Codex chooses directions. This module owns the motion gates and never retries a
direction request whose outcome is uncertain.
"""
from __future__ import annotations

import math
import json
import os
from pathlib import Path
import threading
import time
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

from robot_http import RobotHTTP

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def board_url() -> str:
    url = os.environ.get('VBMD_ROBOT_URL')
    if not url:
        path = PROJECT_ROOT / 'robot_url.txt'
        if not path.is_file():
            raise ExplorationError('Set VBMD_ROBOT_URL or create robot_url.txt')
        url = path.read_text().strip()
    return url


def read_board(path: str, *, timeout: float = 2.0) -> dict:
    opener = build_opener(ProxyHandler({}))
    with opener.open(Request(board_url().rstrip('/') + '/' + path), timeout=timeout) as response:
        return json.loads(response.read().decode('utf-8'))


def read_aura(method: str, **params) -> dict:
    import sys
    aura_path = str(PROJECT_ROOT / 'AURA')
    if aura_path not in sys.path:
        sys.path.insert(0, aura_path)
    from aura_mcp.ipc import call
    return call(method, **params)


class ExplorationError(RuntimeError):
    pass


class Exploration:
    MAX_SECONDS = 60.0
    MAX_MOVES = 20
    PULSE_SECONDS = 0.35
    PWM = 60
    MAX_INSPECTION_AGE = 3.0

    def __init__(self, robot_factory=None, sensor_reader=None, aura_reader=None, clock=None):
        self.robot_factory = robot_factory or (lambda: RobotHTTP(board_url(), timeout=2.0, safety_firmware=True))
        self.sensor_reader = sensor_reader or read_board
        self.aura_reader = aura_reader or read_aura
        self.clock = clock or time.monotonic
        self._lock = threading.RLock()
        self._moving = False
        self._mission = None
        self._inspection = None
        self._moves = 0

    def start(self) -> dict:
        with self._lock:
            if self._moving or self._mission is not None:
                raise ExplorationError('An exploration session is already active')
            self._mission = {'id': uuid4().hex, 'deadline': self.clock() + self.MAX_SECONDS}
            self._inspection = None
            self._moves = 0
            return {'session_id': self._mission['id'], 'max_seconds': self.MAX_SECONDS,
                    'max_moves': self.MAX_MOVES, 'pulse_s': self.PULSE_SECONDS,
                    'pwm': self.PWM, 'state': 'awaiting_inspection'}

    def _require_session(self, session_id: str) -> None:
        if self._mission is None or session_id != self._mission['id']:
            raise ExplorationError('No matching active exploration session')
        if self.clock() >= self._mission['deadline'] or self._moves >= self.MAX_MOVES:
            self._mission = None
            self._inspection = None
            raise ExplorationError('Exploration budget expired; start a new authorized session')

    @staticmethod
    def _distance(value, name: str) -> float:
        try:
            distance = float(value)
        except (TypeError, ValueError) as exc:
            raise ExplorationError(f'{name} distance is unavailable') from exc
        if not math.isfinite(distance) or distance < 0:
            raise ExplorationError(f'{name} distance is invalid')
        return distance

    def inspect(self, session_id: str) -> dict:
        with self._lock:
            self._require_session(session_id)
            if self._moving:
                raise ExplorationError('Cannot inspect during a move')
            self._inspection = None
            try:
                board = self.sensor_reader('getSensorData', timeout=2.0)
                if (board.get('firmware') != 'jerry-ir-safety-1'
                        or board.get('safetyTaskReady') is not True
                        or board.get('frontIrConfigured') is not True):
                    raise ExplorationError('Required safety firmware, motor guard or front IR is unavailable')
                front = self._distance(board.get('frontDist'), 'front')
                rear = self._distance(board.get('backDist'), 'rear')
                if board.get('emergencyStop') or board.get('motorFault'):
                    raise ExplorationError('Board reports emergency stop or motor fault')
                camera = self.aura_reader('get_camera_frame', save_image=True)
                depth = self.aura_reader('get_depth_map', save_image=False)
                if float(camera.get('age_s', math.inf)) > 2.0 or not camera.get('image_path'):
                    raise ExplorationError('Camera frame is missing or stale')
                if float(depth.get('age_s', math.inf)) > 2.0:
                    raise ExplorationError('Depth frame is stale')
                grid = (depth.get('grid') or {}).get('scores')
                if not grid or len(grid) != 3 or any(len(row) != 4 or any(
                        value is None or not math.isfinite(float(value)) for value in row) for row in grid):
                    raise ExplorationError('Depth grid is incomplete')
            except ExplorationError:
                raise
            except Exception as exc:
                raise ExplorationError(f'Inspection failed: {exc}') from exc
            token = uuid4().hex
            self._inspection = {'token': token, 'at': self.clock(), 'front': front,
                                'rear': rear, 'blocked': bool(board.get('frontBlocked'))}
            return {'inspection_id': token, 'front_cm': front, 'rear_cm': rear,
                    'front_ir_detected': board.get('frontIrDetected'),
                    'front_blocked': board.get('frontBlocked'),
                    'imu': {key: board.get(key) for key in ('pitch', 'roll', 'yaw')},
                    'camera': camera, 'depth': depth,
                    'remaining_moves': self.MAX_MOVES - self._moves,
                    'note': 'Depth is relative inverse depth; 1 means near, not metres.'}

    def move(self, session_id: str, inspection_id: str, direction: str) -> dict:
        if direction not in ('forward', 'backward', 'left', 'right'):
            raise ExplorationError('Invalid direction')
        with self._lock:
            self._require_session(session_id)
            state = self._inspection
            self._inspection = None  # one inspection authorizes at most one attempt
            if self._moving or state is None or state['token'] != inspection_id:
                raise ExplorationError('A fresh unused inspection is required')
            if self.clock() - state['at'] > self.MAX_INSPECTION_AGE:
                raise ExplorationError('Inspection expired; inspect again')
            if direction == 'forward' and (state['front'] < 30 or state['blocked']):
                raise ExplorationError('Forward clearance is insufficient')
            if direction == 'backward' and state['rear'] < 30:
                raise ExplorationError('Rear clearance is insufficient')
            if direction in ('left', 'right') and state['front'] < 20 and state['rear'] < 20:
                raise ExplorationError('Both front and rear are too close for a turn')
            self._moving = True
            self._moves += 1
        robot = None
        reply = None
        stop_reply = None
        error = None
        started = self.clock()
        try:
            robot = self.robot_factory()
            with self._lock:
                self._require_session(session_id)
                # A closed dashboard must invalidate a previously captured frame.
                self.aura_reader('get_status')
                self._require_session(session_id)
                if self.clock() - state['at'] > self.MAX_INSPECTION_AGE:
                    raise ExplorationError('Inspection expired during motion preparation')
                robot.set_speed(1, self.PWM)
                robot.set_speed(2, self.PWM)
                robot._sequence = max(robot._sequence + 1, int(time.time() * 1000) * 1000)
                reply = robot._get(direction, seq=robot._sequence,
                                   duration_ms=round(self.PULSE_SECONDS * 1000))
            time.sleep(self.PULSE_SECONDS)
        except Exception as exc:
            error = str(exc)
        finally:
            if robot is not None:
                try:
                    stop_reply = robot.stop()
                except Exception as exc:
                    error = f'{error or "Move completed"}; STOP failed: {exc}'
            with self._lock:
                self._moving = False
                if error:
                    self._mission = None
        if error:
            raise ExplorationError(f'Movement outcome uncertain: {error}. Do not retry automatically.')
        return {'direction': direction, 'direction_ack': reply, 'stop_ack': stop_reply,
                'elapsed_s': round(self.clock() - started, 3),
                'physical_motion_verified': False,
                'remaining_moves': self.MAX_MOVES - self._moves,
                'state': 'awaiting_inspection'}

    def stop(self) -> dict:
        with self._lock:
            self._mission = None
            self._inspection = None
        try:
            reply = self.robot_factory().stop()
        except Exception as exc:
            raise ExplorationError(f'STOP acknowledgement unavailable: {exc}') from exc
        return {'stop_ack': reply, 'physical_stop_verified': False}
