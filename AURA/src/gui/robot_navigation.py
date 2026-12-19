"""Bounded physical navigation from fresh relative depth and front range."""
from __future__ import annotations

import math
import json
import threading
import time
from dataclasses import dataclass

import numpy as np

from robot_http import RobotHTTP


@dataclass(frozen=True)
class SectorGrid:
    costs: tuple[float, float, float]
    chosen: int
    usable: bool


def score_sectors(depth: np.ndarray) -> SectorGrid:
    """Relative inverse depth: lower costs look farther; no metric claim."""
    if depth is None or depth.ndim != 2 or min(depth.shape) < 20:
        return SectorGrid((math.inf,) * 3, 1, False)
    finite = np.isfinite(depth)
    if float(finite.mean()) < .95:
        return SectorGrid((math.inf,) * 3, 1, False)
    lo, hi = np.percentile(depth[finite], [2, 98])
    if hi - lo < 1e-6:
        return SectorGrid((math.inf,) * 3, 1, False)
    proximity = np.clip((depth - lo) / (hi - lo), 0, 1)
    h, w = depth.shape
    costs = []
    for left, right in ((.06, .34), (.34, .66), (.66, .94)):
        roi = proximity[int(.20*h):int(.70*h), int(left*w):int(right*w)]
        costs.append(float(np.percentile(roi, 80) + .7 * np.mean(roi > .72)))
    chosen = int(np.argmin(costs))
    if costs[1] <= costs[chosen] + .08:
        chosen = 1
    return SectorGrid(tuple(costs), chosen, True)


class RoverNavigator:
    """One worker owns bounded pulses. STOP can interrupt any pending decision."""
    def __init__(self, depth_service, url: str):
        self.depth_service = depth_service
        self.robot = RobotHTTP(url, timeout=1.0, safety_firmware=True)
        self._stop = threading.Event()
        self._thread = None
        self._lock = threading.Lock()
        self.state = 'Stopped'
        self.grid = SectorGrid((math.inf,) * 3, 1, False)

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name='jerry-rover-navigation')
        self._thread.start()

    def stop(self):
        self._stop.set()
        with self._lock:
            self.state = 'Stopped by operator'
        try:
            self.robot.stop()
        except ConnectionError:
            with self._lock:
                self.state = 'STOP unconfirmed; board lease will expire'

    def close(self):
        self.stop()
        if self._thread:
            self._thread.join(timeout=2)

    def snapshot(self):
        with self._lock:
            return self.state, self.grid

    def preview(self, frame):
        """Refresh visual scores without arming movement or contacting the rover."""
        grid = (score_sectors(frame.depth) if frame is not None and frame.age_s <= .45
                else SectorGrid((math.inf,) * 3, 1, False))
        with self._lock:
            self.grid = grid
        return grid

    def _set(self, state, grid=None):
        with self._lock:
            self.state = state
            if grid is not None:
                self.grid = grid

    def _pulse(self, direction):
        if self._stop.is_set():
            return
        self.robot.start(direction)
        try:
            self._stop.wait(.12)
        finally:
            self.robot.stop()

    def _run(self):
        turned = 0.0
        last_frame = None
        try:
            self.robot.set_speed(1, 120)
            self.robot.set_speed(2, 120)
            deadline = time.monotonic() + 120
            while not self._stop.is_set() and time.monotonic() < deadline:
                frame = self.depth_service.latest() if self.depth_service else None
                if frame is None or frame.age_s > .45 or frame.frame_id == last_frame:
                    self._set('Waiting for fresh depth')
                    self._stop.wait(.1)
                    continue
                last_frame = frame.frame_id
                grid = score_sectors(frame.depth)
                self._set('Checking rover', grid)
                if not grid.usable:
                    self._set('Depth unreliable; stopped')
                    break
                board = json.loads(self.robot._get('getSensorData'))
                if board.get('firmware') != 'jerry-ir-safety-1' or board.get('motorFault') or not board.get('safetyTaskReady'):
                    self._set('Rover guard unavailable; stopped')
                    break
                distances = self.robot.distances()
                front = distances.get('front', {})
                clear = (front.get('valid') is True and isinstance(front.get('distance_cm'), (int, float))
                         and isinstance(front.get('raw_cm'), (int, float))
                         and front['distance_cm'] >= 60 and front['raw_cm'] >= 60
                         and front.get('sample_age_ms', 1000) <= 300)
                if frame.age_s > .45:
                    self._set('Depth aged during rover check; waiting', grid)
                    continue
                if not self._stop.is_set() and grid.chosen == 1 and clear and board.get('frontBlocked') is False:
                    self._set(f'Forward: {front["distance_cm"]:.0f} cm', grid)
                    self._pulse('forward')
                    turned = 0.0
                elif not self._stop.is_set() and turned < .6:
                    direction = 'left' if grid.costs[0] <= grid.costs[2] else 'right'
                    self._set(f'Turning {direction}; forward clearance unconfirmed', grid)
                    self._pulse(direction)
                    turned += .12
                else:
                    self._set('No confirmed forward path; stopped', grid)
                    break
                self._stop.wait(.1)
            if time.monotonic() >= deadline:
                self._set('Two minute mission limit reached')
        except Exception as exc:
            self._set(f'Navigation stopped: {exc}')
        finally:
            self._stop.set()
            try:
                self.robot.stop()
            except ConnectionError:
                self._set('STOP unconfirmed; board lease will expire')
