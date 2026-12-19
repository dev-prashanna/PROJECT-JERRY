"""Codex MCP tools for the HTTP firmware in robot.main.cpp."""
from __future__ import annotations

import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
import os
from pathlib import Path
import time
from typing import Annotated, Literal

import anyio
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from robot_http import RobotHTTP


def board_url() -> str:
    configured = os.environ.get('VBMD_ROBOT_URL')
    if configured:
        return configured
    saved = Path(__file__).with_name('robot_url.txt')
    if saved.exists():
        return saved.read_text().strip()
    raise RuntimeError('Set VBMD_ROBOT_URL to the ESP32 webserver address')


robot = RobotHTTP(board_url(), safety_firmware=True)
motion_lock = asyncio.Lock()
motion_stop: asyncio.Event | None = None
last_action = 'No command sent by this MCP session'
READ = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
PWM = Annotated[int, Field(ge=0, le=255, strict=True)]
Duration = Annotated[float, Field(ge=.1, le=5, allow_inf_nan=False, strict=True)]
# The installed chassis wiring reverses the two straight-line commands.
ROUTE_DIRECTION = {'forward': 'forward', 'backward': 'backward', 'left': 'left', 'right': 'right'}

mcp = FastMCP('vbmd_http_robot', log_level='WARNING', instructions=(
    'Control the PHYSICAL ESP32 running jerry-ir-safety-1 at the configured HTTP address. '
    'read_sensors returns LDR and MPU6050; read_distances returns HC-SR04 measurements with validity. '
    'Only move when the operator authorizes physical motion. Movement is limited to 5 seconds '
    'by the ESP32 motion lease and a host STOP request. The ESP32 front IR blocks forward. '
    'The default motor PWM is 180 on both channels; honor an explicit operator PWM instead. '
    'A two-second request at PWM 200 is supported when the safety guard is ready; send duration_ms=2000. '
    'Acknowledgements do not prove wheel movement or physical stopping. Do not retry uncertain movement automatically. '
    'Call stop promptly on an operator stop request.'))


async def request(method, *args):
    try:
        return await asyncio.to_thread(method, *args)
    except (ConnectionError, ValueError, KeyError) as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool(annotations=READ)
async def read_sensors() -> dict:
    """Read one current LDR, pitch, roll and yaw snapshot from the ESP32."""
    values = await request(robot.sensors)
    return {'sensors': asdict(values), 'received_at': datetime.now(timezone.utc).isoformat(),
            'note': 'Yaw is integrated gyro drift, not absolute heading.'}


@mcp.tool(annotations=READ)
async def read_distances() -> dict:
    """Read front and rear HC-SR04 distances and validity from the ESP32."""
    return await request(robot.distances)


@mcp.tool(annotations=READ)
async def watch_sensors(duration_s: Annotated[float, Field(ge=.8, le=30, allow_inf_nan=False, strict=True)] = 5.,
                        interval_s: Annotated[float, Field(ge=.8, le=5, allow_inf_nan=False, strict=True)] = .8) -> dict:
    """Collect bounded sensor snapshots, without sending motor commands."""
    start = time.monotonic()
    samples = []
    while True:
        samples.append(await read_sensors())
        elapsed = time.monotonic() - start
        if elapsed >= duration_s or len(samples) >= 40:
            break
        await asyncio.sleep(min(interval_s, duration_s - elapsed))
    return {'samples': samples, 'elapsed_s': round(time.monotonic() - start, 3)}


@mcp.tool(annotations=WRITE)
async def set_pwm(pwm_a: PWM, pwm_b: PWM | None = None) -> dict:
    """Set motor 1 and motor 2 PWM (0..255), without starting movement."""
    global last_action
    if motion_lock.locked():
        raise ToolError('A move is active; stop it before changing PWM')
    async with motion_lock:
        b = pwm_a if pwm_b is None else pwm_b
        a_reply = await request(robot.set_speed, 1, pwm_a)
        b_reply = await request(robot.set_speed, 2, b)
        last_action = f'PWM set to {pwm_a}/{b}'
        return {'pwm_a': pwm_a, 'pwm_b': b, 'acknowledgements': [a_reply, b_reply]}


@mcp.tool(annotations=WRITE)
async def move(direction: Literal['forward', 'backward', 'left', 'right'],
               duration_s: Duration = .5, pwm_a: PWM = 180, pwm_b: PWM | None = None) -> dict:
    """Set PWM, request a 0.1–5 s ESP32 lease, then send STOP. No retries on uncertain requests."""
    global motion_stop, last_action
    if motion_lock.locked():
        raise ToolError('Another move or PWM change is active')
    async with motion_lock:
        stop_event = asyncio.Event()
        motion_stop = stop_event
        started = None
        elapsed_motion = 0.
        direction_reply = None
        stop_reply = None
        try:
            b = pwm_a if pwm_b is None else pwm_b
            safety = await request(robot.safety_status)
            if (safety.get('firmware') != 'jerry-ir-safety-1'
                    or safety.get('safetyTaskReady') is not True
                    or safety.get('frontIrConfigured') is not True
                    or safety.get('motorFault') or safety.get('emergencyStop')):
                raise ToolError('Required ESP32 safety firmware, motor guard or front IR is unavailable')
            if direction == 'forward' and safety.get('frontBlocked'):
                raise ToolError('Front IR reports a blocked forward path')
            await request(robot.set_speed, 1, pwm_a)
            if stop_event.is_set():
                raise ToolError('Movement cancelled before direction command')
            await request(robot.set_speed, 2, b)
            if stop_event.is_set():
                raise ToolError('Movement cancelled before direction command')
            # The response can be uncertain on timeout; never repeat it.
            route_direction = ROUTE_DIRECTION[direction]
            direction_reply = await request(robot.start, route_direction, round(duration_s * 1000))
            started = time.monotonic()
            last_action = f'{direction} requested via /{route_direction} at PWM {pwm_a}/{b}'
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=duration_s)
            except TimeoutError:
                pass
            elapsed_motion = time.monotonic() - started
        finally:
            motion_stop = None
            # Shield STOP from task cancellation and keep the exception visible
            # if the board cannot confirm the request.
            with anyio.CancelScope(shield=True):
                try:
                    stop_reply = await request(robot.stop)
                    last_action = 'STOP acknowledged after move'
                except ToolError:
                    last_action = 'STOP unconfirmed after move'
                    raise
        return {'direction': direction, 'route': '/'+ROUTE_DIRECTION[direction], 'duration_s_requested': duration_s,
                'elapsed_before_stop_request_s': round(elapsed_motion, 3),
                'pwm_a': pwm_a, 'pwm_b': b, 'direction_ack': direction_reply,
                'stop_ack': stop_reply, 'physical_motion_verified': False}


@mcp.tool(annotations=WRITE)
async def stop() -> dict:
    """Request STOP immediately, independently of a running move tool."""
    global last_action
    if motion_stop is not None:
        motion_stop.set()
    reply = await request(robot.stop)
    last_action = 'STOP acknowledged'
    return {'stop_ack': reply, 'physical_stop_verified': False}


@mcp.tool(annotations=READ)
async def get_status() -> dict:
    """Read this MCP process's command state; does not claim board motor state."""
    return {'board_url': robot.base_url, 'motion_tool_active': motion_lock.locked(),
            'last_action': last_action, 'board_motor_state': 'unknown; no status endpoint'}


def main() -> None:
    mcp.run(transport='stdio')


if __name__ == '__main__':
    main()
