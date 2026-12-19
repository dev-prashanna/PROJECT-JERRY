"""Local stdio MCP for the physical ESP32; launch with run_esp32_mcp.sh."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import os
import time
from typing import Annotated, Literal

from mcp.server.fastmcp import Context, FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from .controller import Robot, RobotError

PWM = Annotated[int, Field(ge=0, le=255, strict=True)]
Duration = Annotated[float, Field(ge=.05, le=5, allow_inf_nan=False, strict=True)]
READ = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
robot = None


@asynccontextmanager
async def lifespan(server):
    global robot
    robot = Robot(telemetry=os.environ.get('ESP32_MCP_TELEMETRY', '0') == '1')
    await robot.start()
    try:
        yield {}
    finally:
        import anyio
        with anyio.CancelScope(shield=True):
            await robot.close()
        robot = None


mcp = FastMCP('esp32_robot', lifespan=lifespan, log_level='WARNING', instructions=(
    'Control the PHYSICAL ESP32 robot running the adapted robot.ino, not Gazebo. '
    'Start with get_status. Sensor telemetry is disabled by default: status reports host history without contacting the board. '
    'Only when explicitly enabled, read distances in centimetres; null means unavailable, never clear space. '
    'The ESP32 enforces directional 13 cm sonar interlocks: front blocks forward, rear blocks backward, both block turns. Null echoes never clear a known obstacle. '
    'Only call move for operator-authorized physical movement. Use a conservative PWM such as 60 unless the operator specifies another value. '
    'move is a finite HOST-timed command and sends STOP before returning; no uncertain motor request is retried. '
    'Updated firmware enforces movement duration locally; sensor-free status does not verify firmware capabilities. Older firmware relies on host STOP. '
    'Do not claim measured travel, actual wheel movement, or a guaranteed physical stopping distance. '
    'set_pwm configures values for the next movement; stop before changing PWM during an active MCP move. '
    'A direction acknowledgement does not prove continuous motion: the sonars may stop it early. '
    'Call stop immediately on an operator stop request. Reconcile get_status after uncertain requests; never blindly replay movement. '
    'Distance receipt age is known; exact sonar sample ages are not provided by this firmware.'))


def current():
    if robot is None:
        raise ToolError('Robot connection is not initialized')
    return robot


async def invoke(method, *args):
    try:
        return await method(*args)
    except (RobotError, ValueError) as error:
        raise ToolError(str(error)) from error


@mcp.tool(annotations=READ)
async def get_status() -> dict:
    """Read host command history without network I/O by default. Does not prove current board connectivity. Optional telemetry mode includes sensors."""
    return await current().status()


@mcp.tool(annotations=READ)
async def read_distances() -> dict:
    """Requires opt-in telemetry. Read latest raw/filtered centimetres, validity, timestamp and age. Disabled mode sends no request."""
    return await current().distances()


@mcp.tool(annotations=READ)
async def watch_distances(duration_s: Annotated[float, Field(ge=.2, le=10, allow_inf_nan=False, strict=True)] = 2.,
                          interval_s: Annotated[float, Field(ge=.2, le=2, allow_inf_nan=False, strict=True)] = .2,
                          ctx: Context = None) -> dict:
    """Requires opt-in telemetry. Observe distances for a bounded interval, at most 51 snapshots. Does not move the robot."""
    started = time.monotonic()
    samples = []
    while True:
        samples.append(await current().distances())
        elapsed = time.monotonic() - started
        if ctx is not None:
            await ctx.report_progress(progress=min(elapsed, duration_s), total=duration_s,
                                      message=f'Distance snapshots: {len(samples)}')
        if elapsed >= duration_s or len(samples) >= 51:
            break
        await asyncio.sleep(min(interval_s, duration_s - elapsed))
    return {'samples': samples, 'elapsed_s': round(time.monotonic() - started, 3),
            'note': 'Snapshots may share a receipt timestamp when Wi-Fi is slower than the requested interval.'}


@mcp.tool(annotations=WRITE)
async def set_pwm(pwm_a: PWM, pwm_b: PWM | None = None) -> dict:
    """Configure motor A/B PWM (0–255); omit B to match A. Does not start motion. Applies on next direction command; stop an MCP move first."""
    return await invoke(current().set_pwm, pwm_a, pwm_b)


@mcp.tool(annotations=WRITE)
async def move(direction: Literal['forward', 'backward', 'left', 'right'], duration_s: Duration = .5,
               pwm_a: PWM | None = None, pwm_b: PWM | None = None,
               max_preparation_s: Annotated[float, Field(ge=.01, le=2, allow_inf_nan=False)] | None = None) -> dict:
    """Call a motor direction for a finite host-timed duration, then STOP. Optional PWM overrides; otherwise uses board settings. No automatic retries."""
    return await invoke(current().move, direction, duration_s, pwm_a, pwm_b, max_preparation_s)


@mcp.tool(annotations=WRITE)
async def stop() -> dict:
    """Request STOP immediately, independently of pending movement/watch tools. Returns board acknowledgement, not measured wheel motion."""
    return await invoke(current().stop)


@mcp.resource('robot://distances', mime_type='application/json')
async def distance_resource() -> str:
    """Latest front/rear centimetres with connection and receipt freshness."""
    return json.dumps(await current().distances(), allow_nan=False)


def main():
    mcp.run(transport='stdio')


if __name__ == '__main__':
    main()
