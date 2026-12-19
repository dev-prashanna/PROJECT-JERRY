"""MCP bridge giving OpenCode full JERRY robot control and perception.

Tools:
    explore_state  - one-shot inspection: ultrasonics, front IR, MPU6050,
                     camera frame and depth grid scores.
    explore_move   - exactly one 2-second movement, then STOP (board lease
                     duration_ms=2000 plus a host-side STOP confirmation).
    explore_stop   - immediate STOP, independent of any running move.

Every call appends a line to logs/opencode_exploration.log so each
inspect -> move -> stop cycle is auditable. Front collision prevention
stays in firmware; this bridge never re-implements it.
"""
from __future__ import annotations

import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from robot_http import RobotHTTP  # noqa: E402  (path set above)

LOG_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOG_DIR / "opencode_exploration.log"
MOVE_DURATION_S = 2.0
MOVE_DURATION_MS = 2000
PWM = 200

READ = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=True)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=True)

mcp = FastMCP("jerry-explore", log_level="WARNING", instructions=(
    "Open-world exploration bridge for the JERRY robot. "
    "explore_state returns front/rear ultrasonics, front IR status, MPU6050, "
    "a saved camera frame and 3x4 depth grid scores (normalized inverse depth, "
    "1=near). explore_move always runs exactly 2 seconds at PWM 200 and then "
    "sends STOP; never call two moves concurrently. explore_stop halts motors "
    "immediately. Front collision avoidance is enforced by robot firmware - do "
    "not emulate it. After every move, call explore_state again before planning "
    "the next move."))


def board_url() -> str:
    import os
    configured = os.environ.get("VBMD_ROBOT_URL")
    if configured:
        return configured.strip()
    saved = PROJECT_ROOT / "robot_url.txt"
    if saved.exists():
        return saved.read_text().strip()
    raise RuntimeError("Set VBMD_ROBOT_URL or create robot_url.txt with the ESP32 address")


def _robot() -> RobotHTTP:
    return RobotHTTP(board_url(), timeout=5.0, safety_firmware=True)


_robot_lock = threading.Lock()
_motion_lock = threading.Lock()
_pwm_ready = False


def _ensure_pwm(robot: RobotHTTP) -> int:
    """Pin both motor PWMs to PWM (200) once per bridge process."""
    global _pwm_ready
    if _pwm_ready:
        return PWM
    robot.set_speed(1, PWM)
    robot.set_speed(2, PWM)
    _pwm_ready = True
    _log("pwm", f"motor1={PWM}", f"motor2={PWM}", "ack=set")
    return PWM


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _log(event: str, *fields, **named) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    parts = [str(value) for value in fields]
    parts += [f"{key}={value}" for key, value in named.items()]
    line = f"{_now()} [{event}] " + " ".join(parts) + "\n"
    with LOG_FILE.open("a", encoding="utf-8") as handle:
        handle.write(line)


def _http_get(path: str, timeout: float = 5.0, **params: int) -> dict:
    import json
    from urllib.parse import urlencode, urlsplit
    from urllib.request import ProxyHandler, Request, build_opener

    url = board_url().rstrip("/") + "/" + path
    if params:
        url += "?" + urlencode(params)
    opener = build_opener(ProxyHandler({}))
    with opener.open(Request(url), timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _aura_call(method: str, **params):
    """Call the running AURA dashboard over its private Unix socket."""
    aura_root = str(PROJECT_ROOT / "AURA")
    if aura_root not in sys.path:
        sys.path.insert(0, aura_root)
    from aura_mcp.ipc import call  # noqa: PLC0415 - imported lazily
    return call(method, **params)


@mcp.tool(annotations=READ)
def explore_state() -> dict:
    """Inspect everything before a move: ultrasonics, front IR, MPU6050, camera frame, depth grid scores."""
    snapshot: dict = {"timestamp": _now(), "tool": "explore_state"}

    try:
        sensor_data = None
        last_error = None
        for _attempt in range(2):
            try:
                sensor_data = _http_get("getSensorData", timeout=8.0)
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                time.sleep(0.5)
        if sensor_data is None:
            raise RuntimeError(f"getSensorData failed after retry: {last_error}")
        try:
            distances = _http_get("distances")
        except Exception:  # noqa: BLE001 - telemetry still usable without it
            distances = {"error": "distances endpoint unavailable"}
        snapshot["robot"] = {
            "firmware": sensor_data.get("firmware"),
            "front_distance_cm": sensor_data.get("frontDist"),
            "back_distance_cm": sensor_data.get("backDist"),
            "front_ir_detected": sensor_data.get("frontIrDetected"),
            "front_ir_configured": sensor_data.get("frontIrConfigured"),
            "front_blocked": sensor_data.get("frontBlocked"),
            "emergency_stop": sensor_data.get("emergencyStop"),
            "motor_fault": sensor_data.get("motorFault"),
            "motion": sensor_data.get("motion"),
            "imu": {
                "pitch": sensor_data.get("pitch"),
                "roll": sensor_data.get("roll"),
                "yaw": sensor_data.get("yaw"),
            },
            "ldr_value": sensor_data.get("ldrValue"),
            "distances": distances,
        }
    except Exception as exc:  # noqa: BLE001 - report, never crash the agent
        snapshot["robot"] = {"error": str(exc)}

    try:
        camera = _aura_call("get_camera_frame", save_image=True)
        snapshot["camera"] = camera
    except Exception as exc:  # noqa: BLE001
        snapshot["camera"] = {"error": str(exc)}

    try:
        depth = _aura_call("get_depth_map", save_image=True)
        snapshot["depth"] = depth
    except Exception as exc:  # noqa: BLE001
        snapshot["depth"] = {"error": str(exc)}

    robot = snapshot.get("robot", {})
    depth_info = snapshot.get("depth", {})
    grid = depth_info.get("grid")
    camera_info = snapshot.get("camera", {})
    _log(
        "inspect",
        f"front={robot.get('front_distance_cm')}cm",
        f"back={robot.get('back_distance_cm')}cm",
        f"ir={'OBJECT' if robot.get('front_ir_detected') else 'clear'}",
        f"imu=(p={robot.get('imu', {}).get('pitch')},"
        f"r={robot.get('imu', {}).get('roll')},y={robot.get('imu', {}).get('yaw')})",
        f"camera={camera_info.get('image_path') or camera_info.get('error', 'unavailable')}",
        f"depth_grid={grid.get('scores') if grid else depth_info.get('error', 'unavailable')}",
    )
    return snapshot


@mcp.tool(annotations=WRITE)
def explore_move(
    direction: Literal["forward", "backward", "left", "right"],
) -> dict:
    """Move in one direction for exactly 2 seconds, then send STOP. Never call concurrently."""
    if _motion_lock.locked():
        raise ToolError("Another exploration move is active")
    with _motion_lock:
        started_wall = _now()
        t0 = time.monotonic()
        start_reply = None
        stop_reply = None
        error = None
        robot = _robot()
        try:
            with _robot_lock:
                pwm = _ensure_pwm(robot)
                robot._sequence = max(robot._sequence + 1, int(time.time() * 1000) * 1000)
                start_reply = robot._get(
                    direction, seq=robot._sequence, duration_ms=MOVE_DURATION_MS
                )
            # Board lease also stops at 2000 ms; host STOP confirms afterwards.
            time.sleep(MOVE_DURATION_S)
            with _robot_lock:
                stop_reply = robot.stop()
        except Exception as exc:  # noqa: BLE001
            error = str(exc)
            try:
                with _robot_lock:
                    stop_reply = robot.stop()
            except Exception as stop_exc:  # noqa: BLE001
                error = f"{error}; stop also failed: {stop_exc}"
        elapsed = round(time.monotonic() - t0, 3)
        result = {
            "direction": direction,
            "duration_s": MOVE_DURATION_S,
            "pwm": PWM,
            "elapsed_s": elapsed,
            "started_at": started_wall,
            "direction_ack": start_reply,
            "stop_ack": stop_reply,
            "stop_confirmed": stop_reply is not None and error is None,
            "error": error,
            "physical_motion_verified": False,
            "note": "Firmware front IR still blocks forward automatically.",
        }
        _log(
            "move",
            f"direction={direction}",
            f"duration_s={MOVE_DURATION_S}",
            f"pwm={PWM}",
            f"elapsed_s={elapsed}",
            f"stop_confirmed={result['stop_confirmed']}",
            f"ack={start_reply!r}",
            f"error={error or 'none'}",
        )
        if error:
            raise ToolError(error)
        return result


@mcp.tool(annotations=WRITE)
def explore_stop() -> dict:
    """Stop both motors immediately, independent of any running move."""
    with _robot_lock:
        try:
            reply = _robot().stop()
            error = None
        except Exception as exc:  # noqa: BLE001
            reply = None
            error = str(exc)
    _log("stop", f"ack={reply!r}", f"error={error or 'none'}")
    if error:
        raise ToolError(f"STOP failed: {error}")
    return {"stop_ack": reply, "stopped_at": _now(), "physical_stop_verified": False}


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
