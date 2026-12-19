"""Auto-launch and stop supervision for the JERRY OpenCode exploration session.

start_explorer() spawns `opencode run --agent jerry-explorer` with the
bootstrap message, supervises it (restarting with --continue if the model
ends its turn while exploration has not been stopped), and records the PID.
stop_explorer() sets the stop flag, kills the session process group and
sends STOP to the robot so motors halt even if the agent is gone.
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = PROJECT_ROOT / "logs"
SESSION_LOG = LOG_DIR / "opencode_exploration_session.log"
PID_FILE = LOG_DIR / "opencode_exploration.pid"
STOP_FLAG = LOG_DIR / "opencode_exploration.stop"
EXPLORATION_LOG = LOG_DIR / "opencode_exploration.log"

BOOTSTRAP_MESSAGE = (
    "Open-world exploration session starting now. Establish and verify your connection "
    "to the robot control interface, sensor telemetry, camera stream and depth grid, "
    "then immediately begin the mandatory sense -> plan -> act loop: inspect full state, "
    "choose a direction, move for 2 seconds at PWM 200, stop, re-inspect, repeat. "
    "Motor PWM is fixed at 200 - never change speeds. Explore freely until the "
    "operator explicitly tells you to stop."
)
CONTINUE_MESSAGE = (
    "Continue the open-world exploration loop exactly as instructed: inspect state, "
    "move for 2 seconds at PWM 200, stop, re-inspect. Motor PWM stays at 200. "
    "Do not summarize or end the session."
)

_supervisor: threading.Thread | None = None
_process: subprocess.Popen | None = None
_lock = threading.Lock()


def _log(event: str, *fields, **named) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    parts = [str(value) for value in fields]
    parts += [f"{key}={value}" for key, value in named.items()]
    line = (
        datetime.now(timezone.utc).isoformat(timespec="seconds")
        + f" [{event}] "
        + " ".join(parts)
        + "\n"
    )
    with EXPLORATION_LOG.open("a", encoding="utf-8") as handle:
        handle.write(line)


def _opencode_binary() -> str:
    found = shutil.which("opencode")
    if found:
        return found
    candidate = Path.home() / ".local/share/opencode/bin/opencode"
    if candidate.exists():
        return str(candidate)
    raise FileNotFoundError("opencode CLI not found on PATH")


def _stopping() -> bool:
    return STOP_FLAG.exists()


def _spawn(args: list[str]) -> subprocess.Popen:
    SESSION_LOG.parent.mkdir(parents=True, exist_ok=True)
    handle = SESSION_LOG.open("a", encoding="utf-8")
    handle.write(
        f"\n===== {datetime.now(timezone.utc).isoformat(timespec='seconds')} "
        f"spawn: {' '.join(args)} =====\n"
    )
    handle.flush()
    return subprocess.Popen(
        args,
        cwd=str(PROJECT_ROOT),
        stdout=handle,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
        env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)},
    )


def _supervise(process: subprocess.Popen, restart: int = 0) -> None:
    process.wait()
    if _stopping():
        _log("session", "ended after stop request")
        return
    code = process.returncode
    _log("session", f"exited code={code} restart={restart}; restarting with --continue")
    time.sleep(3.0)
    if _stopping():
        return
    with _lock:
        global _process, _supervisor
        if _stopping():
            return
        try:
            new_process = _spawn(
                [_opencode_binary(), "run", "--continue", "--agent", "jerry-explorer",
                 CONTINUE_MESSAGE]
            )
        except Exception as exc:  # noqa: BLE001
            _log("session", f"restart failed: {exc}")
            _process, _supervisor = None, None
            return
        _process = new_process
        PID_FILE.write_text(str(new_process.pid), encoding="utf-8")
        _supervisor = threading.Thread(
            target=_supervise, args=(new_process, restart + 1), daemon=True
        )
        _supervisor.start()


def start_explorer() -> subprocess.Popen | None:
    """Launch the exploration session unless disabled; returns the Popen or None."""
    global _process, _supervisor
    if os.environ.get("JERRY_OPENCODE_AUTOSTART", "1") == "0":
        _log("session", "autostart disabled (JERRY_OPENCODE_AUTOSTART=0)")
        return None
    with _lock:
        if _process is not None and _process.poll() is None:
            _log("session", "already running")
            return _process
        STOP_FLAG.unlink(missing_ok=True)
        try:
            process = _spawn(
                [_opencode_binary(), "run", "--agent", "jerry-explorer",
                 BOOTSTRAP_MESSAGE]
            )
        except Exception as exc:  # noqa: BLE001
            _log("session", f"launch failed: {exc}")
            return None
        _process = process
        PID_FILE.write_text(str(process.pid), encoding="utf-8")
        _log("session", f"started pid={process.pid} agent=jerry-explorer")
        _supervisor = threading.Thread(target=_supervise, args=(process,), daemon=True)
        _supervisor.start()
        return process


def stop_explorer(halt_motors: bool = True) -> dict:
    """Stop the exploration session and halt the motors. Safe to call repeatedly."""
    result = {"session_stopped": False, "motors_stop": None}
    STOP_FLAG.write_text(datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         encoding="utf-8")
    with _lock:
        process = _process
    if process is not None and process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            deadline = time.monotonic() + 5.0
            while process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.1)
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=3.0)
            result["session_stopped"] = True
        except (ProcessLookupError, PermissionError) as exc:
            _log("shutdown", f"session kill failed: {exc}")
    elif process is None and PID_FILE.exists():
        # Stop script runs in a fresh process; kill the recorded session group.
        try:
            pid = int(PID_FILE.read_text().strip())
            os.killpg(pid, signal.SIGTERM)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                try:
                    os.killpg(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
            else:
                try:
                    os.killpg(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            result["session_stopped"] = True
        except (ValueError, ProcessLookupError, PermissionError) as exc:
            _log("shutdown", f"pid-file kill failed: {exc}")
    PID_FILE.unlink(missing_ok=True)
    if halt_motors:
        result["motors_stop"] = _halt_motors()
    _log("shutdown", f"session_stopped={result['session_stopped']}",
         f"motors_stop={result['motors_stop']}")
    return result


def _halt_motors() -> str:
    try:
        url = os.environ.get("VBMD_ROBOT_URL") or (
            (PROJECT_ROOT / "robot_url.txt").read_text().strip()
        )
        target = url.rstrip("/") + "/stop"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(target, timeout=3.0) as response:
            return f"ack={response.read().decode('utf-8', 'replace')[:120]}"
    except Exception as exc:  # noqa: BLE001
        return f"error={exc}"


def main() -> None:
    """Standalone supervisor: start the session and keep supervising until stopped."""
    process = start_explorer()
    if process is None:
        raise SystemExit(1)
    while True:
        time.sleep(2.0)
        with _lock:
            current = _process
        if _stopping() and (current is None or current.poll() is not None):
            break


if __name__ == "__main__":
    main()
