# JERRY ↔ OpenCode Open-World Exploration

OpenCode runs as the autonomous control agent for the physical JERRY robot:
sense → plan → act in a mandatory 2-second move loop, with front collision
prevention left entirely to ESP32 firmware.

## Components

| File | Role |
| --- | --- |
| `.opencode/agent/jerry-explorer.md` | The Open-World Exploration system prompt (primary agent) |
| `opencode.json` | Project config; registers the `jerry-explore` MCP server |
| `jerry_opencode/mcp_server.py` | MCP tools: `explore_state`, `explore_move` (fixed 2 s at PWM 200 + STOP), `explore_stop` |
| `jerry_opencode/launcher.py` | Auto-launch/supervise/stop the `opencode run` session (also runs standalone: `python -m jerry_opencode.launcher`) |
| `AURA/aura_mcp/service.py` | `get_depth_map` now returns a 3×4 grid of normalized inverse-depth scores (1 = near) |
| `AURA/src/gui/main_window.py` | Starts the session when the JERRY GUI opens; stops it (and motors) on exit |
| `scripts/start_jerry_exploration.sh` | Manual start: launches the supervisor + session (PWM 200) |
| `scripts/stop_jerry_exploration.sh` | One-command user stop: kills the session and halts motors |
| `logs/opencode_exploration.log` | Cycle log: inspect / move / stop lines with UTC timestamps |
| `logs/opencode_exploration_session.log` | Raw OpenCode session output |

## Run

```bash
./run_phone_jerry.sh            # JERRY GUI auto-starts the OpenCode session
```

The session launches `opencode run --agent jerry-explorer` in the project
directory with the exploration bootstrap message. If the model ends its turn
without a stop request, the launcher restarts it with `--continue`.

Manual start (JERRY GUI already open):

```bash
./scripts/start_jerry_exploration.sh        # detached supervisor + session
# or interactively visible:
opencode run --agent jerry-explorer "Start open-world exploration now."
```

The agent model is set in the frontmatter of `.opencode/agent/jerry-explorer.md`
(`model: opencode/deepseek-v4.1-flash-free`).

Disable auto-start: `JERRY_OPENCODE_AUTOSTART=0 ./run_phone_jerry.sh`

## Stop

```bash
./scripts/stop_jerry_exploration.sh
```

This sets the stop flag, terminates the OpenCode process group (via the live
process or the recorded PID file) and sends `GET /stop` to the ESP32. Closing
the JERRY GUI does the same via the `finally` hook in `run_gui`. The agent
itself calls `explore_stop` when the operator says stop.

## Safety

- Front IR crash prevention runs in firmware (`esp32-robot-safety`); the
  bridge never re-implements it.
- Motor PWM is pinned to **200** on both channels before the first move and
  every move logs `pwm=200`.
- Every `explore_move` uses board lease `duration_ms=2000`, then sends a
  host-side STOP and logs whether it was acknowledged.
- Movement is bounded and non-retryable; HTTP acknowledgements do not prove
  physical motion.

## Requirements

- Robot reachable at `robot_url.txt` / `VBMD_ROBOT_URL` (safety firmware).
- AURA GUI running for camera + depth (`aura_offline` is reported otherwise;
  ultrasonics/IR/IMU still work from the board directly).
- `.venv-jerry` with `mcp` installed; `opencode` CLI on PATH.
