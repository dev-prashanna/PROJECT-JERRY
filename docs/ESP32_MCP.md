# Physical ESP32 MCP

The `esp32_robot` MCP server lets an agent configure motor PWM,
call the original motor direction functions, and stop the
physical robot over its existing Wi-Fi HTTP interface. It uses the working
`esp32-robot-original` firmware, not the Gazebo server or port-81 controller.
By default there is no background polling or sensor read before movement.
Sensor diagnostics require explicitly setting `ESP32_MCP_TELEMETRY=1` and restarting the server.

The firmware has a directional 13 cm interlock: **the front sonar blocks forward
motion, and the rear sonar blocks backward motion**. The opposite straight direction
and turns remain available to retreat or pivot away. Turns are blocked only when
both front and rear zones are occupied. The Kalman filters remain
for telemetry and cannot mask a near raw reading. Positive echoes below 2 cm also
cause the matching directional stop.
The original browser, pin map and Wi-Fi setup remain. A dedicated ESP32
sensor task enforces the cutoff independently of the web server and MCP.
A missing echo cannot clear a previously detected obstacle.
A missing echo is returned as `null`; it is not a measurement of clear space.

## Run and connect

The launcher works from any directory:

```bash
"/home/prashanna/Documents/PROJECT VBMD/run_esp32_mcp.sh"
```

It speaks MCP over stdio; its stdout is reserved for protocol messages. It
starts without moving or stopping the robot. By default it uses `.venv-jerry`,
which already contains the required MCP SDK and HTTP client. For another Python
environment, install `requirements-esp32-mcp.txt` and set `ESP32_MCP_PYTHON` to
that environment's Python executable.

The board URL is selected from `ESP32_ROBOT_URL`, then `robot_url.txt`, then
`http://192.168.1.89`. Set the actual dashboard origin if DHCP changes the IP.

Register in Codex:

```bash
codex mcp add esp32_robot --env ESP32_ROBOT_URL=http://192.168.1.89 -- \
  /bin/bash "/home/prashanna/Documents/PROJECT VBMD/run_esp32_mcp.sh"
```

Reload the MCP connection or start a new agent session after registration.
A TOML example is in [config/esp32/codex-mcp.toml](../config/esp32/codex-mcp.toml).
Other stdio MCP clients can use:

```json
{
  "mcpServers": {
    "esp32_robot": {
      "command": "/bin/bash",
      "args": ["/home/prashanna/Documents/PROJECT VBMD/run_esp32_mcp.sh"],
      "env": {"ESP32_ROBOT_URL": "http://192.168.1.89"}
    }
  }
}
```

## Agent tools

| Tool | Behavior |
|---|---|
| `get_status()` | Host command/STOP history without network I/O by default; `connected: null` means current connectivity is not measured. With telemetry enabled, includes board sensor status. |
| `read_distances()` | Requires opt-in telemetry. Returns distance snapshot in centimetres, validity and PC receipt age. |
| `watch_distances(duration_s=2, interval_s=0.2)` | Requires opt-in telemetry. Bounded observation up to 10 seconds with at most 51 snapshots. |
| `set_pwm(pwm_a, pwm_b=None)` | Configure 0–255 PWM on both channels; omitted B matches A. Does not start motors. Applies on the next direction command, as in the original sketch. |
| `move(direction, duration_s=0.5, pwm_a=None, pwm_b=None)` | Call a direction for a finite host-timed interval (0.05–5 seconds), then STOP. Without telemetry, uses explicitly requested PWM, this session's last configured PWM, or 200. No sensor request is sent. |
| `stop()` | Send STOP independently of pending movement/observation tools and report the board acknowledgement. |

With telemetry enabled, the `robot://distances` resource exposes the distance snapshot.
A per-process asynchronous collector targets five HTTP reads per second. Wi-Fi can
reduce the actual rate. Receipt age describes arrival at the PC; the firmware
does not timestamp individual sonar samples. The two sonars alternate nominally
every 65 ms, so each is sampled nominally every 130 ms. Cached distances are
marked unavailable after 1.5 seconds or a telemetry error.
Each echo wait is capped at 25 ms, covering the configured 400 cm maximum range.

Examples of requests to an agent:

- “Use esp32_robot to read front and rear distances for three seconds.”
- “Set motor A PWM to 60 and motor B PWM to 80.”
- “Move forward at PWM 60 for 0.3 seconds, then report the STOP acknowledgement.”
- “Stop the physical robot.”

The server refuses overlapping MCP moves and refuses changing PWM while an MCP
move is active. Stop the move, change PWM, then issue a new direction command.
Collision prevention is implemented only in the ESP32, without a separate
host-side distance cutoff. The firmware checks the requested direction against the
matching front/rear obstacle flag; turns are rejected only while both flags are set.
The host reports that HTTP rejection. Clearing the obstacle never
automatically restarts the motors. Initial missing readings do not introduce a
new firmware arming requirement. Uncertain motor requests are never retried automatically. Stop during preparation prevents
a direction request; a late direction reply is followed by another STOP.
A normal cancellation or server shutdown attempts STOP for its active command.

## Timing and physical limits

MCP sends a final STOP and supplies a board-side duration. The updated
firmware accepts `duration_ms`, supplied by MCP, and expires each movement locally. With opt-in telemetry, `firmware_watchdog` reports support. Default status does not verify firmware capabilities. Older firmware relies on host STOP. Local task timing and mechanical braking add delay.
An HTTP direction acknowledgement proves the handler ran, not measured travel
or continuous wheel movement. The sonar rule may stop motion early. Firmware
reports its commanded motor action, 13 cm stop threshold, sensor-task readiness
and obstacle flags. Wheel odometry is not available, so tool results explicitly
mark physical movement as unverified.

Use one motor-control owner at a time. Browser/manual commands can change the
robot outside the MCP server's host command history. Keep the supplied working
pin map and board power arrangement. The 13 cm rule is a detection threshold,
not a validated physical collision clearance or braking distance.

## Verify

```bash
.venv-jerry/bin/python -m pytest tests/esp32_mcp tests/firmware/test_original_obstacle.py -q
.venv-jerry/bin/python scripts/check_esp32_mcp.py --expected-stop-cm 13
```

The first command uses an inert HTTP board, the actual MCP stdio protocol, and
a compiled probe of the actual firmware sonar/stop functions. It checks both
raw near stops while filtered readings remain far away, sub-2 cm echoes,
invalid parameters, failed requests, cancellation, concurrent STOP, stale data,
independent PWM settings and no automatic movement retries.

The second command reads the **real board**, sends STOP, reads distances and
checks the MCP resource. It never calls a direction or `move`. Add `--check-pwm`
to change then restore PWM configuration while stopped. Results are saved to
`outputs/esp32_mcp/acceptance.json`. This does not verify physical movement,
motor polarity or braking distance.

If the board is unreachable, check power and its serial-reported IP. Repeated
`Brownout detector was triggered` means the supply is dropping enough to reset
the ESP32. A live MCP server with `connected=false` does not mean the robot is
connected or that a STOP succeeded.
