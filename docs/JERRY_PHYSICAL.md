# Physical JERRY stream and movement

Launch the stopped dashboard with:

```bash
./run_jerry_physical.sh
```

The camera MJPEG URL comes from workspace `url.txt`. The live camera view and
local Depth Anything V2 model consume this stream. Use
`--camera-url-file /path/to/file` for another URL file. Camera display advances
independently of depth inference. Relative depth ranks closeness; it does not
measure calibrated metres.

Both movement modes use PWM 200 by default and 150 ms pulses:

- **Manual:** click Forward, Backward, Left or Right, or press an arrow key.
  Each press requests one pulse; holding a key does not repeat commands.
  Manual movement requires a fresh camera frame, but does not require depth.
- **Automatic:** press **Start automatic**. Fresh camera depth chooses forward
  movement or a pivot toward the clearer sector. It never reverses automatically.
  A session lasts at most 120 seconds and requires a new depth prediction for
  every pulse. Stop automatic mode before using manual directions.
- **Stop / Space:** cancel queued or active movement and request STOP.
  Closing the window also requests STOP. A failed STOP is shown as unconfirmed;
  another explicit Stop must succeed before the dashboard accepts more movement.

The PC does not poll or request front/rear sensor data. There is no Sensors tab
and neither sonar is an input to the PC navigation policy. A persistent local
stdio MCP session calls `move` and `stop`; the ESP32 receives HTTP requests.
MCP status is host history, not a live board connectivity check. Firmware
capabilities are not rechecked through telemetry in this mode.

On the first command, MCP configures both PWM channels if needed. Later pulses
reuse that configuration and send only a direction followed by STOP.
There is no sensor read before a movement command. A freshness budget refuses
slow command preparation before sending a direction. Uncertain direction
requests are never replayed.

The installed adapted `esp32-robot-original` firmware supports `duration_ms`.
MCP supplies this duration so the local safety task expires the motor pulse if
the PC disconnects. The task checks nominally every 65 ms; echo waits and
scheduling can add delay. This is not a measured braking time. Older firmware
without duration support relies on host STOP and is not the intended firmware
for automatic operation.

Firmware is unchanged: its independent sonar interlocks still block forward
on a known front obstacle, backward on a rear obstacle, and turns when both
zones are blocked, at the existing 13 cm threshold. Disabling PC telemetry
does not disable these local rules. A direction acknowledgement does not prove
wheel movement or travel distance.

Only one operator should command movement at a time. Close the ESP32 browser
control page to stop its own polling. Restart MCP connections after updating
the server so old processes do not continue their previous background polling.
Sonar diagnostics are opt-in with `ESP32_MCP_TELEMETRY=1`; the physical dashboard
always launches its MCP session with telemetry disabled.

Options: `--robot-url http://192.168.1.89`, `--device cpu|cuda|auto`,
`--pwm 200` (accepts 1–255), `--duration 20` (dashboard lifetime, never auto-starts).

An offscreen preview never starts movement:

```bash
QT_QPA_PLATFORM=offscreen ./run_jerry_physical.sh --duration 20
```

Reports and screenshots go to `outputs/jerry_physical/`. Camera depth cannot
certify rear/side clearance or guarantee collision avoidance. PWM is not a
measured vehicle speed.
