# Installed-pin adaptation of robot.ino

Based on `/home/prashanna/Downloads/robot.ino` (source SHA-256
`1a1956e5d8adeab581e16dbaf2fb67ced1415c06f3a3e5375eafb0581c1f381a`).
The downloaded source and the separate `esp32-robot-controller` target are preserved.

| Connection | GPIO |
|---|---|
| Motor A ENA / IN1 / IN2 | 5 / 18 / 19 |
| Motor B ENB / IN3 / IN4 | 23 / 21 / 22 |
| Front ultrasonic TRIG / ECHO | 4 / 34 |
| Rear ultrasonic TRIG / ECHO | 15 / 32 |

Keeps the original `WiFi.begin` connection sequence, port-80 WebServer,
NATERIDA page styling, click-to-drive direction handlers, independent 0–255
speed settings (default 200), and directional obstacle interlocks at 13 cm.
Two independent filters replace the original single sonar. A priority-4 task
on ESP32 core 1 alternates pings at 65 ms intervals (nominally 130 ms per sensor),
with a bounded 25 ms echo wait for the configured 400 cm range. It runs independently of HTTP and
starts before Wi-Fi association. The motor cutoff precedes telemetry filtering.

Only the installed motors and two ultrasonic sensors are initialized. Original
DHT GPIO4, MQ-2 GPIO34, moisture GPIO32, and I2C GPIO18/5 conflict with this
wiring. GPS, LDR and servo are not known to be connected and are not initialized.
Each sonar echo wait is capped at 25 ms, enough to cover the configured 400 cm
maximum range; farther targets or a missing echo are reported as `null`.

The page shows the two actual sonar readings, with missing echoes reported as
`null` / `No echo`. A positive raw front reading at 13 cm or closer stops forward
motion; a rear reading at 13 cm or closer stops backward motion. The opposite
straight direction and turns remain available to retreat or pivot away. Turns
are blocked only when both front and rear zones are occupied. These checks
run independently of HTTP, MCP or Kalman-filtered telemetry. Positive echoes
below 2 cm also trigger the matching directional stop. Missing echoes remain unknown.
The obstacle stop changes GPIO without sending an unsolicited HTTP response.
Motor outputs start at zero before Wi-Fi initialization.

This is the original control behavior: it does not require ARM, valid sensor
readings or movement heartbeat tokens. An initially unknown echo does not block
movement. Once an obstacle is detected, a missing echo cannot clear that sensor's
block; a subsequent positive reading above 13 cm is required. A blocked direction
is rejected in firmware with HTTP 409. Both motors remain stopped when clearance
returns until a new direction is requested.
Motor writes and obstacle flags share a short mutex with no network operations
inside it. Direction routes accept optional `duration_ms` (up to 5000 ms); the sensor task stops motors when that duration expires. MCP supplies this argument. Manual commands without it remain latched. Telemetry reports `motion_lease_supported: true`.
The separate controller's `/api/sensors`, port 81, and USB command protocol are
not used by this target. No motor movement is needed to verify networking.
Serial Monitor remains 115200 baud; USB upload uses 57600 baud for reliability.

Wi-Fi credentials copied from the supplied sketch are kept in the ignored,
mode-600 `include/secrets.h`; firmware binaries contain those credentials.

```bash
pio run -d esp32-robot-original
pio run -d esp32-robot-original -t upload --upload-port /dev/ttyUSB0
```

After the board connects, use its serial-reported IP. The root page is `/`,
telemetry is `/getSensorData`, and `/stop` stops both motor channels. The original
`/forward`, `/backward`, `/left`, `/right`, `/setSpeed1?speed=...` and
`/setSpeed2?speed=...` routes are retained.

## Agent tools

Use the host-side [physical ESP32 MCP](../docs/ESP32_MCP.md) for live distance
reads, PWM configuration and finite host-timed direction commands. This does
not change the original browser control protocol or add a firmware watchdog.

Sensor-task readiness, the configured stop distance, obstacle flags and the
commanded motor action are exposed in `/getSensorData`. A failed safety task
creation blocks motor starts. The 13 cm value is a detection threshold; actual
physical stopping distance has not been validated.
