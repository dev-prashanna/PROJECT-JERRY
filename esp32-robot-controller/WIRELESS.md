# Wireless movement and live PWM

Open the ESP32 dashboard (`http://192.168.1.89/` in this workspace) from a phone
or computer on the same LAN. The board needs power; browser movement uses a WebSocket over
Wi-Fi and does not require a USB data connection to the PC.

1. Check that both ultrasonic sensors have fresh, stable clear readings.
2. Set the channel A/B PWM sliders (0–255). They are linked initially; uncheck
   **Link both PWM sliders** to set each channel independently.
3. Hold a direction to arm once and drive. PWM changes apply during the hold.
   Touch devices can use a second finger; a focused slider also accepts arrow
   keys while a direction is held with the mouse.
4. Release, press STOP, Escape or Space to stop/disarm. Both PWM values at zero
   also stop/disarm. One channel may be zero while the other drives.

The movement truth table follows the operator-provided `robot.ino` using the
current controller wiring. Motor 1 maps to channel A; motor 2 maps to channel B.

| Command | IN1 GPIO18 | IN2 GPIO19 | IN3 GPIO21 | IN4 GPIO22 |
|---|---|---|---|---|
| Forward | HIGH | LOW | HIGH | LOW |
| Reverse | LOW | HIGH | LOW | HIGH |
| Left pivot | LOW | HIGH | HIGH | LOW |
| Right pivot | HIGH | LOW | LOW | HIGH |
| Stop | LOW | LOW | LOW | LOW |

Channel A PWM remains on **GPIO5** and channel B PWM on **GPIO23**. PWM is 8-bit
open-loop motor duty, not measured wheel speed. Enables are dropped before a
polarity change, then the selected duties are applied. Stop disables both
channels (coasting). Front ultrasonic pins are TRIG GPIO4 / ECHO GPIO34;
rear pins are TRIG GPIO15 / ECHO GPIO32. Each has an independent median-of-three
filter. Other sensors and actuators from the reference sketch are not enabled.

After a fault, release, check the reported blocker and press again. There is no
automatic rearming during a hold. The existing raw obstacle stop, missing/stale
sensor stops, explicit arming and command expiry remain active.

## Python and terminal

From the workspace root:

```bash
.venv-jerry/bin/python -m robot_control --wireless --url http://192.168.1.89 stop
.venv-jerry/bin/python -m robot_control --wireless --url http://192.168.1.89 move forward --speed 230 --seconds 0.2
.venv-jerry/bin/python -m robot_control --wireless --url http://192.168.1.89 move forward --speed 180 --speed-b 200 --seconds 0.2
```

`--speed` controls A and, when `--speed-b` is omitted, B too. A finite move arms
once, refreshes movement, then stops/disarms. Uncertain ARM/MOVE requests are
never retried automatically.

```python
from robot_control import WirelessRobotController

with WirelessRobotController('http://192.168.1.89/') as robot:
    print(robot.status())  # Compact motor/range status on port 81.
    robot.arm()
    robot.move('forward', speed=180, speed_b=200, duration=0.2)
```

### Local API for other programs

Start the Python bridge from the workspace root on a computer on the same Wi-Fi
network as the ESP32:

```bash
python3 -m robot_control.service
```

It connects to `http://192.168.1.89` by default and listens on
`http://127.0.0.1:8767`. Any local program that can make HTTP requests can use:

```text
GET  /status
POST /move  {"direction":"forward","speed":100,"seconds":0.5}
POST /stop
```

`direction` is `forward`, `backward`, `left`, or `right`. `speed` and optional
`speed_b` are motor PWM values from 0 to 255; at least one must be nonzero.
`seconds` must be greater than zero and at most 10. A move arms once, refreshes
the command during that interval, then stops and disarms. `/stop` can interrupt
an active move. Requests return JSON; invalid moves return HTTP 400, an already
active move returns 409, and ESP32 communication or safety failures return 503.

Example from another program or a shell:

```bash
curl -X POST http://127.0.0.1:8767/move -H 'Content-Type: application/json' \
  -d '{"direction":"left","speed":100,"seconds":0.3}'
curl -X POST http://127.0.0.1:8767/stop
```

Use `--robot-url` if the ESP32 address changes. `--host 0.0.0.0` exposes this
unauthenticated control service to other computers on the local network, so use
that only on a trusted network.

The PC dashboard (`python -m robot_control dashboard`) forwards controls to port
81 on the ESP32. Its USB collection mode rejects wireless driving because that
mode requires the board to stay disarmed. USB ARM/MOVE/STOP revoke wireless
ownership; opening a USB `RobotController` sends STOP.

## Independent HTTP control server

Port **80** serves the dashboard and full `/api/sensors` snapshots. Port **81**
is a separate, higher-priority HTTP task with only small control/status replies.
The current dashboard and Python client select port 81 automatically. The old
port-80 control endpoint returns HTTP 410. Refresh the dashboard after flashing.

The direct dashboard keeps a WebSocket open at `ws://BOARD_IP:81/api/drive`
for control updates. This avoids repeated HTTP headers and browser CORS
preflights. Messages are `REQUEST_ID COMMAND`, with a nonzero 32-bit decimal
request ID; replies include `request_id` alongside the usual command fields.
Only complete text frames up to 80 bytes are accepted. The handshake uses the
same IP/mDNS origin restriction as HTTP control. Both transports dispatch to
the same motor loop and enforce the same tokens, sensor interlock and watchdog.
An expired browser request closes its socket; ARM/MOVE never reconnect or retry
automatically. The PC gateway and Python client continue to use HTTP.

Telemetry polls once per second, following the lighter traffic pattern in the
reference `robot.ino`. Connection/PING and STOP acknowledgements allow up to
three seconds; ARM/MOVE still use a 250 ms response deadline. Waiting for a STOP
acknowledgement does not extend the board's motion expiry. Errors preserve the
original cause even if STOP also fails. Wi-Fi association itself never requires
valid sensor readings.

`GET http://BOARD_IP:81/api/status` returns compact motor/range status, the
current `arm_blocker`, ultrasonic readiness/attempt/fault counters and Wi-Fi
connection/disconnection counters. A missing median is reported as needing three
valid samples, rather than displaying an earlier stop reason as the current fault.

Send `POST /api/control` on port 81 with `X-Jerry-Control: 1` and a plain-text body:

```text
PING
ARM
MOVE 123456 F 230
MOVE 123457 F 180 200
STOP
```

A single PWM sets both channels. Two PWM values set A and B independently;
0–255 is accepted with at least one channel nonzero. Send STOP for both zero.
Replies report `pwm_a`, `pwm_b`, and aggregate `pwm` (the larger of the two).

PING is read-only: it never arms, changes PWM, returns a motion token or refreshes
motion expiry. The client uses a longer, read-only connection/PING warm-up before
the short command deadline begins. Browser warm-up opens its WebSocket;
releasing during warm-up cancels arming. Direct browser origins are restricted
to the board's IP/mDNS dashboard; the PC dashboard uses its same-origin proxy.

ARM returns a random receiver-issued token. Each accepted MOVE consumes it and
returns a new token. Tokens expire after **300 ms**; requests waiting **100 ms**
in the motor mailbox are rejected. The existing motion watchdog remains
**400 ms**. Status and PING never extend those limits. STOP needs no token;
STOP, sensor faults and USB takeover revoke the session so old packets cannot
resume movement.

Only the motor loop on core 1 changes motor GPIO and safety state. Network
handlers queue bounded requests. Replies include `queue_ms` so network delay
can be distinguished from time spent waiting for the motor loop. Small JSON
replies use Content-Length rather than a separate chunk terminator.

This is a trusted local network API. Poor Wi-Fi can still cause safety stops;
longer connection setup is not permission to continue moving through a gap.

## Verification

```bash
.venv-jerry/bin/python -m pytest tests/firmware tests/robot_control -q
pio run -d esp32-robot-controller -t release
```

Tests exercise the actual deployed GPIO code against the reference truth table
and current pin assignments, independent/zero-channel PWM, raw obstacle stops,
sensor faults, watchdogs, token expiry/replay, USB takeover and host clients.
Browser tests include live linked/unlinked PWM, release during warm-up or a
late ARM response, window blur and connection failure. Hardware check artifacts
are saved under `.pio/build/esp32dev/release/` and do not replace observation of
the chassis direction or measured stopping distance.
