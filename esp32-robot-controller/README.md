# Combined ESP32 motor and ultrasonic controller

The dashboard now supports **wireless hold-to-drive and active PWM adjustment**.
See [wireless operation and protocol](WIRELESS.md). Wireless and USB commands
share the same on-board motor safety policy.

This firmware drives the L298N and reads only the two HC-SR04 sensors. USB
serial at 115200 baud connects it to Python on the PC; no cloud service or VLM
inference is involved in its stop logic.
Flashing this target replaces the standalone ultrasonic or legacy UDP firmware
on that ESP32. The old `src/robot/driver.py` UDP client is not compatible with
this USB protocol; use `robot_control` for this target.

## Connections

| Device | Signal | ESP32 GPIO |
|---|---|---|
| L298N | ENA | 5 |
| L298N | IN1 / IN2 | 18 / 19 |
| L298N | ENB | 23 |
| L298N | IN3 / IN4 | 21 / 22 |
| Front ultrasonic (sensor 1) | Trig / Echo | 4 / 34 |
| Rear ultrasonic (sensor 2) | Trig / Echo | 15 / 32 |

Remove L298N ENA/ENB jumpers. Use suitable level dividers on both 5V Echo lines
and a shared ground. Power the motors from their appropriate supply. Channel A
and B movement polarities follow the supplied `robot.ino` technique:
forward HIGH/LOW on both channels, reverse LOW/HIGH on both, and opposite
polarities for the pivots. ENA/ENB remain GPIO5/GPIO23 and accept independent PWM.
See [the movement table](WIRELESS.md). Physical direction still needs chassis
confirmation.

## On-board stop rules

- Startup is stopped and disarmed. Status requests never enable motors.
- Either **raw** valid range **less than 4.0 cm** stops/disarms all motor channels,
  for every direction, including pivoting. A front obstacle also blocks reverse;
  this implements the requested either-sensor global stop rule.
- Each sensor has its own median-of-three filter. Filtered values are telemetry;
  they never mask a raw near reading.
- Missing, stuck-high, zero, invalid, >400 cm or older-than-250 ms measurements
  also stop/disarm. A timeout means unknown, not clear space.
- Commands must refresh active motion before 400 ms elapses. Status, ARM,
  malformed traffic and rejected moves do not refresh this deadline.
- After a stop there is no automatic resumption. Clear both sensors and issue
  ARM explicitly. Each must have three consecutive valid readings, a current
  raw range >=6 cm, a median >=6 cm, and a measurement no older than 250 ms.
- STOP, a fault or a command timeout disarms. Recovery does not replay commands.
- Echo pulses are captured by GPIO interrupts. Pings alternate at >=65 ms
  intervals; echo timeout is 30 ms. There is no blocking `pulseIn` or long delay
  in the motion loop. Serial processing has a bounded byte budget.

The 4 cm value is a **detection threshold**, not a guaranteed physical stopping
clearance. Each sensor is sampled roughly every 130 ms; stopping drive can
therefore be delayed by a sample interval plus processing. PWM is disabled at
stop (coasting), and inertia, sensor blind spots, reflections, mounting and speed
still determine the physical stopping distance. These two sensors do not cover
the sides of the robot. This has not been physically collision-tested.

## Python

Use `.venv-jerry`, which already has pyserial. Run in the workspace root:

```bash
.venv-jerry/bin/python -m robot_control status
.venv-jerry/bin/python -m robot_control stop
```

Explicit motor command, only when the chassis is positioned for a movement test:

```bash
.venv-jerry/bin/python -m robot_control move forward --speed 100 --seconds 0.5
```

This CLI motion command explicitly arms once, sends acknowledged movement
refreshes every 100 ms for the given duration, then stops and disarms. It never
automatically rearms after a board stop. Closing, an exception, or Ctrl+C sends
STOP; the board watchdog remains independent if communication is lost.
Add `--port /dev/ttyUSB0` before the subcommand when auto-detection is ambiguous.
Opening serial may reset some ESP32 boards; the controller waits for a response
and sends STOP on connection. Close Arduino Serial Monitor before Python use.

Import into a PC application:

```python
from robot_control import RobotController

with RobotController() as robot:
    print(robot.status())
    # When a bounded move is intended and the ranges are clear:
    # robot.arm()
    # robot.move('forward', speed=100, duration=0.5)
```

The phone video and local VLM can run alongside this connection. This module
provides physical motor/range control; it does not connect those outputs to the
existing simulation supervisor or automatically turn model answers into motion.

## Serial protocol

One ASCII command per newline; maximum line length is 63 bytes. Responses are
one JSON object per line with the matching unsigned 32-bit request ID:

```text
Q 1
ARM 2
MOVE 3 F 100
STOP 4
```

MOVE accepts F/B/L/R and one PWM 1–255, or two PWM values 0–255 with at least one nonzero. JSON includes `ok`, `armed`, `action`,
`pwm`, `front_raw_cm`, `back_raw_cm`, filtered `front_cm`/`back_cm`, `reason`,
`stop_cm` and `watchdog_ms`. Invalid/uninitialized distances are -1. Stale values
may still appear in telemetry; `reason` reports the stale sensor and motors are
disarmed. IDs correlate replies; this is a single-owner serial connection.
While disarmed, Serial Monitor also shows raw front/rear distances once per
second at 115200 baud, for example `[ranges] front=28.26 rear=35.14 (cm)`.
`INVALID` means no valid echo; `STALE` means the last valid reading is too old.
These diagnostic lines pause while armed and are skipped if UART space is low.
The Python client ignores them and still matches JSON replies by request ID.

## Build and verification

For the prepared flash image and upload steps, see [FLASHING.md](FLASHING.md).
`pio run -d esp32-robot-controller -t release` builds a combined image, individual
flash components, and a SHA-256 manifest under `.pio/build/esp32dev/release/`.

```bash
pio run -d esp32-robot-controller
pio run -d esp32-robot-controller -t upload --upload-port /dev/ttyUSB0
.venv-jerry/bin/python -m unittest discover -s tests/firmware -p test_combined_controller.py -v
.venv-jerry/bin/python -m unittest discover -s tests/robot_control -v
```

The C++ test compiles the actual firmware against inert serial/GPIO stubs and
checks motor PWM, raw obstacle stops in all directions, median bypass, missing
and stale echoes, interrupt pulse capture, thresholds, hysteresis, recovery,
malformed input, UART floods, watchdog and millis wrap. Python tests use actual
serial I/O through a local pseudo-terminal and verify acknowledgements, finite
motion, refreshes, stop-on-exit, rejection and no automatic rearming. These do
not substitute for physical stopping-distance and motor-polarity validation.

Local hardware verification: combined firmware was flashed and flash hashes
verified. `RobotController` connected over USB, received matching JSON replies
and read both sensors repeatedly. All checks remained `armed=false`, `action=S`,
`pwm=0`; no ARM or MOVE was sent during verification. At that time front raw
range was approximately 305 cm and back approximately 41 cm. Physical motor
polarity, stopping distance and collision response have not been exercised.

## Sensors and dashboard

Only the front and rear HC-SR04 sensors are initialized or sampled. The DHT11,
LDR, MPU6050, GPS, MQ-2, moisture sensor, and servo in the reference sketch are
not used. Dashboard and HTTP telemetry expose the two filtered ultrasonic
readings, Wi-Fi status, and motor interlock.
