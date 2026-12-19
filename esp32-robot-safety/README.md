# ESP32 robot with front IR safety and ultrasonic telemetry

The ESP32 motor guard reads the front IR digital input every 5 ms. Detection stops or rejects **forward only**. Reverse, left and right remain available regardless of IR or ultrasonic readings. Motor faults, STOP and the motion lease still stop all directions. The website sends movement commands; obstacle protection runs locally even when no browser is connected.

The front IR digital output is connected to GPIO32. Detection is active LOW, matching the existing IR test sketch. These settings are in `src/FrontIrConfig.h`.

## Wiring

| Device | Signal | ESP32 GPIO |
|---|---|---:|
| Motor driver, motor A | ENA (PWM) | 5 |
| Motor driver, motor A | IN1 / IN2 | 18 / 19 |
| Motor driver, motor B | ENB (PWM) | 23 |
| Motor driver, motor B | IN3 / IN4 | 21 / 22 |
| Front HC-SR04 | TRIG / ECHO | 15 / 4 |
| Rear HC-SR04 | TRIG / ECHO | 13 / 14 |
| Front IR | Digital output (LOW = object) | 32 |
| MPU6050 | SDA / SCL | 26 / 25 |
| LDR divider output | Analog input | 33 |

The `JERRY-v3` forward and backward motor polarity is reversed from the earlier safety firmware, matching the physical drivetrain direction reported by the operator. `/forward` drives motor A IN1 low / IN2 high and motor B IN3 low / IN4 high. `/backward` drives both motors with the opposite polarity. Left and right pivot wiring and commands are unchanged. The HC-SR04 sensors have no authority over motors.

- Connect both HC-SR04 VCC pins to 5 V and their GND pins to common ground. **Level shift each 5 V ECHO signal to 3.3 V** before connecting it to GPIO 4 or 14. A resistor divider with 1 kΩ from ECHO to the GPIO and 2 kΩ from GPIO to GND gives about 3.3 V.
- Connect MPU6050 VCC to 3.3 V, GND to common ground, and keep I2C pull-ups at 3.3 V. The firmware expects its default I2C address, `0x68` (AD0 low).
- Make the LDR divider from 3.3 V and GND. Its output must stay within 0–3.3 V at GPIO 33.
- Connect the motor driver logic ground and the ESP32 ground together. Power motors from a suitable separate motor supply through the driver; do not power them from an ESP32 GPIO. If using an L298N board, remove its ENA and ENB jumpers so the PWM wires control those pins.
- GPIO 4 and 15 are ESP32 boot strapping pins. If the board fails to boot after sensor wiring, inspect those signal levels at reset.

## Build and use

Copy `include/secrets.example.h` to `include/secrets.h` and enter the Wi-Fi credentials. The secrets file is ignored by Git. Keep the robot still and flat for the MPU6050 calibration at startup.

```bash
pio run -d esp32-robot-safety
pio run -d esp32-robot-safety -t upload --upload-port /dev/ttyUSB0
```

The Serial Monitor runs at 115200 baud and prints the IP address. The dashboard regenerates automatically during PlatformIO builds.

## Front IR obstacle protection

IR detection blocks forward immediately on the next guard sample. Clear must remain stable for 50 ms before a new forward command is accepted. Clearing does not automatically restart motors. The guard also reads IR when accepting a movement request. Reverse and both turns never consult obstacle state. The 5 ms task period is not a measured mechanical stopping time.

The sonar task has a separate data mutex and never writes motor state. Sensor timeouts, short distances, startup, missing echoes and a failed sonar task cannot veto movement. A stalled motor-control mutex still latches a motor fault until reboot.

Hold a dashboard direction to move; release sends STOP. Commands expire on the ESP32 after 900 ms by default (`duration_ms=100..5000`). Movement requests require a positive `seq` and `X-Jerry-Control: 1`; speed requests require the header. STOP remains available without the header. The header prevents simple browser cross-origin requests, but is not LAN client authentication.

## Distance web API for the AI

`GET /distances` returns the latest front and rear ultrasonic measurements. It never commands motors or waits for an echo. The independent sonar task continuously alternates pings 65 ms apart (about 130 ms per sensor). Rear TRIG is GPIO13 and ECHO is GPIO14.

```bash
curl --noproxy '*' http://192.168.1.89/distances
```

Each of `front` and `rear` contains:

- `distance_cm`: median of up to five valid samples, or `null`.
- `raw_cm`: latest valid raw distance, or `null`.
- `valid`: true only for a current, valid 2–400 cm reading no older than 500 ms.
- `sample_age_ms`, `sample_time_ms`, `samples`, `filter_samples`: freshness and filter information.
- `status`: `ok`, `no_echo`, `below_range`, `out_of_range`, `invalid_edges`, `echo_stuck_high`, `stale`, `not_sampled` or `unavailable`.

Invalid echoes reset the median. Never interpret `null` as zero distance or clear space. `/getSensorData` retains the dashboard telemetry and adds IR status; `frontBlocked` reflects IR, and `backBlocked` is always false. The IR configuration and raw detection are exposed as `frontIrConfigured`, `frontIrPin` and `frontIrDetected`.

The capture code rejects trigger-time activity, malformed edge sequences and pulses outside the 25 ms measurement window. Filtering and freshness checks do not establish physical distance accuracy; compare against measured targets before relying on the readings for AI decisions.
