# ESP32 ultrasonic telemetry

The current ESP32 firmware initializes only the front and rear HC-SR04 sensors.
DHT11, LDR, MPU6050, GPS, MQ-2, moisture and servo hardware from the supplied
sketch are not sampled or initialized. The API retains disabled/null LDR, DHT
and MPU6050 objects for compatibility with older clients. Sensor configuration
and calibration endpoints return HTTP 410.

## Wiring

| Sensor | TRIG | ECHO |
|---|---:|---:|
| Front HC-SR04 | GPIO4 | GPIO34 |
| Rear HC-SR04 | GPIO15 | GPIO32 |

Echo pins are input-only on this ESP32. Use a voltage divider or level shifter
for each HC-SR04 5 V echo signal, and connect the ESP32 and sensor grounds.

## Filtering and motor interlock

The firmware alternates pings between the two sensors. Each sensor has its own
median-of-three filter. The API reports raw and filtered distances in cm. A raw
reading below 4 cm stops and disarms the motors immediately, without waiting for
the filter. Invalid, missing, stuck-high, out-of-range or stale echoes also stop
motion. Arming requires three consecutive fresh readings from both sensors,
with raw and filtered distances at least 6 cm.

## Read telemetry

The ESP32 dashboard and full JSON sensor endpoint use port 80:

```bash
.venv-jerry/bin/python -m robot_control --url http://192.168.1.89 sensors --watch
```

`GET /api/sensors` reports `wifi`, `arm_blocker`, `motor`, and
`sensors.ultrasonic.front` / `sensors.ultrasonic.back`. Each range has
`raw_cm`, `filtered_cm`, `valid`, `ready`, `age_ms`, `valid_streak`,
`attempts`, `invalid_count`, and `fault` fields. Invalid distances are JSON
`null`, not zero.

`GET http://192.168.1.89:81/api/status` provides the smaller control status
with Wi-Fi, interlock, ranges and motor state. USB clients can request the same
full snapshot with the `T` command; motors must be stopped for USB sensor reads.

The laptop address in `robot_url.txt` can be updated when the ESP32 receives a
different DHCP address. Keep movement disarmed until both ultrasonic readings
are valid and clear.
