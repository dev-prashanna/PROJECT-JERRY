# ESP32 servo radar

This project adapts the supplied Arduino servo/HC-SR04 radar and Processing
display for the connected ESP32. It keeps the current wiring: servo signal on
GPIO4, HC-SR04 TRIG on GPIO15, and ECHO on GPIO34. The servo scans 0–180° and
the ESP32 reports a reading about every 150 ms at 115200 baud as JSON:

```json
{"distance_cm":17.3,"echo_us":1003,"servo_angle":92}
```

`distance_cm` is `null` when the echo is missing or outside the sensor's useful
range. The radar display shows these as **No echo**, not a zero-distance object.

Open `RadarDisplay/RadarDisplay.pde` in Processing and run it. The sketch uses
the CP2102 device's `/dev/serial/by-id` path and 115200 baud; change the `PORT`
constant if using another ESP32. Close any serial monitor before starting Processing, since both
programs cannot own the port at the same time. The red marks show valid objects
up to 40 cm; green shows the current scan angle.

On this computer, Processing 4.5.8 is installed at
`~/.local/opt/processing-4.5.8/Processing`. Reopen the display with
`./esp32-servo-gpio4/run_radar.sh` from the project root.

Build and flash the ESP32 firmware with:

```bash
pio run -d esp32-servo-gpio4
./esp32-servo-gpio4/flash.sh
```

The HC-SR04 Echo line needs a voltage divider or level shifter to keep ESP32
GPIO34 at 3.3 V. Servo power needs a suitable supply with ground shared with
the ESP32.
