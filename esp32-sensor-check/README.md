# ESP32 ultrasonic sensor checks

`src/main.cpp` is based on `/home/prashanna/Downloads/gemini-code-1797142093081.cpp`.
It checks the front sensor with TRIG GPIO4 and ECHO GPIO34. Its trigger pulse,
25 ms echo timeout and distance conversion match the earlier rear-sensor check.
It prints the measured distance or `No echo` at 115200 baud. This is the sketch
currently flashed to the ESP32.

`backups/front_rear_diagnostic.cpp` is the earlier standalone sketch for both
sensors: front TRIG/ECHO GPIO4/27 and rear GPIO15/32. It prints each echo pulse
and distance. It is saved as a separate backup and is not part of the active
PlatformIO build.

Build and upload the active front-only sketch from this directory:

```bash
pio run
pio run -t upload --upload-port /dev/ttyUSB0
pio device monitor --port /dev/ttyUSB0 --baud 115200
```

The robot firmware source is preserved at
`../esp32-robot-original/backups/main.cpp.before-sensor-check`; restore the
controller by uploading from `../esp32-robot-original` when needed.
