# Flashing the combined ESP32 controller

Target: classic ESP32 DevKit (`esp32dev`), 4 MB flash, Arduino framework.
This image combines L298N motor control, front/rear HC-SR04 sensing, USB
control, HTTP telemetry, and wireless dashboard. Other sensors and actuators
from the original sketch are not initialized by this firmware.

## Prepared package

From the workspace root:

```bash
pio run -d esp32-robot-controller -t release
```

Output: `esp32-robot-controller/.pio/build/esp32dev/release/`.

- `firmware-merged.bin`: complete image; flash at **0x0**.
- `firmware.bin`: application only; flash at **0x10000** with the matching boot files.
- `bootloader.bin`, `partitions.bin`, `boot_app0.bin`: boot components.
- `manifest.json`: image offsets, sizes and SHA-256 hashes.
- `SHA256SUMS`: checksum file, verified with `sha256sum -c SHA256SUMS` in that directory.

Use the merged image with a compatible ESP32 flashing tool, selecting ESP32,
DIO, 40 MHz and 4 MB. The image contains the local Wi-Fi credentials compiled
from `include/secrets.h`; keep the package private. The release directory is
inside the ignored `.pio/` build folder.

## Upload over USB

Disconnect motor power for flashing and the first sensor check. Close any serial
monitor or Python process using the board. The local credentials are already
configured; a new checkout needs `include/secrets.h` copied from the example.

Run from the workspace root, adjusting the port if necessary:

```bash
pio run -d esp32-robot-controller -t upload --upload-port /dev/ttyUSB0
```

PlatformIO writes all required components and verifies their flash hashes. If
connection stalls, hold BOOT during connection and release it once writing starts.
No whole-chip erase is required.

## First boot

The board starts stopped and disarmed. With motor power still disconnected:

```bash
.venv-jerry/bin/python -m robot_control --port /dev/ttyUSB0 status
```

Confirm `armed=false`, `action=S`, `pwm=0`, and check both ultrasonic ranges.
Open `dashboard_url` on the same local Wi-Fi. Missing ultrasonic sensors
must appear invalid rather than as plausible measurements.

Check HTTP sensor readings from the PC (with the board on the same Wi-Fi):

```bash
.venv-jerry/bin/python -m robot_control sensors --watch
```

Serial Monitor also prints raw front/rear distances once per second while
disarmed, at 115200 baud. Close the monitor before using Python USB commands.

Motor movement requires a separate explicit ARM/MOVE command. Motor polarity,
chassis clearance and physical stopping distance still need hardware validation.
Neither the build nor the host tests establish physical collision performance.

## Validation

The combined firmware uses only the two HC-SR04 sensors for the motor
interlock. It applies the raw <4 cm stop check, independent median-of-three
filters, invalid/stale echo stops, and explicit arming. Other sensors from the
reference sketch are not initialized.

```bash
.venv-jerry/bin/python -m pytest tests/firmware tests/robot_control -q
```

These checks use inert GPIO stubs and pseudo-terminal serial I/O; they do not
move the robot. Building the release target also checks application flash/RAM
usage. Creating the package does not upload it to the connected board.
