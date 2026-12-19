# JERRY V3

![CAD render of the JERRY V3 four-wheel robot with its electronics, wiring, camera, and ultrasonic sensors](assets/jerry-v3-cad.png)

JERRY V3 is a robot project with ESP32 drive firmware, an Android camera and face app, a Python multimodal assistant, and a Gazebo simulation. This repository contains source, configuration examples, launch scripts, and tests. Model weights, credentials, built APKs, and run output are supplied or generated separately.

Read the [six-page exhibition technical paper](docs/exhibition/JERRY_V3_Technical_Paper.pdf) for the project overview, architecture, limitations, and a plan for adding curiosity. Its [HTML source](docs/exhibition/JERRY_V3_Technical_Paper.html) includes the supporting screenshots.

## Repository map

| Path | Purpose |
| --- | --- |
| [esp32-robot-safety/](esp32-robot-safety/README.md) | Current Wi-Fi motor firmware with front IR forward guard, two ultrasonic telemetry sensors, MPU6050 and dashboard. Its README has the wiring and flashing instructions. |
| [esp32-robot-original/](esp32-robot-original/README.md) | Adaptation of the original robot.ino for the installed motor and sonar pins. It uses a different safety policy and HTTP protocol. |
| [esp32-robot-controller/](esp32-robot-controller/README.md) | Alternate USB and wireless controller with its own stop and arm policy. Flash only the target that matches your wiring and host client. |
| [esp32-cam-streamer/](esp32-cam-streamer/README.md) | Optional ESP32-CAM streaming firmware. |
| `esp32-front-back-sonar/`, `esp32-ir-detect/`, `esp32-sensor-check/`, `esp32-servo-gpio4/` | Sensor and servo firmware projects for bring-up and hardware checks. |
| [android-phone-camera/](android-phone-camera/README.md) | Android phone camera stream and animated face source. Build the APK from this directory. |
| [phone_camera/](phone_camera/README.md) | Python stream reader, phone controls, face delivery, and MCP interface. |
| [AURA/](AURA/README.md) | Multimodal assistant and desktop dashboard: camera, VLM, relative depth, speech, dialogue, and memory. |
| [jerry/](docs/JERRY_MCP.md) | Bounded robot runtime, supervisor, motion authority, and Gazebo MCP tools. |
| [realtime_depth_app/](realtime_depth_app/README.md) | Camera and depth dashboard used by the simulation. |
| [simulation/](simulation/README.md) | Gazebo and ROS 2 model, worlds, bridge, launch scripts, and validation. |
| [cad/vbmd_robot/](cad/vbmd_robot/README.md) | FreeCAD model and mesh generation source used by the simulation. |

The physical ESP32 and Gazebo have different sensor profiles. The current integrated Gazebo run uses RGB and simulated metric depth for obstacle avoidance. It does not use the physical board's ultrasonic sensors or claim measured travel, SLAM, or complete room coverage. The dashboard's inferred depth is relative, while Gazebo's metric depth controls simulated movement. See [simulation behavior](simulation/README.md).

## Run the phone and assistant

1. Build and install the Android app using [its instructions](android-phone-camera/README.md), then start streaming on the phone.
2. Put the current private viewer URL in a local `url.txt` at the repository root. This file is ignored by Git; keep it private.
3. Install AURA dependencies in a virtual environment as described in [AURA setup](AURA/docs/SETUP.md). Copy `AURA/.env.example` to `AURA/.env` and configure the provider and models you use.
4. Launch the integrated dashboard:

   ```bash
   ./run_phone_jerry.sh
   ```

The phone can supply video, audio playback, flashlight control, and optional location. AURA provides speech, visual question answering, depth display, and memory. See [phone integration](phone_camera/README.md) and [face setup](phone_camera/FACE.md). Phone camera input does not itself enable physical motor movement.

## Run the physical robot

Read the wiring and safety policy for the exact firmware target before flashing. For the current front IR firmware:

```bash
cp esp32-robot-safety/include/secrets.example.h esp32-robot-safety/include/secrets.h
# Edit the local secrets.h with the robot Wi-Fi credentials.
pio run -d esp32-robot-safety
pio run -d esp32-robot-safety -t upload --upload-port /dev/ttyUSB0
```

The generated dashboard and `/distances` API are documented in [firmware setup](esp32-robot-safety/README.md). Host tools for the physical robot are in [esp32_mcp/](docs/ESP32_MCP.md), [robot_control/](esp32-robot-controller/README.md), [jerry/](docs/JERRY_PHYSICAL.md), and `run_jerry_physical.sh`. Match the host client to the flashed firmware's protocol. Keep the wheels off the floor for initial direction checks.

## Run Gazebo

Use Ubuntu with ROS 2 Jazzy, Gazebo Harmonic, and the Python dependencies from [simulation setup](simulation/README.md). From the repository root:

```bash
simulation/setup.sh
simulation/run_robot.sh
```

The integrated session starts with motion disabled. Wait for camera and metric depth, then use **Start exploring** in the dashboard. **Stop** cancels motion. `simulation/run_gazebo.sh` runs the standalone simulator. [Jerry MCP](docs/JERRY_MCP.md) explains bounded control.

## Development and repository hygiene

Tests live next to their components and under `tests/`. For a source-only check, use `python3 -m compileall -q AURA jerry phone_camera realtime_depth_app simulation` and run the relevant tests in a configured environment. PlatformIO builds each firmware target separately.

Do not commit Wi-Fi secrets, phone viewer URLs, `.env` files, model weights, built APKs, ROS build trees, or generated simulation reports. The `.gitignore` covers these local files. Source code and config examples are kept in Git so the software can be rebuilt.

## License

[MIT](LICENSE) · Prashanna Tiwari
