# VBMD — Gazebo depth obstacle avoidance

The current simulated robot has **no ultrasonic sensors**. It has a forward-facing RGB camera and a colocated Gazebo metric depth camera. The controller displays Depth Anything V2 predictions and uses fresh metric depth to choose safe forward motion and turns.

This simulation uses the two camera streams. Physical firmware documents its own ultrasonic sensor profile separately.

## Launch

```bash
simulation/run_robot.sh
```

This opens Gazebo and the camera/depth dashboard in ROS domain **87**, partition **jerry_integrated**, with motion disabled. Wait for live camera and depth, then press **Start exploring**. **Stop** or Space cancels the mission and revokes motion authority. Closing the dashboard shuts down its owned session. Pause/resume requires an explicit new Start. Only one integrated session may own this domain.

No SLAM worker, visual odometry, attitude estimator, occupancy map, saved-map restore, loop closure, frontier planner or map UI is started. Exploration means repeatedly advancing toward locally clearer space; it does not measure position, visited area, distance travelled, arrival or full-room coverage. Old research modules and recorded maps are retained as inactive historical files. They are not loaded or exported by this runtime.

## Behavior

- The dashboard grid shows left, center and right sectors from Depth Anything V2. Those colors show **relative inverse depth**, not metres. Movement uses the colocated Gazebo depth image, measured in metres, over an obstacle band above the floor.
- A center metric clearance below **0.65 m** triggers an in-place turn toward the clearer side, at up to **0.30 rad/s**. The robot resumes forward motion after clearance reaches **0.90 m**.
- When all three visible sectors look obstructed, the robot scans in place at **0.30 rad/s**. It moves toward a newly visible opening only after the forward sector stays clear for **0.70 seconds**. The scan stops after **24 seconds** if no opening appears, and a new mission is required to try again. This is a timed sweep, so wheel slip can prevent an exact 360-degree turn.
- A nearly uniform forward camera view also triggers a scan, even if relative depth labels it clear. This handles featureless walls that monocular relative depth can misread as open space.
- Missing or stale metric depth, inferred depth, RGB camera or clock stops movement.
- A normal obstacle turn lasting over **8 seconds** latches a local stop until a new mission. A mission blocked for **15 seconds** ends. Automatic reversing is disabled.
- Missions are bounded by **120 active seconds** and **300 wall seconds**. The legacy message fields for maps and pose stay at zero for compatibility. `travelled_m` is zero because travel is unmeasured; the legacy distance request field does not represent measured travel in this profile.

The executive, supervisor, expiring motion authority and adapter watchdog remain active. Models and GUI cannot bypass them. Optional object detection is off in the default profile; it is not needed for avoidance. The simulator can still expose existing IMU/magnetometer observations, but this controller does not subscribe to or require them.

The forward metric camera cannot see rear or lateral clearance, and the swept corners of a pivot remain unobserved. This is a provisional, low-speed simulation controller, with no collision-free or complete-coverage guarantee.

## Interfaces

| Topic | Meaning |
|---|---|
| `/camera/image_raw`, `/camera/camera_info` | 640 × 480 RGB and camera intrinsics |
| `/camera/depth_metric` | 320 × 240 Gazebo depth image in metres, `32FC1`; required for motion |
| `/perception/depth_relative` | Inferred relative depth, `32FC1` |
| `/perception/avoidance_status` | Control state, reasons, model timing and sensor ages as JSON |
| `/jerry/tasks/state`, `/jerry/motion/state` | Mission lifecycle and actual motion authority |
| `/joint_states`, `/tf`, `/tf_static`, `/clock` | Model visualization and simulation clock |

No `/ultrasonic/*`, `/sim/sonar_rays/*`, `/map`, `/slam/pose`, `/exploration/path`, navigation `/odom` or `/scan` is published by the integrated session. Optics, masses, tyre friction and braking remain provisional.

## Rebuild and standalone tools

```bash
simulation/setup.sh          # regenerate URDF/SDF/worlds/bridge; colcon build
simulation/run_gazebo.sh     # standalone simulator, ROS domain 86
simulation/run_depth_view.sh # standalone depth dashboard, domain 86
```

`run_robot.sh --legacy` remains an explicit standalone launch path, also using this depth controller. Integrated missions use the supervisor; direct keyboard and `/cmd_vel` driving apply only to the standalone unprotected simulator. `run_gazebo.sh headless:=true` runs sensor rendering without the 3D window.

Edit model generators in `simulation/ros2_ws/src/vbmd_description/scripts/`. The original CAD mesh manifest is filtered during generation so rebuilding cannot restore ultrasonic modules. An older saved CAD assembly may still show the previous configuration until regenerated. CAD assets use millimetres; simulator geometry uses metres.

Reports and RGB/depth images are saved under the current `simulation/artifacts/jerry/<run>/depth/` directory through **Save report** or shutdown. No new map artifacts are generated. See the optional historical [MuJoCo prototype](README_MUJOCO.md) separately.

The physical ESP32 firmware remains a two-sensor implementation and has not been flashed or modified by this simulation change.
