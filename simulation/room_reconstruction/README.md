# Your room for Gazebo

An editable approximation built from the 13 photos and 12.49 second video in
`Room3d-20261213T064249Z-1-001.zip`. Dimensions are assumed, as requested:
**3.8 × 3.5 × 2.75 metres**. This is a manually interpreted scene with
photo-derived textures, not a measured scan or a dense photogrammetric mesh.

![Room preview](preview_3d.png)

The bed, desk, chair, heater, bookcase, two wardrobes, bag, bedside cabinet,
window bench, curtains and rug follow the visible layout. Occluded geometry,
ceiling, furniture dimensions and material properties are estimates.

## Open in Gazebo Harmonic

From the repository root:

```bash
simulation/room_reconstruction/run_room.sh
```

This opens the standalone room. To include the project's robot without starting
a controller:

```bash
simulation/room_reconstruction/run_room.sh --robot
```

For the existing ROS camera/sensor/command bridge, use the already built project
workspace:

```bash
simulation/room_reconstruction/run_room.sh --ros-bridge
```

Add `--headless` for the server without a 3D window. The launcher defaults to
`GZ_PARTITION=captured_room_training` and the existing ROS launcher defaults to
`ROS_DOMAIN_ID=86`. Clients must use the same partition and domain. Autonomy is
disabled at launch. No training policy or exploration mission is started.

The current generated robot is copied from
`simulation/ros2_ws/src/vbmd_description/models/vbmd.sdf`; rebuilding the room
refreshes this snapshot. That robot's sensor configuration is inherited as-is.
The snapshot inspected for this task has an RGB camera and a rear sonar proxy;
it does not contain a front sonar sensor. A controller requiring a front sensor
will need an independently updated robot configuration before it can run.

## Files

| File | Use |
| --- | --- |
| `assets/captured_room/model.sdf` | Static Gazebo model, 50 primitive collision shapes |
| `assets/captured_room/model.config` | Gazebo model metadata |
| `assets/captured_room/meshes/` | UV-mapped surface meshes and materials |
| `assets/captured_room/materials/textures/` | Rectified crops from the supplied photos |
| `worlds/captured_room.sdf` | Standalone world, no network asset downloads |
| `worlds/captured_room_vbmd.sdf` | Project-local world with robot and absolute robot mesh paths |
| `exports/captured_room.obj` and `.mtl` | Textured visual geometry, metres, Z up |
| `maps/room.yaml` and `room.pgm` | Conservative occupancy map at 2.5 cm resolution |
| `maps/training_spawns.json` | 27 candidate poses in a connected free region |
| `layout.json` | Editable room dimensions, placements and assumptions |
| `parts.json` | Expanded visual and collision primitives |
| `build_report.json` | Geometry counts, source hashes and texture crop provenance |
| `floorplan.png` | Labelled estimated floor plan |
| `preview_3d.png` | Cutaway render; near walls and ceiling hidden in this preview |
| `validation/live_report.json` | Results from real Gazebo physics and camera checks |
| `validation/room_view.png` | Actual Gazebo camera rendering |
| `validation/robot_camera.png` | Camera image from the project robot |
| `captured_room_gazebo.zip` | Portable standalone room, exports, map and scripts |

The model origin is the centre of the room on the floor: +X points towards the
wardrobes, +Y towards the desk wall, and +Z upwards. The robot starts at
`(0.18, -0.35, 0.008)` facing +Y, with about **0.675 m** of projected clearance
to the nearest low collision geometry. The map's candidate poses use an
assumed robot radius of 0.18 m and at least 0.23 m clearance. Recompute and
recheck them after changing dimensions or robot size.

## Training use and limits

Collision surfaces include all four walls, a closed door, floor, ceiling and
the main obstacles. The desk uses legs and a drawer pedestal so its open lower
space remains accessible. The chair has a pedestal, spokes and casters.
Furniture is static; door joints, cloth, powered heating, mirror reflections,
cables and fine clutter are not simulated. The rug is a flat visual surface
over a continuous collidable floor, avoiding an artificial step at its edge.

The ceiling is collision-only, allowing an overhead view. Curtains are visual
surfaces over solid walls; hidden windows and outside rooms are not modelled.
Cabinet fronts and fabric use projected photos, with some baked lighting and
occlusion from the capture. This is suitable as a starting environment for
navigation and obstacle-avoidance experiments, with a separate training loop.
Dimensions, friction, lighting and appearance have not been calibrated against
the physical room, and no trained policy or real-world transfer is claimed.

The occupancy map projects collisions intersecting heights 0.01–0.23 m and
conservatively rasterizes them. It is a geometric helper, not an observed SLAM
map, and must not be supplied as privileged policy input when testing a robot
that is supposed to explore without a map. Sample different start poses from
`maps/training_spawns.json` for evaluation; the room itself has one fixed layout.

## Edit or rebuild

Edit `layout.json`, then run from the repository root:

```bash
MPLCONFIGDIR=/tmp/room-matplotlib /usr/bin/python3 -s simulation/room_reconstruction/build_room.py --reuse-textures
```

The `-s` selects the system Python packages on this workstation, avoiding the
conflicting user-installed NumPy/Matplotlib packages. The builder needs NumPy,
Pillow, OpenCV and Matplotlib. Omit `--reuse-textures` to regenerate the texture
crops from `source/`. Rebuilding regenerates the SDF worlds, OBJ, occupancy map,
candidate poses, reports, previews and ZIP. A portable ZIP recipient can use
`--reuse-textures` without the original private media. Gazebo itself does not
need these Python packages to open the ready-built room.

Check syntax, resource paths and collision metadata:

```bash
/usr/bin/python3 -s simulation/room_reconstruction/validate_room.py
```

Test actual physics contacts and camera rendering in an isolated Gazebo server:

```bash
/usr/bin/python3 -s simulation/room_reconstruction/validate_room.py --live --robot
```

The live test drops independent spheres onto the floor, bed, wardrobe and
ceiling, and underneath the desk. It checks camera output, the robot's resting
height and every sonar proxy present in the robot snapshot. It sends no actuator
commands and closes its owned simulator afterward. It needs local Gazebo
transport sockets and an EGL-capable renderer; execution from a restricted
sandbox may require approval.

The portable ZIP omits original source media, the project-specific robot world,
and robot mesh dependencies. Unzip it and run `bash run_room.sh` from the
extracted package directory. The room and its visual assets stay together;
no Fuel downloads or cloud service are required.

SDF implementation references: [Gazebo Harmonic worlds](https://gazebosim.org/docs/harmonic/sdf_worlds/)
and [SDFormat 1.9 collision geometry](https://sdformat.org/spec/1.9/collision/).
