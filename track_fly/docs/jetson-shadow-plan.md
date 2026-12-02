> **30 November 2026:** planning and following are now SUPER, on the drone and in Gazebo alike: [super.md](super.md).
> Anything here about the 2-D map, the viewpoint planner, `shadow_follow`, `gazebo_follow` or the `run_gazebo_jetson.sh` /
> `run_gazebo_shadow_drive.sh` scripts is history; that code was removed.

# Jetson AGX shadow-mode build: design contract

Started 2026-11-04. This is the working contract for the change set that makes
Track Fly run in real time on the Jetson AGX Orin, adds ArduPilot / Livox /
RealSense inputs, and shows everything live while a pilot flies the drone.

## Non-negotiable rule: nothing is sent to the flight controller

The stack computes and **displays** the velocity command it would send. It
never sends it. Concretely:

- No Track Fly node creates a publisher on any MAVROS setpoint, RC-override or
  actuator topic, or a client for any MAVROS command / mode / arming / param
  service. A test enforces this on the source and on the live ROS graph.
- MAVROS is launched with a telemetry-only plugin allow-list (no `command`,
  `setpoint_*`, `rc_io`, `param`, `waypoint`, `geofence`, `mission`).
- The computed command goes to `/track_fly/shadow/cmd_vel` only. The name is
  deliberate; nothing bridges it to the autopilot.
- The Gazebo simulation still moves its simulated rig. That is the only place
  a command has an effect.

## Target platform

Jetson AGX Orin, JetPack 6.2 (L4T R36.4), Ubuntu 22.04, **ROS 2 Humble run
natively** with the system Python 3.10: numpy 1.22, OpenCV 4.11, scipy 1.8,
TensorRT 10.3 + pycuda, onnxruntime-gpu 1.20 (TensorRT / CUDA / CPU providers),
pyrealsense2, MAVROS. numba and torch are not available to the system Python
and must not be required. Code must run on numpy 1.22.

Vehicle: Aurelia X6, CubePilot CubeOrange+, ArduCopter 4.5.4, MAVLink over USB
(`/dev/ttyACM0`, 115200). Sensors: RealSense D435i, Livox MID-360.

Everything runs natively, including the simulator: Gazebo Harmonic from the
OSRF apt repository and its ROS bridge compiled in the native workspace
(`docs/jetson-setup.md`, step 4). No container is used. (Until 5 November the
simulator ran in a container; the user asked for it to be removed.)

## Frames

- `track_fly_world`: ENU, origin at the autopilot's EKF local origin.
- `base_link`: FLU body frame.
- `camera_color_optical_frame`: x right, y down, z forward.
- `livox_frame`: the MID-360 sensor frame.
- Mounts (`base_link` to camera / LiDAR) come from `config/vehicle_mounts.yaml`
  and are published as static TF.

## Topics

| Topic | Type | Producer |
| --- | --- | --- |
| `/camera/camera/color/image_raw` | `sensor_msgs/Image` rgb8 | RealSense node (or replay / webcam source) |
| `/camera/camera/color/camera_info` | `sensor_msgs/CameraInfo` | same |
| `/camera/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/Image` 16UC1 mm | same (optional) |
| `/livox/lidar` | `sensor_msgs/PointCloud2` in `livox_frame` | `livox_ros_driver2` |
| `/mavros/...` | telemetry only | MAVROS |
| `/track_fly/vehicle/odometry` | `nav_msgs/Odometry` world to `base_link` | ArduPilot adapter |
| `/track_fly/vehicle/status` | `std_msgs/String` JSON `track_fly.vehicle_status.v1` | ArduPilot adapter |
| `/track_fly/lidar/world_cloud` | `sensor_msgs/PointCloud2` in `track_fly_world` | Livox adapter |
| `/track_fly/detector/detections` | `vision_msgs/Detection2DArray` | detector |
| `/track_fly/tracker/target` | `std_msgs/String` JSON `track_fly.target.v1` | tracker |
| `/track_fly/shadow/cmd_vel` | `geometry_msgs/TwistStamped`, body FLU, m/s and rad/s | shadow follower |
| `/track_fly/shadow/status` | `std_msgs/String` JSON `track_fly.shadow.status.v1` | shadow follower |
| `/track_fly/shadow/path` | `nav_msgs/Path` | shadow follower |
| `/track_fly/shadow/map` | `nav_msgs/OccupancyGrid` | shadow follower |

Dashboard: `http://<jetson>:8095/` (annotated camera, top-down map, command,
vehicle and health state).

## Work packages

| Package | Files it owns |
| --- | --- |
| Detector (TensorRT FP16, CUDA fallback) | `trt_detector.py`, `onnx_detector.py`, `detector.py`, `ros_detector.py`, `detector_benchmark.py`, `scripts/prepare_tensorrt.py`, `scripts/benchmark_detector.py`, their tests |
| Map and planner speed | `occupancy.py`, `gazebo_scan_map.py`, `planner.py`, `gazebo_visibility_snapshot.py`, new `rolling_map.py`, their tests |
| Gate and identity safety | `gazebo_velocity.py`, `belief.py`, `ros_gazebo_follow.py`, `ros_tracker.py`, their tests |
| Hardware interfaces, shadow follower, dashboard, launch, runner, docs | everything else, including `setup.py`, `package.xml`, `scripts/run_gazebo_perception.py`, `safety_limits.py` |

A package never edits another package's files; it reports the change it needs.

## Running tests

```bash
source /opt/ros/humble/setup.bash
[ -f ~/track_fly_ws/native/install/setup.bash ] && source ~/track_fly_ws/native/install/setup.bash
cd ~/drone_vla/yolo_fast_livo_UAV
PYTHONPATH=src/track_fly:$PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python3 -m pytest -q -p no:cacheprovider [files]
```

The pristine pre-change tree is `~/track_fly_ws/baseline/repo_2026-11-04/`
(use `diff -ru` against it).
