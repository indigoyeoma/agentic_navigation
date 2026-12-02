> **30 November 2026:** planning and following are now SUPER, on the drone and in Gazebo alike: [super.md](super.md).
> Anything here about the 2-D map, the viewpoint planner, `shadow_follow`, `gazebo_follow` or the `run_gazebo_jetson.sh` /
> `run_gazebo_shadow_drive.sh` scripts is history; that code was removed.

# Jetson AGX Orin setup (JetPack 6, ROS 2 Humble)

The stack runs natively on the Jetson's own ROS distribution, Humble, with the
system Python 3.10. Nothing here needs root except installing the Livox
driver's dependencies if you choose the system-wide route; the steps below
keep everything in `~/track_fly_ws`.

What the system Python must already provide (it does on a stock JetPack 6.2
with `nvidia-jetpack` and the ROS desktop install used here): numpy 1.22+,
OpenCV, PyYAML, TensorRT 10.3 with `pycuda`, `onnxruntime-gpu`,
`pyrealsense2`, and the ROS packages `mavros`, `mavros_msgs`, `cv_bridge`,
`tf2_ros`, `pcl_conversions`.

## 1. Native workspace

```bash
mkdir -p ~/track_fly_ws/native/src && cd ~/track_fly_ws/native/src
git clone --depth 1 -b humble https://github.com/ros-perception/vision_msgs.git
ln -s ~/drone_vla/yolo_fast_livo_UAV/src/track_fly track_fly
cd .. && source /opt/ros/humble/setup.bash
colcon build --packages-select vision_msgs --cmake-args -DBUILD_TESTING=OFF
source install/setup.bash
colcon build --packages-select track_fly --symlink-install
```

`--symlink-install` means edits in the repository take effect without
rebuilding; rebuild only after adding a launch file, a config file or an
entry point.

## 2. Detector model and TensorRT engine

```bash
mkdir -p ~/track_fly_ws/models
# Export yolov8n.pt to ONNX as described in docs/inference-tooling.md, then:
#   ~/track_fly_ws/models/yolov8n.onnx
```

The first start with `detector_backend:=tensorrt` builds an FP16 engine next
to the model (a few minutes) and reuses it afterwards. An engine is tied to
this device and TensorRT version; it is rebuilt automatically when either
changes.

## 3. Patched SUPER (only for the Gazebo follower)

Clone SUPER at the pinned commit into `~/track_fly_ws/native/src/SUPER`, apply
the patches in the order given in `docs/gazebo-follow-controller.md`, and
build `mars_quadrotor_msgs`, `rog_map`, `super_planner` with colcon in the
same workspace. One correction to that list: apply
`super-2ad3419-gazebo-planar-height-follow-on.patch` with
`git apply --exclude=super_planner/CMakeLists.txt`; its CMake hunk refers to a
`track_fly_backup_replay` target that no patch in this repository creates, and
it only adds test executables.

## 3b. FAST-LIO2 (LiDAR-inertial odometry; `lio:=shadow`, `vehicle:=lio`)

FAST-LIO2 at a pinned commit with one patch from this repository (what the patch does and why:
`docs/lio.md`). It needs nothing that is not already installed (PCL, Eigen, `pcl_conversions`,
OpenMP); in particular no `livox_ros_driver2` and no `pcl_ros`.

```bash
cd ~/track_fly_ws/native/src
git clone --branch ROS2 --recursive https://github.com/hku-mars/FAST_LIO.git
cd FAST_LIO && git checkout cc3c9e8b1469b33b8072764d6db2348ed6dc597f
git apply ~/drone_vla/yolo_fast_livo_UAV/patches/fast-lio-cc3c9e8-track-fly.patch
cd ~/track_fly_ws/native && source /opt/ros/humble/setup.bash
colcon build --packages-select fast_lio --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release   # about 3 minutes
colcon build --packages-select track_fly --symlink-install
```

`tests/test_fast_lio_patch.py` fails if the checkout is anything other than that commit plus that patch.

## 4. Gazebo Harmonic and its ROS bridge (only for the simulator)

Everything runs natively; no container. Gazebo Harmonic comes from the OSRF
apt repository (the one step that needs `sudo`):

```bash
sudo curl -fsSL https://packages.osrfoundation.org/gazebo.gpg -o /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] http://packages.osrfoundation.org/gazebo/ubuntu-stable $(lsb_release -cs) main" \
  | sudo tee /etc/apt/sources.list.d/gazebo-stable.list >/dev/null
sudo apt-get update
sudo apt-get install -y gz-harmonic ros-humble-actuator-msgs ros-humble-gps-msgs libgflags-dev
```

The ROS 2 bridge for Humble + Harmonic has no arm64 binaries, so it is
compiled in the native workspace (about 15 minutes):

```bash
cd ~/track_fly_ws/native/src
git clone -b humble https://github.com/gazebosim/ros_gz.git    # verified at 856e319
cd ros_gz
for d in ros_gz ros_gz_image ros_gz_sim_demos ros_ign ros_ign_bridge ros_ign_gazebo \
         ros_ign_gazebo_demos ros_ign_image ros_ign_interfaces test_ros_gz_bridge; do
  touch $d/COLCON_IGNORE; done                          # only the bridge and gz-sim launch are used
cd ~/track_fly_ws/native && source /opt/ros/humble/setup.bash
GZ_VERSION=harmonic MAKEFLAGS=-j6 colcon build \
  --packages-select ros_gz_interfaces ros_gz_bridge ros_gz_sim \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
```

Then run the closed-loop experiment:

```bash
cd ~/drone_vla/yolo_fast_livo_UAV
scripts/run_gazebo_jetson.sh ~/track_fly_ws/runs/first_run
```

The first run also compiles the two small Gazebo-side helpers (the LiDAR ray
relay and the evaluation-only actor pose plugin) into
`~/track_fly_ws/gz-helpers`. To look at the world by hand:

```bash
export GZ_SIM_RESOURCE_PATH=~/drone_vla/yolo_fast_livo_UAV/gazebo/models
gz sim ~/drone_vla/yolo_fast_livo_UAV/gazebo/worlds/person_follow.sdf
```

## 5. Livox MID-360 driver

On the drone, the lab console's driver owns the sensor: use `console:=live`, or
`lidar:=external` with its topic. Nothing else is needed.

For a native driver (`lidar:=livox`), build Livox-SDK2 and `livox_ros_driver2` yourself; this
repository has no install script for them, and that path has never been run. Two drivers cannot
share the sensor, so stop the console's first. `config/mid360_config.json` already holds this
drone's addresses (Jetson 192.168.1.89, MID-360 192.168.1.189, the same as the console's);
another sensor needs its own, and the Jetson's Ethernet port needs a static address on that subnet.

## 6. ArduPilot

Nothing to build: MAVROS is used as installed, with
`config/mavros_apm_telemetry.yaml`. Set `SR0_POSITION` and `SR0_EXTRA1` to 20
on the vehicle (see `docs/shadow-mode.md`). To test without the vehicle:

```bash
scripts/ardupilot_sitl.sh 3 &                                   # needs a built ArduPilot tree
ros2 launch track_fly ardupilot_telemetry.launch.py fcu_url:=tcp://127.0.0.1:5790
python scripts/verify_ardupilot_sitl.py --mavlink tcp:127.0.0.1:5792 --output result.json
```

`verify_ardupilot_sitl.py` is the only file in the repository that sends
MAVLink commands. It refuses any endpoint other than a TCP port on 127.0.0.1
and is not part of the installed package.

## Running the tests

```bash
source /opt/ros/humble/setup.bash && source ~/track_fly_ws/native/install/setup.bash
cd ~/drone_vla/yolo_fast_livo_UAV
PYTHONPATH=src/track_fly:$PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python3 -m pytest -q -p no:cacheprovider
```

## ROS 2 transport settings

ROS 2 Humble's default Fast DDS transports drop megabyte-sized images and
point clouds on this machine under load (measured: 39 % of 922 kB images at
15 Hz delivered). The package ships two profiles that fix this without root:

| Profile | Use |
| --- | --- |
| `config/fastdds_local_large.xml` | everything on this computer: 64 MB shared memory, UDP on loopback only |
| `config/fastdds_network_large.xml` | sensors, MAVROS or viewers on other computers or containers |

`shadow.launch.py` selects one automatically (argument `dds_profile`), and
`scripts/run_gazebo_jetson.sh` uses the local one. To use one by hand:

```bash
export FASTRTPS_DEFAULT_PROFILES_FILE=~/track_fly_ws/native/install/track_fly/share/track_fly/config/fastdds_local_large.xml
unset ROS_LOCALHOST_ONLY        # it would add a second, default-sized set of transports
```

If MAVROS runs on another computer (for example a NUC on the drone), the two
clocks must be synchronised (chrony or PTP). The ArduPilot adapter rejects
local-position messages whose stamp is more than 0.5 s from their arrival time
and names the offset in its warning.

## One BLAS thread per Python node

numpy on this Jetson links multithreaded OpenBLAS, which starts one
busy-waiting thread per core. The Track Fly nodes only multiply small matrices,
so the extra threads add no speed but burn CPU: replaying the tracker tests used
507 % CPU with the default 12 threads and 100 % with one, in the same wall time.
`shadow.launch.py`, `perception.launch.py` and the Gazebo runner therefore set
`OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`; do the same when starting a
node by hand.
