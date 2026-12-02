# ROS 2 package build

The current `track_fly` ament_python package installs the core Python library.
It provides opt-in read-only detector, RGB-D adapter and tracker nodes described
in `inference-tooling.md`, `ros-rgbd-contract.md` and `ros-tracker.md`. The
`perception.launch.py` entry point runs those three nodes in `/track_fly` with
disabled defaults. It provides no flight command interface.
The package manifest's maintainer contact and license are placeholders that must
be replaced when the project owner and license are established.

On a machine with ROS 2 Jazzy, colcon, NumPy and pytest installed, from the
repository root:

```bash
source /opt/ros/jazzy/setup.bash
colcon build --packages-select track_fly
source install/setup.bash
python3 -c 'import track_fly; print(track_fly.__file__)'
colcon test --packages-select track_fly
colcon test-result --verbose
```

To start the disabled perception pipeline after sourcing the install:

```bash
ros2 launch track_fly perception.launch.py
```

The launch requires explicit startup parameters to enable: `enabled:=true`,
`calibration_validated:=true`, `alignment_validated:=true`, a local `model_path`,
and `rgb_topic`, `depth_topic`, `camera_info_topic` and `world_frame` matching
verified input data. Class count, person class/label and provider must match the
model. It defaults to `resize_mode:=ultralytics_linear`; use the preprocessing
validated for the actual model. Set `use_sim_time:=true` only when all inputs,
TF and nodes share that clock. See the component contracts for calibration,
freshness, queue limits, manual selection and source-time requirements.

The detector publishes `/track_fly/detector/detections`, RGB-D measurements use
`/track_fly/rgbd/measurements`, and the selected target heartbeat is
`/track_fly/tracker/target`. The one-time selection input defaults to
`/track_fly/select` and is configurable. Camera drivers are separate processes.
The installed launch was exercised with its disabled defaults in an isolated
localhost ROS domain and exited cleanly through a scheduled launch shutdown;
enabled live-camera operation remains unvalidated.

The independent Python test path (without ROS) is `python -m pip install -e
'.[test]'` followed by `python -m pytest`. A workstation build does not verify
the ROS/JetPack combination on the Orin Nano. Do not start or arm a vehicle as
part of this build.
