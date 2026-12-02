# Provisional Gazebo sensor bench

This is a **stationary fixture**, not a flyable X6, flight controller, localization system, map, planner, or safety system. The body geometry, mount positions, camera, LiDAR field of view, range and noise are provisional editable values in `worlds/sensor_bench.sdf`; no X6-specific dimensions, mass, inertia, rotor layout or propulsion are asserted. The fixture uses x forward, y left, z up. Its initial pose is world (0, 0, 1 m), and the camera points along +x. The two wall pieces leave a 2 m opening. The target is static.

The rotating, uniform GPU LiDAR grid is a rough stand-in only; it does not reproduce Livox scan pattern, point timing, return behavior, dropout, latency, or detection probability. It has approximate 360° horizontal and -7° to +52° vertical coverage, with a configurable Gaussian noise model; it does not model frame, propeller or payload occlusion. The camera model, range, noise, update rates, scene and geometry must be calibrated to measurements before meaningful sensor comparisons. Camera and LiDAR are rendering sensors and need a working Gazebo rendering backend. The sensor outputs and generated frame IDs have not been calibrated for ROS TF, localization, or SUPER. In particular, SUPER's ROG-Map expects world-frame clouds; these fixture clouds must not be fed directly to it.

The simulated camera explicitly declares `camera_optical_frame` as its optical frame. Gazebo's camera points along +X while the ROS optical convention uses +Z; the optional simulation TF publisher supplies that rotation. [Gazebo Sensors 8's camera implementation](https://github.com/gazebosim/gz-sensors/blob/gz-sensors8/src/CameraSensor.cc) uses the declared optical ID in its image and camera-info headers. Both headers carried that ID in the host sensor probe, but their use does not verify the transform or calibration; check these independently before enabling the camera candidate path.

From the project root on a Jazzy installation with `ros_gz_sim` and `ros_gz_bridge`:

```bash
source /opt/ros/jazzy/setup.bash
colcon --log-base work/rea_sim_logs build --base-paths rea_super_sim --build-base work/rea_sim_build --install-base work/rea_sim_install
source work/rea_sim_install/setup.bash
ros2 launch rea_super_sim sensor_bench.launch.py
```

This starts Gazebo headless and bridges `/clock`, `/rea/camera/image`, `/rea/camera/camera_info`, `/rea/mid360/points`, and `/rea/imu`. To use a GUI on a machine with a display, pass `gz_args:='-r'`. Pass `world:=/absolute/path/to/world.sdf` to select a modified scenario. Use `ros2 topic list` and `ros2 topic hz /rea/imu` to inspect it. The SDF directly exposes the provisional sensor, noise, mounting and scene values for editing; launch arguments select the world and simulator mode. The bridge does not provide TF or motion compensation.

After building and sourcing all project packages, `ros2 launch rea_super_sim bringup.launch.py operator:=true health_monitor:=true` also starts the camera selector and advisory health monitor. The selector requires a display; the monitor remains unhealthy until independent health producers exist. This combined launch is not yet runtime-validated.

A later stage needs a validated multicopter/controller, localization, point transforms, mapping, planner and supervision, plus simulation of timing, occlusion and dropouts. No real-flight readiness follows from this bench.

## Target and validation status

This package uses architecture-independent source and does not assume that the development workstation and Jetson AGX have identical ROS, Gazebo, graphics, or driver versions. Jetson AGX compatibility and throughput remain unverified. GPU-rendered camera and LiDAR consume graphics, CPU and memory resources; test the chosen device, graphics stack and sensor rates before relying on this bench. It may be preferable to run Gazebo on the workstation and deployed autonomy on the Jetson, subject to later measurement.

On the development environment, `colcon build` succeeded and `gz sdf -k worlds/sensor_bench.sdf` returned `Valid`. Gazebo and its transport could not start inside the agent sandbox. In a normal workstation terminal, the user ran the stationary sensor probe successfully: it received a progressing simulation clock and structurally valid camera, camera-info, surrounding-LiDAR and IMU messages. The two camera headers used `camera_optical_frame`; the LiDAR frame was `x6_sensor_bench/base_link/mid360_like`. The brief probe logged EGL/DRI warnings, so the rendering backend, sustained timing, TF, calibration and sensor fidelity remain unverified. See `docs/environment_audit.md` and the saved host probe report for details.

### Bounded host sensor probe

After the workspace build and a passing host preflight, run this from a normal workstation terminal:

```bash
source /opt/ros/jazzy/setup.bash
source work/rea_install/setup.bash
python3 scripts/host_sensor_probe.py
```

It launches only the stationary sensor bench and Gazebo-to-ROS bridges, watches for a progressing `/clock` and at least three structurally valid image, camera-info, LiDAR and IMU messages, then stops its launch process group. It saves a `results.json` and `launch.log` under `work/host_sensor_probe/`. Exact source frame IDs, message sizes and local receipt rates are recorded for each stream. A unique Gazebo partition and randomly chosen local-only ROS domain reduce accidental cross-talk but are not security boundaries; keep real vehicles and unrelated nodes out of the test domain. `--timeout 120` allows a slower graphics initialization if needed.

A passing probe establishes only that those messages arrived and passed basic layout/finite-value checks. It does **not** establish that the image or camera-info frame uses optical axes, that calibration or TF is correct, that point timestamps represent the intended acquisition time, or that sensor data is suitable for mapping. It does not run the vehicle, planner or control bridge. The normal-host run passed; in the restricted sandbox it reported no streams and an early launch exit.

## Provisional multirotor experiment

Gazebo Sim 8 on this workstation includes `MulticopterVelocityControl`, `MulticopterMotorModel`, and `OdometryPublisher` systems. Its installed `multicopter_velocity_control.sdf` demonstrates these systems with a six-rotor configuration. PX4 and its ROS bridge were not found in the environment audit. To allow an offline dynamics experiment without committing to a real controller, generate a world from the local scene:

```bash
python3 rea_super_sim/tools/generate_multirotor_world.py --output work/provisional_hexarotor.sdf
source /opt/ros/jazzy/setup.bash
gz sdf -k work/provisional_hexarotor.sdf
# After following the package build and source commands above:
ros2 launch rea_super_sim sensor_bench.launch.py world:="$PWD/work/provisional_hexarotor.sdf"
```

This generates six alternating rotors with configurable geometry, mass, inertia derived from simple shapes, motor constants, gains and limits in `config/provisional_multirotor.json`; sensor and world properties remain editable in `worlds/sensor_bench.sdf`. The dimensions and rotor count are test assumptions, not claims about the X6. Default motor coefficients and control gains are based on the Gazebo 8 installed six-rotor example, not measured hardware. The rotor links have no collision geometry and arms, propeller and payload occlusion are not modeled. The controller uses simulator state; the odometry publisher exposes simulator ground truth, not a localization solution. The existing bridge intentionally does not expose a flight-command topic. This model has not been connected to SUPER or a supervisor, and controller enable, commands, frame conventions, timeouts, behavior on missing commands, motor response, collision behavior and stable flight are unverified. Do not use it for flight or safety conclusions. A replaceable flight-controller adapter and simulated or real localization remain required.

### Optional ground-truth odometry bridge

The generated model configures its Gazebo `OdometryPublisher` with 3-D output on `/model/provisional_hexarotor/odometry`, `world` as the parent frame and `base_link` as the child. The model and base-link origins coincide in this provisional SDF. The plugin uses the simulated model pose; the output is **ground truth for diagnostics**, not LiDAR-inertial localization. These labels do not themselves create ROS TF. Frame names, Gazebo topic and update rate are editable under `ground_truth_*` in `config/provisional_multirotor.json`; when changing them, regenerate the world and set matching bridge and consumer configuration.

With the generated world running, start a separate, opt-in bridge:

```bash
ros2 launch rea_super_sim ground_truth_odom_bridge.launch.py
ros2 topic echo /rea/sim/odometry
```

Override `gz_odom_topic:=/model/another_robot/odometry` and `ros_odom_topic:=/rea/sim/other_odometry` to use another namespace, matching the generated SDF. The bridge is unidirectional Gazebo to ROS (`gz.msgs.Odometry` to `nav_msgs/msg/Odometry`) and contains no command or TF bridge. Gazebo Sim 8's [OdometryPublisher interface](https://github.com/gazebosim/gz-sim/blob/gz-sim8/src/systems/odometry_publisher/OdometryPublisher.hh) documents its fields and default topic; its [implementation](https://github.com/gazebosim/gz-sim/blob/gz-sim8/src/systems/odometry_publisher/OdometryPublisher.cc) derives pose from simulated model state and expresses twist in the child/body frame. The installed Jazzy `ros_gz_bridge` library exports the matching conversion; the [upstream conversion](https://github.com/gazebosim/ros_gz/blob/ros2/ros_gz_bridge/src/convert/nav_msgs.cpp) copies its header, pose, twist and child frame. These upstream branch links are explanatory, not pinned dependencies; verify installed versions and frame conversion on the target. The plain odometry message does not provide measured uncertainty. Do not treat zero covariance as evidence of certainty.

The generated SDF passes `gz sdf -k` and the bridge launch description resolves its arguments. A normal-host passive vehicle probe received ground-truth odometry labeled `world` and `base_link`; the observation was too brief to establish resting stability or frame correctness. An attempted bridge launch in the sandbox failed during network initialization (`getifaddrs` denied; process exit `-6`). The launch command's parent process exit status did not reflect that child failure; inspect ROS process logs. Never substitute this ground truth for the required simulated sensor localization validation.

## Repeatable scenario fixtures

`tools/generate_scenario.py` derives five scenes from either the stationary sensor bench or a generated vehicle world: `solid_wall`, `doorway`, `blocked_doorway`, `corridor`, and `moving_target`. The doorway has a 2 m wide, 2.4 m high opening; the blocked version fills it. The corridor has side walls, an end wall and an obstacle. The moving-target scene uses the Gazebo Sim 8 `TrajectoryFollower` system to move a 0.6 × 0.6 × 1 m physical box between two waypoints. All dimensions and target motion are provisional scene parameters, not aircraft or sensor properties.

For example, after generating `work/provisional_hexarotor.sdf` above:

```bash
python3 rea_super_sim/tools/generate_scenario.py --input work/provisional_hexarotor.sdf --scenario moving_target --output work/scenarios/moving_target.sdf
gz sdf -k work/scenarios/moving_target.sdf
ros2 launch rea_super_sim provisional_flight.launch.py world:="$PWD/work/scenarios/moving_target.sdf"
```

The scenario generator refuses to overwrite an existing output unless `--force` is explicitly supplied. Control remains disabled unless explicitly enabled according to the provisional-flight instructions below. All five generated files passed the SDF validator on this workstation, and scene-generation tests passed. Physics, target movement, collision geometry and perception have not been observed in a running Gazebo session; the target plugin's motion depends on the simulation's physics and must be measured before use as evaluation ground truth.

Checks performed in this environment: the generator's structural/configuration tests passed, `gz sdf -k` accepted the generated world, and the ROS package builds. The normal-host passive vehicle probe received sensor and ground-truth odometry messages for about 0.21 seconds of simulation; it sent no commands. The sandbox cannot start Gazebo because it denies required filesystem and network access. See the environment audit for details. Controlled dynamics and controller response remain unverified, including takeoff, hover, stop, collision, stale-command and loss behavior. The AGX Orin build and performance are untested.

## Provisional LiDAR configurations

The generator supports separate surrounding-only, forward-only and dual-sensor worlds:

```bash
python3 rea_super_sim/tools/generate_multirotor_world.py --output work/mid_only.sdf
python3 rea_super_sim/tools/generate_multirotor_world.py --enable-forward-lidar --disable-mid360 --output work/forward_only.sdf
python3 rea_super_sim/tools/generate_multirotor_world.py --enable-forward-lidar --output work/dual_lidar.sdf
```

The optional forward GPU LiDAR is a generic, uniformly sampled test sensor with configurable pose, fields of view, range, rate, sample count and Gaussian range noise in `config/provisional_multirotor.json`. Its defaults are arbitrary test parameters, not specifications for the original Avia or Avia2; the actual device and mount are unconfirmed. It does not reproduce a Livox scan pattern, per-point timing, detection probability, latency, interference, realistic dropout, or vehicle occlusion. The existing surrounding sensor is likewise an approximation. For an enabled forward sensor, `ros2 launch rea_super_sim forward_lidar_bridge.launch.py` separately bridges `/rea/forward_lidar/points` from Gazebo. When using an isolated provisional launch, run this bridge with the same `GZ_PARTITION` and `ROS_DOMAIN_ID`; the integrated planner experiment currently expects the surrounding LiDAR. The default bridge publishes the surrounding sensor independently; do not concatenate clouds or assume correct free-space rays without validating each sensor's origin, timestamps, transforms and mapping semantics. A forward-only world has no surrounding sensor data even if its dormant bridge is present.

All three generated configurations passed `gz sdf -k` and generator unit tests on this workstation. The normal-host passive probes received the surrounding sensor's output; the forward sensor and coverage, localization, tracking, resource and latency comparisons have not yet been measured. Motion distortion, blind spots and timing remain important limitations for every configuration.

### Optional isolated control experiment

`provisional_flight.launch.py` launches the generated vehicle in a newly generated `rea_sim_<hex>` Gazebo partition. Control wiring is **off by default**. The process logs the partition and, when control is explicitly enabled, the unique ROS topic prefix. Only the expected provisional model/controller SDF is accepted for control. The ROS-to-Gazebo command bridge is fixed to `/rea_sim/command/twist` (`geometry_msgs/msg/Twist` to `gz.msgs.Twist`); it has no connection to a real flight controller and does not bridge the Gazebo enable topic. The optional ROS odometry bridge supplies Gazebo ground truth, not localization or TF. A separate ROS domain is mandatory for the control experiment and ROS discovery is requested on localhost. Select a domain that contains no real aircraft or other nodes, and do not share the generated Gazebo partition with another simulation. These identifiers are isolation aids, not authentication or security boundaries.

From the project root after building `scripts/build_rea.sh` and sourcing both the SUPER and rea overlays:

```bash
python3 rea_super_sim/tools/generate_multirotor_world.py --output "$PWD/work/provisional_hexarotor.sdf"
# Sensors and vehicle only; no command or odometry bridge, no adapter:
ros2 launch rea_super_sim provisional_flight.launch.py world:="$PWD/work/provisional_hexarotor.sdf"
# Simulation-only control experiment, in a domain with no other participants:
ros2 launch rea_super_sim provisional_flight.launch.py world:="$PWD/work/provisional_hexarotor.sdf" enable_sim_control:=true simulation_ros_domain:=42
```

The opt-in launch does not start SUPER or a heartbeat producer. Supply a test planner output at `/<run_id>/planning/pos_cmd` and a recurring explicit simulation heartbeat at `/<run_id>/enable_heartbeat` only in a controlled, isolated simulator test. The adapter suppresses output until the first valid timestamped command, odometry and heartbeat; after it starts, loss or invalid input yields a zero velocity proposal. Gazebo's upstream [MulticopterVelocityControl](https://github.com/gazebosim/gz-sim/blob/gz-sim8/src/systems/multicopter_control/MulticopterVelocityControl.hh) is initially active and begins control on the first Twist, **including a zero Twist**. It holds the last Twist when messages stop. Its `enable=false` stops rotor commands and can make an airborne model fall. None of these actions is a verified hover, landing, or fallback. The experiment requests launch shutdown if Gazebo, a sensor or odometry bridge, the command bridge, or adapter exits, but process shutdown and simulator response remain unverified; an abrupt crash can leave the last command active until Gazebo itself stops. Validate command-loss handling and independent supervision before closed-loop testing. In the current sandbox a control-disabled launch stopped after its sensor bridge failed with `getifaddrs` errors; the launch command returned zero despite the child failure, so inspect child logs rather than treating its exit code as success. Gazebo transport, control response and end-to-end behavior remain unverified here.

**Only after** validating Gazebo startup, the generated model's frames and scan timing, independent simulation supervision and command-loss behavior on the host, a manually supervised ROS-only connection can use the commands below. These prerequisites are not yet met in this workspace. A usable, separately validated SUPER configuration must be placed in the built copy's `super_planner/config` directory; it must preserve unknown versus observed-free space, enable and validate raycasting and known-free planning, and use appropriate motion limits. A separately validated simulation debug producer must supply synchronized, world-frame clouds and matching odometry on `/<run_id>/sync_cloud` and `/<run_id>/sync_odom`; the launch does not supply these. The `(0, 0, 0.2)` offset below is only the current provisional fixture value and must match the verified model and producer. This connection uses Gazebo ground truth, not the required LiDAR-inertial localization.

For a controlled example, explicitly choose `run_id:=rea_sim_0123456789abcdef` in the launch command above and confirm ROS domain 42 contains no real aircraft or other participants. In separate terminals, source `/opt/ros/jazzy/setup.bash`, `work/super_ros2/install/setup.bash` and `work/rea_install/setup.bash`, then set:

```bash
export ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=1
SIM_RUN_ID=rea_sim_0123456789abcdef
SIM_CONFIG=rea_sim_validated.yaml  # Replace with the basename of your validated configuration.
```

After the validated synchronized debug source is active, start SUPER with its input and output topics isolated to the same run:

```bash
ros2 run super_planner fsm_node --ros-args -p use_sim_time:=true -p config_name:="$SIM_CONFIG" \
  -p rea_sync_enabled:=true -p rea_sync_extrinsic_validated:=true -p rea_sync_cloud_deskewed:=true \
  -p 'rea_sync_sensor_offset:=[0.0,0.0,0.2]' \
  -r /cloud_registered:=/"$SIM_RUN_ID"/sync_cloud -r /lidar_slam/odom:=/"$SIM_RUN_ID"/sync_odom \
  -r /goal_pose:=/"$SIM_RUN_ID"/goal_pose -r /planning/pos_cmd:=/"$SIM_RUN_ID"/planning/pos_cmd \
  -r /planning_cmd/poly_traj:=/"$SIM_RUN_ID"/planning/poly_traj
```

Only after independent checks permit the controlled test, publish the explicit simulation heartbeat in another similarly sourced terminal:

```bash
export ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=1
SIM_RUN_ID=rea_sim_0123456789abcdef
ros2 topic pub --rate 10 /"$SIM_RUN_ID"/enable_heartbeat std_msgs/msg/Bool '{data: true}'
```

This heartbeat is a manual test input, not a safety supervisor, and is not started automatically. A planner goal must still be independently validated before it is sent. Stopping this publisher requests zero velocity after the adapter watchdog expires; it does not prove a safe hover or landing. Never attach these simulation-only topics, bridge, or commands to real hardware.

### Integrated simulation experiment

`integrated_experiment.launch.py` wires the provisional Gazebo world and bridges, simulation ground-truth cloud/odometry synchronizer, patched SUPER, a simulation command interlock, and the simulation velocity adapter under one generated run ID. The default `enable_experiment:=false` starts only the control-disabled provisional world. When explicitly enabled, the adapter receives `/<run_id>/guarded_pos_cmd` from the interlock, not raw `/<run_id>/planning/pos_cmd`. The interlock receives the raw position and polynomial messages, `/<run_id>/map/snapshot3d` and `/<run_id>/health`. No map producer, health producer, heartbeat, or goal is started by this launch. No currently available map establishes trusted free volume, so the interlock cannot forward a command; the standard SUPER build also emits trajectory ID zero, which the interlock rejects. The separate [trajectory ID experiment](../docs/super_trajectory_identity_experiment.md) is required for future matching-ID experiments, but remains insufficient to establish safety. Do not disable or bypass the interlock to make the integrated experiment move.

After any valid command has reached the adapter, loss of interlock output causes its existing receipt watchdog to issue a zero velocity proposal; before its first valid input it publishes nothing. A zero Twist is **not** a validated hover or landing and Gazebo controller behavior has not been tested here. The interlock cannot recall a previously delivered command, and a process or transport failure may leave Gazebo holding its last command. This wiring is an experiment, not a complete safety supervisor or a real-flight control path.

Before enabling the experiment on a normal workstation session, verify that its isolated ROS domain and Gazebo partition contain no other participants or real aircraft. Validate the simulated LiDAR's actual ROS `frame_id`, point timestamps, ground-truth odometry, rigid sensor pose, scan timing, and localization assumptions. The launch reads the LiDAR pose directly from the supplied generated SDF, uses it for both the debug synchronizer and ROG-Map's ray origin, and rejects unsupported SDF pose frames. It requires a reviewed YAML configuration with the documented topics, 3-D goals (`click_height <= -5`), raycasting and `frontend_in_known_free`; these checks do not establish that its free space or trajectory is safe. The launch checks and passes the same absolute configuration file to a SUPER binary with the explicit config-path patch. It checks the capability on the exact installed executable before starting any ROS control process; an unpatched executable is rejected. Do not modify the configuration between validation and node startup. The `super_build_verified` assertion still means the sourced binary contains both the simulation-clock and exact-pair patches; the capability check does not establish those properties. Review all five explicit assertions before setting them. Exact timestamp matching is the default; optional odometry interpolation also requires `interpolation_verified:=true` after separately validating its error bound.

After building and sourcing the project and patched SUPER overlays, the control-disabled launch is:

```bash
ros2 launch rea_super_sim integrated_experiment.launch.py world:="$PWD/work/provisional_hexarotor.sdf"
```

For a separately reviewed host test, supply `enable_experiment:=true`, an explicit unused `simulation_ros_domain`, `sensor_frame`, `super_config_directory` and `super_config_name`, and set `ground_truth_asserted`, `instantaneous_asserted`, `extrinsic_asserted`, `super_build_verified`, `configuration_reviewed`, and `interlock_bounds_verified` to true. Supply `interlock_bounds_min`, `interlock_bounds_max` as three-element YAML arrays and a positive `interlock_clearance`, all based on independently validated simulation geometry and vehicle envelope. The log reports the run ID and namespaced topics. Follow the isolated control experiment above for the separate, manual heartbeat and use only independently checked simulator goals; never attach this launch or those topics to aircraft hardware. No launch argument certifies sensor timing, observed-free volume, dynamic obstacles, an actual SUPER trajectory, or any controller fallback.

The ROS-only `scripts/test_guarded_adapter_chain.py --sandbox-shm` probe verifies that a synthetic unverified map and planner command produce neither a guarded command nor a velocity proposal. `scripts/test_provisional_adapter_gate.py --sandbox-shm` separately exercises no initial output, a directly injected synthetic valid adapter input, and the zero proposal after input loss. Neither probe launches Gazebo, proves source identity, or validates the controller's response. The sandbox flag is only accepted when IP socket creation is denied; omit it on a normal host and keep real aircraft out of the randomized test domain.

Optional `enable_sim_tf:=true` starts the simulation-only `rea_super_sim_tf` ground-truth TF publisher, reading the provisional body-to-LiDAR and camera mount poses from the same SDF. It additionally requires the actual, distinct `camera_optical_frame` and `camera_pose_asserted:=true`. The publisher composes the SDF camera mount with ROS optical axes; these assertions do not prove that Gazebo's bridged image and CameraInfo use the supplied optical frame. Verify actual frame IDs, timestamps and transforms on the running host. TF uses simulated ground truth and is not LiDAR-inertial localization. Do not start another `world -> base_link` TF authority in that ROS domain.

With simulation TF enabled, `enable_camera_gui:=true` additionally starts the camera viewer and unvalidated camera-candidate node. Set `camera_calibration_asserted:=true` and `camera_rectified_asserted:=true` only after checking the simulated CameraInfo, image rectification and frame alignment. The viewer displays `/rea/camera/image`; selections go to `/<run_id>/pixel_selection`, and the computed point and rejection reason go to `/<run_id>/camera/unvalidated_candidate` and `/<run_id>/camera/candidate_status`. The point is not sent to SUPER and does not command flight. Closing the viewer or losing either optional node requests launch shutdown; it is not a validated emergency-stop or controller failsafe. A graphical display is required.

Structural launch tests verify default inhibition, argument checks, SDF pose extraction and expected node creation. A separate synthetic ROS probe, `scripts/test_sim_tf_camera_live.py`, exercised ground-truth odometry through the TF publisher and camera candidate node; it used constructed data and no graphical viewer or controller. With the ROS and project overlays sourced, run it using `ROS_LOG_DIR="$PWD/work/ros_logs" python3 scripts/test_sim_tf_camera_live.py --sandbox-shm` only in the IP-restricted sandbox; omit the flag on an ordinary isolated host. No Gazebo or closed-loop run has been demonstrated for this launch; the current sandbox denies Gazebo's network transport and writable home log path.
