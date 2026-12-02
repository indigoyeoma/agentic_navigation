# Native C++ sensor drivers (`track_fly_drivers`)

Added 19 November 2026 at the user's request ("update the lower sensors to be more low level, with C++,
for better control"; choices: native drivers only, Python path kept and switchable). Snapshot from
before: `~/track_fly_ws/baseline/repo_2026-11-19_pre_native_drivers/`.

Two C++ (rclcpp component) drivers that talk to the devices themselves, in `src/track_fly_drivers`
(linked into `~/track_fly_ws/native/src`):

| Node | Device | Library | Replaces |
| --- | --- | --- | --- |
| `realsense_driver` | Intel RealSense D435i | librealsense2 2.56.5, the RSUSB build in `~/opt/librealsense-rsusb` (the one pyrealsense2 uses) | `camera_publisher` (pyrealsense2) |
| `mid360_driver` | Livox MID-360 | Livox SDK2 (`/usr/local`), or its own UDP sockets (`mode:=passive`) | `livox_ros_driver2` |

Their output is what the rest of the stack already reads: the same topics, encodings, frames and
PointCloud2 layout, and status JSON that is a superset of the Python node's. They publish sensor data
and status only. Neither has any autopilot interface, and both refuse topics that contain "mavros".
`test_native_drivers.py` checks the C++ sources the way `test_no_actuation.py` checks the Python.

## Running

```bash
cd ~/track_fly_ws/native && source /opt/ros/humble/setup.bash && source install/setup.bash
colcon build --packages-select track_fly_drivers          # once, about 30 s
ros2 launch track_fly shadow.launch.py drivers:=native    # camera:=realsense and lidar:=livox become native
ros2 launch track_fly shadow.launch.py console:=live drivers:=native   # autopilot from the console, sensors native
```

`drivers:=python` (the default) keeps the earlier nodes. **A native driver needs its device to itself.**
The lab console's `realsense2_camera` and `livox_ros_driver2` must not run: use "Stop sensors" on the
console page (:8080) and keep its MAVROS. With `console:=live drivers:=native`, only the vehicle comes from the
console. A sensor given explicitly (`camera:=external`) stays on the console. `console_link` then requires
only the console streams that are still used. A native driver never publishes under the console's
`/mavros` namespace: such a `camera_ns` or `lidar_topic` is moved to `/track_fly/camera` or
`/track_fly/livox/...`.

Launch arguments: `livox_mode:=sdk|passive`, `lidar_clock:=auto|mapped|sensor|arrival`. Every other
setting is a node parameter (below). The camera options can also be changed while the driver runs:

```bash
ros2 param set /track_fly/camera exposure 120        # also gain, white_balance, auto_exposure, ...
ros2 topic echo /track_fly/camera/status             # requested and actual value, range errors
```

Each driver also runs standalone (`ros2 run track_fly_drivers mid360_driver --ros-args -p ...`) or as a
component (`track_fly_drivers::Mid360Driver`, `track_fly_drivers::RealSenseDriver`).

## What "lower level" buys

### MID-360: the sensor's own clock instead of arrival times

When the MID-360 is not PTP-synchronised, `livox_ros_driver2` replaces every packet's timestamp with the
host clock at the moment its SDK callback runs (`pub_handler.cpp`, `GetEthPacketTimestamp`). It also cuts
frames on a wall-clock timer. Every point time and every IMU stamp therefore carries that packet's network,
kernel and queueing delay, and so do the deskewing and FAST-LIO2, which consume them.

`mid360_driver` keeps the sensor's own timing and estimates only where the sensor clock sits on the host
clock (`clock_mapper.hpp`):

- It takes a lower envelope of arrival − sensor time, per 250 ms bucket.
- It fits the crystal drift from the bucket minima, ignoring buckets more than 1 ms above the fit.
- It never maps a packet later than its own arrival.
- It resets on a sensor reboot (time back more than 0.5 s), a PTP takeover (an arrival earlier than
  possible), or an NTP step of the host clock (two whole buckets late).

Frames are cut at multiples of 100 ms of *sensor* time and published as soon as the next frame's first
packet arrives. A PTP/GPS-synchronised packet time is used directly when it is plausibly the host clock.

Other controls:
- **SDK mode:** work mode, point type (`high`/`low`), scan pattern and IMU on/off.
- **Accounting:** lost and reordered packets, from the 16-bit counters.
- **Passive mode:** kernel receive timestamps (`SO_TIMESTAMPNS`), an 8 MB socket buffer, and never a
  packet sent to the sensor.

What the stack sees is unchanged: 26-byte points (x, y, z, intensity float32; tag, line uint8; timestamp
float64 absolute ns), "no return" shots at (0, 0, 0) kept unless `drop_no_return`, and `line` = index in
packet mod 4. The header stamp is the first point and the IMU is in g. `/livox/imu` sits beside
`/livox/lidar` for FAST-LIO2. QoS is reliable, as `livox_ros_driver2`: the patched FAST-LIO subscribes to
the IMU reliably.

### D435i: latency, time and exposure under control

- **Latency.** librealsense's callback hands each frame to a queue of one (the newest wins), and it is
  published at once. The device's internal queue is `frames_queue_size` (2). Only what the stack reads is
  published: colour, camera info and, on request, aligned depth. The console's `realsense2_camera` also
  publishes point clouds and compressed transports, at 94 % of a core.
- **Time.** `global_time` gives hardware timestamps on the host clock. `stamp_point:=mid_exposure` moves
  the stamp to the middle of the exposure, from frame metadata. The default `frame` keeps the timestamp
  the other drivers use. The status reports how far apart the two are (`mid_exposure_before_stamp_ms`).
- **Exposure.** `auto_exposure_priority` is 0 by default, so the frame rate stays fixed in dim light
  instead of the camera lengthening exposures and dropping rate. These are parameters, range-checked
  against the device: `auto_exposure`, `exposure`, `gain`, `auto_white_balance`, `white_balance`,
  `backlight_compensation`, `power_line_frequency`, `emitter_enabled`, `laser_power`. Use −1 to keep the
  device's setting.
- **Accounting.** Frames lost before the node are counted from the hardware frame counter. Latency is
  measured per frame from capture to callback and from capture to publish. A camera that drops off USB is
  re-opened.

## Parameters

`mid360_driver`:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `mode` | `sdk` | `sdk` or `passive` |
| `config_path` | track_fly `config/mid360_config.json` | The SDK2 JSON. Host IP and ports are read from it |
| `host_ip`, `point_port`, `imu_port` | from the config | Overrides (passive mode, tests) |
| `cloud_topic`, `imu_topic` | `/livox/lidar`, `/livox/imu` | |
| `frame_id`, `imu_frame_id` | `livox_frame` | |
| `clock` | `auto` | `auto`, `mapped`, `sensor` or `arrival` (the console driver's method) |
| `frame_period_ms` | 100 | |
| `drop_no_return` | false | |
| `transport_delay_us` | 0 | Known minimum network delay, subtracted |
| `configure_sensor` | true | SDK mode |
| `point_type` | `high` | SDK mode |
| `scan_pattern` | `non_repetitive` | SDK mode |
| `enable_imu` | true | SDK mode |
| `receive_buffer_bytes` | 8388608 | |
| `status_topic` | `/track_fly/lidar_driver/status` | |

`realsense_driver`:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `serial` | | Empty: the first device found |
| `width`, `height`, `fps` | 640, 480, 30 | |
| `depth` | false | The launch file sets it for `person_input:=rgbd` |
| `camera_ns` | `/camera/camera` | |
| `frame_id` | `camera_color_optical_frame` | |
| `frames_queue_size` | 2 | |
| `global_time` | true | |
| `stamp_point` | `frame` | `frame` or `mid_exposure` |
| `retry_s` | 2 | |
| camera options | see above | |
| `status_topic` | `/track_fly/camera/status` | |

## Verified (19 November 2026, no device: the D435i was held by the console, the MID-360 unplugged)

- **C++ unit tests:** 23, `colcon test --packages-select track_fly_drivers`.
  - The clock mapper against an exact truth: drift, a reboot, a PTP jump, an NTP step, a stall that is
    not a reset, reordering between the IMU and point streams, and the never-later-than-arrival bound.
  - Packet decoding and frame assembly: boundaries, straddling packets, low precision, no-return shots,
    late packets, the size cap, and the counters across the wrap.
- **Python:** `test_native_drivers.py` (17).
  - A C++-assembled cloud is read by `livox_cloud.parse_points`, `parse_point_times`, `point_offsets_ns`
    and `keep_mask` with the right values (20,000 points over 100 ms, per-point times usable for
    deskewing).
  - The C++ sources have no command interface.
- **Launch:** `test_shadow_launch.py` gained 8 tests: wiring, the console combination and the namespace
  rule.
- **Loopback chain:** `scripts/native_drivers/mid360_emulator.py` (wire-format packets, a known drifting
  sensor clock, random delays and stalls, FIFO per stream) → `mid360_driver` (passive) → the real
  `livox_adapter` with the bench vehicle. 95 of 95 clouds were accepted: stamp source `sensor`, deskew
  on, 0 fallbacks, 100 ms scan span.
- **Stamp accuracy against the emulator's truth** (`scripts/native_drivers/run_mid360_clock_bench.sh`, 30 s
  per policy, results in `~/track_fly_ws/bench/2026-11-19-native-drivers/mid360_clock/`). The delay floor is
  0.3 ms, with an exponential 1 ms of jitter and a 30 ms stall every 3 s; 280 clouds and about 5,570 IMU
  samples per run:

  | | Cloud stamp − truth | IMU stamp − truth |
  | --- | --- | --- |
  | `clock:=auto` (mapped) | p50 0.316 ms, p99 0.339 ms, max 0.342 ms | p50 0.316, p99 0.340, max 0.343 ms |
  | `clock:=arrival` (as livox_ros_driver2) | p50 2.30 ms, p95 4.51 ms, max 7.04 ms | p50 1.06, p99 7.00, max 33.0 ms |

  The mapped error sits on the delay floor, which cannot be observed without PTP: subtract it with
  `transport_delay_us` once it is measured. It spreads by 0.045 ms (p1-p99), against 5.8 ms for arrival
  stamps. Arrival here is the *kernel* receive time, so it is already better than the console driver's
  callback time. Drift was estimated at 34.6 ppm (true value 35), with 0 resets, 0 lost packets, 20,000
  points per cloud, and frames cut on the 100 ms boundaries of sensor time. The driver used about 8.5 % of
  one core at 2,083 packets/s plus 10 clouds/s, including serialisation.

## The Livox adapter in C++ and CUDA (`livox_adapter_native`, 20 November 2026)

At the user's request ("the livox lower level for faster compute", "with the cuda as well", "make it native and
cuda by default"), track_fly's Python `livox_adapter` (ros_livox.py: filter, deskew, transform, ground height)
has a C++ port in this package. It is now the **default** (`lidar_adapter:=native lidar_backend:=cuda`). The
Python node is one argument away: `lidar_adapter:=python`.

| File | What |
| --- | --- |
| `include/track_fly_drivers/lidar_adapter_core.hpp` | livox_cloud.py + ground_estimate.py, line for line (no ROS); `CpuBackend`; `AutoBackend` |
| `src/lidar_adapter_cuda.cu` | CUDA backend: `k_filter` (one thread per point) → cub `DeviceSelect::Flagged` → `k_transform` |
| `include/track_fly_drivers/lidar_adapter_pipeline.hpp` | the node's logic (wait for poses, stats, ground message) shared by the node and the replay tool |
| `src/livox_adapter.cpp` | the ROS node / component `track_fly_drivers::LivoxAdapter` (`livox_adapter_native`) |
| `tools/livox_adapter_replay.cpp` | runs the pipeline on a recorded cloud (parity test, benchmark) |

Same topics, parameters, QoS, status (`track_fly.lidar_status.v1` plus `implementation`, `backend`, `device`,
`processing_ms_p50/p95`) and ground message as the Python node. Extra parameters: `backend` (`cuda` default |
`auto` | `cpu`) and `cuda_zero_copy` (`auto`: on for an integrated GPU). On the Orin the GPU reads the cloud from
and writes the result to pinned, mapped host memory (no device copies). `backend:=cuda` falls back to the CPU
when CUDA is unusable (status `cuda_unavailable`) or fails while running (status `cuda_retired`). `auto` runs
each scan on whichever backend was faster recently and probes the other every 20th scan.

With `drivers:=native`, `mid360_driver` and the adapter run in one `component_container_mt` with intra-process
communication: each scan is handed over as a pointer, not serialised.

Build: `colcon build --packages-select track_fly_drivers` (CMake finds `/usr/local/cuda/bin/nvcc`, builds for
sm_87; without nvcc the adapter is CPU-only). Agentic_Navigation links this package into its `ros_ws`
(`setup_ros_ws.sh`).

**Voxel cloud (default since 20 November, at the user's request).** The world cloud is published as one point per
occupied 0.2 m cube of a grid fixed in the world: the mean of that cube's points. The cubes lie within the
`max_range_m` sphere around the LiDAR. Use `lidar_voxel_m:=0` for every point. The ground height is still measured
on every point. Live on the MID-360 (bench, indoors): 3,214 kept points became 775. The Python adapter has no
voxel option; its cloud is every point.

**Live view:** `scripts/native_drivers/live_lidar.launch.py` (the driver, listening only, and the adapter in one
process) plus `scripts/native_drivers/lidar_view.py --port 8099 --bench-pose 0.95`. The view is a web page with a
top view, a side view and the status; it needs the token it prints. Run both on an isolated domain
(`ROS_DOMAIN_ID=96 ROS_LOCALHOST_ONLY=1`). The console's Livox driver must not be receiving: on 20 November it was
stale and the data ports were free.

### Verified (20 November 2026, on the AGX Orin, 50 W mode, no device needed)

- **Same cloud as the Python.** `test_native_adapter.py` (14) uses the real MID-360 scan of 10 November with a
  vehicle turning at 0.8 rad/s. Five parameter sets × CPU and CUDA: same points in the same order (within
  2e-6 m), same stamp, origin, number of deskew segments, returns, stamp source and ground height. Plus a
  scan without its poses (held, not guessed) and a wrong frame (rejected with the Python's message).
- **C++ tests:** `test_lidar_adapter_core` (12). Among them, CUDA == CPU bit for bit on 0–60,000 points, and
  `auto` follows a GPU that becomes busy and free again.
- **Launch:** `test_shadow_launch.py` (+9) and `test_native_drivers.py` (the safety scan now covers the
  adapter and the `.cu`). Full suite: 1900 passed (yolo_fast_livo_UAV), 1904 (Agentic_Navigation copy).
- **Per scan, identical input** (`scripts/native_drivers/bench_livox_adapter.py`, results in
  `~/track_fly_ws/bench/2026-11-20-native-adapter/`), median ms, from on_cloud to the ground estimate:

  | Scene (kept points) | Python | C++ CPU | CUDA (GPU idle) |
  | --- | --- | --- | --- |
  | real indoor scan, default filters (2,231) | 8.3 | 0.29 | 0.26 |
  | real scan, every return (8,399) | 13.9 | 0.47 | 0.35 |
  | outdoor-like, 20,000 | 18.4 | 0.98 | 0.44 |
  | outdoor-like, 50,000 | 37.5 | 2.46 | 1.03 |
  | outdoor-like, 100,000 | 75 | 4.9 | 2.1 |

  (`bench_idle_final.json`; CUDA with zero-copy. With normal device copies CUDA takes 15-40 % longer.) **With
  the GPU busy** (`bench_gpu_loaded.json`: another process running fp16 matmuls non-stop, standing in for the
  VLM servers), every CUDA scan waits for a time slice: about 5.1 ms whatever its size, while the CPU path is
  unaffected. That is what `lidar_backend:=auto` is for.
- **Through ROS** (`scripts/native_drivers/run_adapter_loopback.sh`: mid360_emulator → mid360_driver passive →
  adapter → probe, 20,000-point scans at 10 Hz, 15 s): native CUDA 151/151 scans deskewed, 0 dropped, 1.66 ms
  per scan, driver + adapter 27 % of one core, cloud 55 ms after its scan start. Python adapter: 14.7 ms per
  scan, 135 % of a core, 89 ms.

### Not yet verified

The native adapter on the real MID-360 and in flight (same checklist as below); `backend:=cuda` while the
VLM servers run on the real drone (if scans lag, use `lidar_backend:=auto` or `cpu`).

## Not yet verified (needs the devices)

The first live run needs the console's sensors stopped (console page: Stop sensors), and the MID-360
powered and on `eno1`.

1. `ros2 run track_fly_drivers realsense_driver`: frames at 30 Hz, `timestamp_domain` "Global Time",
   frame-counter losses, and setting `exposure` while it runs.
2. Latency, on identical input: one passive probe subscriber (`scripts/benchmarks/latency_probe.py`)
   against `realsense_driver`, `camera_publisher` and the console's `realsense2_camera` in turn, from
   capture stamp to arrival. The default stays `drivers:=python` until the native driver is measured faster.
3. `mid360_driver mode:=sdk`: discovery, "configuration" all `ok` in the status, 10 Hz, about 20,000
   points per cloud, 200 Hz IMU, and `drift_ppm` and `arrival_delay_ms` on the real link.
4. `mode:=passive` beside nothing else (same ports as the SDK).
5. FAST-LIO2 on the native driver's cloud and IMU, standing still (`vehicle:=lio`, `docs/lio.md`): the
   same health as on the console driver.
