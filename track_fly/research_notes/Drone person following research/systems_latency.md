# Systems-level latency optimisation for a ROS 2 camera-to-command pipeline on Jetson AGX Orin, and the latency budget for person following

Scope note: Track Fly (shadow mode), Jetson AGX Orin dev kit, JetPack 6.2 / L4T R36.4, ROS 2 Humble + Fast DDS, rclpy nodes, D435i RGB 640x480 @ ~15 Hz from a Jazzy lab-console container, MID-360 10 Hz, CubeOrange+ ArduCopter 4.5.4 via MAVROS. Measured: capture→detections 141 ms median (~100 ms before our node receives the frame); detector 14.5 ms loaded / 7.9 ms quiet; detections→range 13 ms; range→tracker 38 ms median / 83 ms p90 (10 Hz timer); tracker→follower 4 ms median / 49 ms p90 (20 Hz timer); total ≈190 ms median / ≈280 ms p90.

Local fact check (lightweight read-only query on this Jetson, 2026-11-08): `/etc/nv_tegra_release` = R36 rev 4.7; `nvpmodel -q` = `MODE_50W` (mode 3); CPUs online = 0–11 (12 cores); device-tree model = "NVIDIA Jetson AGX Orin Developer Kit". The 12-core count and 50 W mode mean this dev kit uses the **64GB-class power table** (the 32GB *module* table has no 50 W mode and only 8 cores), even though it has 32 GB RAM.

Source-quality legend used below: [Jetson] = measured on Jetson; [desktop] = x86 desktop; [vendor] = vendor's own claims; [forum] = user report; [unverified] = only seen in search snippet / secondary summary.

---

## Synthesis (objective): ranked latency fixes and a justified latency target

### Takeaway
The ~190 ms median / ~280 ms p90 is dominated by two things we partly control: ~100 ms camera-driver + DDS path (mostly outside our control because the lab console owns the camera) and ~40 ms median / ~130 ms p90 of pure timer-sampling wait in the tracker (10 Hz) and follower (20 Hz). Making tracker and follower event-driven is the single best benefit/effort fix (≈ −40 ms median, ≈ −100 ms p90, hours of work); timestamp-based prediction then makes the remaining ~150 ms nearly harmless for walking/jogging targets. A justified target is **≤150 ms median / ≤200 ms p90 capture→command now**, with **≈100 ms median** as a stretch goal that needs camera-side changes (30 fps, small frame queue) negotiated with the lab-console owner.

### Cited Findings
- A D435 RGB stream on a Jetson Xavier NX via the ROS 1 wrapper at 15 fps measured subscriber-side latency of ≈121 ms (720p raw) / ≈131 ms (720p compressed), ≈193 ms (1080p raw) / ≈183 ms (1080p compressed), with spikes to ≈466 ms [Jetson][forum][unverified: page returned 403, numbers from search snippet] — [RealSense support forum](https://support.realsenseai.com/hc/en-us/community/posts/51497365301011/comments/51498536570259)
- Isaac ROS DNN detection graphs on AGX Orin: DetectNet 544p 15 ms latency @30 Hz; RT-DETR 720p 13 ms @30 Hz; Rectify node 1080p 0.28 ms [Jetson][vendor] — [Isaac ROS Performance Summary](https://nvidia-isaac-ros.github.io/performance/index.html)
- FlyPose (2026, onboard UAV, Jetson AGX Orin): ≈20 ms from frame acquisition to pose output (≈13 ms detection + 6.5 ms pose + 0.5 ms preprocessing), plus ≈300 ms camera-dependent delay at stream startup only [Jetson] — [FlyPose arXiv 2601.05747](https://arxiv.org/pdf/2601.05747)
- Average unobstructed walking speed ≈1.3 m/s (range 0.8–1.6 m/s) — [PEDRA review, arXiv 2510.20182](https://arxiv.org/pdf/2510.20182); young adults ≈1.55 m/s at crosswalks (n=2,937) — [J. Traffic & Transp. Eng. 2021](https://doaj.org/article/1f7f3986f69a483ead503194d1b46231); walk→run transition at 1.4 m/s — [experimental pedestrian study](https://ouci.dntb.gov.ua/works/4L6r8Z69)
- ArduCopter GUID_TIMEOUT default 3 s for velocity/accel/attitude targets; on timeout the vehicle slows to a stop (velocity/accel) or holds level hover (attitude) — [ArduPilot Copter Guided Mode docs](https://ardupilot.org/copter/docs/ac2_guidedmode.html)
- An unverified secondary summary of a 2026 person-following paper reports "sub-300 ms correction latency" for a FollowMe module and "under 150 ms end-to-end" perception-control, with offboard inference [unverified] — [emergentmind summary of arXiv 2607.02298](https://www.emergentmind.com/papers/2607.02298)

### Inferences
**Latency-to-error arithmetic (first principles, stand-off d = 5 m).** Lateral displacement during latency τ is v·τ; bearing error θ = atan(v·τ/d); uncompensated range error for radial motion = v_r·τ.

| target speed v | τ = 100 ms | τ = 150 ms | τ = 190 ms (our median) | τ = 280 ms (our p90) |
|---|---|---|---|---|
| 1.3 m/s (walk) | 0.13 m / 1.5° | 0.20 m / 2.2° | 0.25 m / 2.8° | 0.36 m / 4.2° |
| 3 m/s (jog) | 0.30 m / 3.4° | 0.45 m / 5.1° | 0.57 m / 6.5° | 0.84 m / 9.5° |
| 5 m/s (run/bike) | 0.50 m / 5.7° | 0.75 m / 8.5° | 0.95 m / 10.8° | 1.40 m / 15.6° |

- Even the worst case (15.6°) is well inside the D435 colour half-FOV (~34.5°, from Intel's ~69° HFOV spec — not re-verified in this session), so latency at our scale threatens *loop stability and smoothness*, not target loss from the image, except when combined with drone yaw/translation and occlusion.
- Control-theory budget: a pure delay τ adds phase lag ω·τ at the outer-loop crossover ω_c. Keeping the delay-induced phase loss ≤ 20–30° needs ω_c·τ ≤ 0.35–0.52 rad. With total effective delay ≈ 0.19 s camera→command (plus MAVLink hop and ArduCopter velocity-loop lag, which add more), ω_c ≲ 1.8–2.7 rad/s (≈0.3–0.45 Hz); at τ = 0.10 s, ω_c ≲ 3.5–5 rad/s. A person-following outer loop rarely needs > ~1–2 rad/s, so ~150–200 ms is acceptable for walking; ≤100 ms gives margin for jogging and aggressive yaw.
- Ego-motion term often dominates: if the drone yaws at 30°/s, 190 ms of latency produces a 5.7° bearing error unless the detection is transformed with the drone pose *at the image timestamp* (TF lookup at header.stamp), not the current pose. This is cheap to fix and should be done regardless.
- After constant-velocity prediction to "now" using header.stamp, residual error scales with acceleration (½·a·τ²): for a = 2 m/s² and τ = 0.19 s, ≈0.036 m, i.e. an order of magnitude below the uncompensated v·τ for walking — so prediction buys more than shaving tens of ms.

**Ranked fixes (benefit vs effort; savings are our estimates from the measured breakdown):**

| # | Fix | Expected saving | Effort | Notes |
|---|---|---|---|---|
| 1 | Event-driven tracker (callback on new range/detection msg) and follower (callback on new track msg); keep a slow watchdog timer only to re-send/zero setpoints and enforce staleness | ≈ −35 to −45 ms median, ≈ −80 to −120 ms p90 (removes uniform 0–100 ms and 0–50 ms sampling waits) | Low (hours) | Measured 38/83 ms and 4/49 ms match uniform-sampling waits of 10 Hz and 20 Hz timers |
| 2 | Latency compensation: stamp everything with camera header.stamp; transform bearing with drone pose at stamp; propagate target with CV/CA Kalman filter to command time | Doesn't cut latency; cuts latency-induced error ~5–10× for walking (see table) | Low–medium | Also predict to *expected actuation time* (add MAVLink + FC lag estimate) |
| 3 | Image subscription QoS: BEST_EFFORT, KEEP_LAST depth 1; detector always processes newest frame; drop frames older than a threshold | 0 ms when keeping up; up to one or more frame periods (67 ms each at 15 Hz) when the GPU is contended | Trivial | Prevents queue build-up during GPU contention spikes |
| 4 | Avoid extra image hops in our graph (don't republish full images between our nodes; publish only detections; if an annotated image is needed, publish at low rate) | Few–tens of ms per avoided ~0.9 MB hop + CPU | Low | Each rclpy image hop = serialize + transport + deserialize ~1 MB |
| 5 | Fast DDS SHM segment ≥ ~1–2 MB on *our* side and `--ipc=host` for our container(s) | Several ms per image hop; removes fragmentation-related stalls | Low | Only helps hops where both ends are ours; Image is unbounded so data-sharing never applies |
| 6 | Ask the lab-console owner (we must not modify it) for: colour 30 fps, small frames queue (1–2), SENSOR_DATA QoS, `--ipc=host` | Potentially −30 to −60 ms (halving the frame-period quantum and buffering) | Low for us, needs coordination | Requires their consent; possible CPU increase on their side |
| 7 | nvpmodel MAXN (CPU 1497.6→2201.6 MHz, GPU 816→1301 MHz) | Detector maybe −30–40%; camera-driver conversion faster | Trivial technically, but system-wide | Shared machine: affects other project, power, thermals — coordinate |
| 8 | Port detector subscriber to C++ (rclcpp composable, GPU preprocessing) | Single-digit ms (Python per-stage compute < 7 ms already) | Medium–high | Worth it only if we later fuse camera driver into the same process |
| 9 | rclpy EventsExecutor | Mostly CPU, small latency | N/A on Humble | Only in Rolling/Kilted (+Jazzy backport) |
| 10 | Isaac ROS / NITROS / PyNITROS | Little for us (camera hop is cross-container from Jazzy; our detector already 8–15 ms) | High | Constraints below |
| 11 | PREEMPT_RT kernel, SCHED_FIFO | ≤ ms-level jitter reduction | High/risky on shared dev kit | Bottlenecks are 10–100 ms scale |

**Justified target:** ≤150 ms median / ≤200 ms p90 capture→proposed command (reachable with fixes 1+3 alone: ≈190−40 ≈150 ms median; p90 ≈280−100 ≈180 ms), plus mandatory timestamp-based compensation. Stretch ≈100 ms median requires the camera side (fix 6) because ~100 ms elapses before our process sees the frame.

### Gaps
- No published end-to-end capture→actuation latency for a Jetson-based *person-following drone in flight* was found; the 150/300 ms figures from arXiv 2607.02298 are unverified.
- No authoritative jogging/running-speed study was retrieved; 3 and 5 m/s in the table are illustrative.
- ArduCopter's guided-mode velocity-loop response time (command→achieved velocity) was not found; it adds to the loop delay beyond "proposed command".

---

## Where does ~100 ms go between D435i exposure and a subscriber receiving the image?

### Takeaway
~100 ms at 15 fps is typical, not anomalous: comparable Jetson + D435 + ROS setups report ~120 ms at 15 fps. At 15 fps every frame-period-sized stage (exposure up to 66 ms, rolling-shutter readout ≈ one frame time, any one buffered frame = 67 ms) is expensive; the RealSense ASIC has no full-frame buffer, so most latency is host-side buffering, YUY2→RGB8 CPU conversion, publish, and DDS transport. The exact split cannot be resolved from published sources and must be measured (LED test + timestamp-domain check).

### Cited Findings
- D435 on Xavier NX, ROS 1 wrapper, 15 fps: colour 1280×720 ≈121 ms raw / ≈131 ms compressed; 1920×1080 ≈193 ms raw / ≈183 ms compressed; spikes to ≈466 ms; `auto_exposure_priority` suggested as a factor [Jetson][forum][unverified, 403] — [RealSense support forum](https://support.realsenseai.com/hc/en-us/community/posts/51497365301011/comments/51498536570259)
- Intel guidance (per a support thread citing the High-Speed Capture white paper §4.5): depth latency "should be close to the frame time (1/FPS)"; staff point to `rs-data-collect` for low-level timing [forum][unverified snippet] — [D455 camera-side latency thread](https://support.realsenseai.com/hc/en-us/community/posts/51102543951123/comments/51110167622931)
- D455 infrared stream measured with rs-latency-tool: mean ≈35 ms at 90 fps [forum; different camera/stream] — [RealSense "Depth Camera Latency"](https://support.realsenseai.com/hc/en-us/community/posts/28370679789587-Depth-Camera-Latency)
- rs-latency-tool estimates visual latency with computer vision and gives readable results for D400 colour and IR — [rs-latency-tool docs](https://dev.intelrealsense.com/docs/rs-latency-tool); the wrapper's latency tool computes `now - frame.timestamp` per frame and needs `BUILD_TOOLS=ON` — [realsense-ros README](https://cdn.jsdelivr.net/gh/realsenseai/realsense-ros@ros2-master/README.md)
- "The RealSense ASIC does not have an internal full-frame buffer, so most latency in the system will come from system level buffering"; queue capacity trades latency vs FPS; recommended capacity 1 for depth-only, 2 for depth+colour; pipeline queue fixed at 1 so `wait_for_frames()` returns the most recent frameset — [librealsense Frame Buffering Management wiki](https://github.com/IntelRealSense/librealsense/wiki/Frame-Buffering-Management-in-RealSense-SDK-2.0)
- Default frame queue circulates 16 frames per enabled stream type; RealSense staff: larger queue adds latency but reduces drops — [RealSense support: FRAMES_QUEUE_SIZE](https://support.realsenseai.com/hc/en-us/community/posts/16475977062163/comments/16544787519635)
- D400 RGB hardware produces YUY2; RGB8/BGR8 are produced by SDK conversion — [RealSense support thread](https://support.realsenseai.com/hc/en-us/community/posts/1500001169042/comments/1500001077302); librealsense has CPU (AVX) code paths `unpack_yuy2_avx_rgb8` for YUY2→RGB8 (on ARM these SIMD paths don't apply) — [librealsense color-formats-converter source](https://docs.ros.org/en/api/librealsense2/html/color-formats-converter_8cpp_source.html)
- The D435 RGB sensor is rolling shutter and sits on a separate vision unit from the IR cameras; D435i RGB reported lagging one frame behind depth at 15 fps [forum] — [RealSense support thread](https://support.realsenseai.com/hc/en-us/community/posts/1500000073701/comments/360013850314)
- realsense-ros: "Images processing takes time. Therefor there is a time gap between the moment the image arrives at the wrapper" and publishing; "the timestamp in each message's header reflects the time of it's origin"; zero-copy only if a subscriber is loaded in the same process (`use_intra_process_comms`); per-stream QoS default SYSTEM_DEFAULT, SENSOR_DATA available — [realsense-ros README](https://cdn.jsdelivr.net/gh/realsenseai/realsense-ros@ros2-master/README.md)
- Linux backends: native kernel (V4L2/UVC + HID/IIO, needs kernel patching) vs RSUSB (user-space UVC/HID implementation, no kernel patch) — [librealsense Jetson install docs](https://docs.ros.org/en/jazzy/p/librealsense2/doc/installation_jetson.html)
- NVIDIA's Isaac ROS RealSense setup builds librealsense with `--force_rsusb` (current pairing: FW 5.16.0.1, librealsense v2.56.3, realsense-ros r/4.56.3) so the camera works without modifying the JetPack kernel — [Isaac ROS RealSense Setup](https://nvidia-isaac-ros.github.io/getting_started/sensors/realsense_setup.html)
- Known Jetson issue: enabling the pointcloud filter drops frame rate / loses colour on Jetson — [realsense-ros issue #2250](https://github.com/IntelRealSense/realsense-ros/issues/2250)

### Inferences
- Plausible budget for ~100 ms at 15 fps (to be verified): mid-exposure→end of readout ≈ 20–60 ms (exposure up to 66 ms under auto-exposure indoors + rolling-shutter readout); USB transfer of a 614 KB YUY2 frame ≈ a few ms on USB 3 (≈15–20 ms if the camera enumerated on USB 2); librealsense RSUSB user-space handling + queueing ≈ 0–67 ms (one queued frame = one frame period); YUY2→RGB8 conversion on a 1.5 GHz ARM core without AVX ≈ a few ms; wrapper publish + Fast DDS serialization of 921,600 B + cross-container UDP (likely, since SHM needs `--ipc=host`) + rclpy deserialization ≈ 5–20 ms.
- The 94%-of-a-core camera driver at CPU-capped 1.5 GHz is a red flag: if the driver thread saturates, frames queue in librealsense (default 16-frame queue), adding whole 67 ms frame periods. Spikes in our p90 may originate there.
- The "~100 ms" figure depends on which clock stamps the image. With `global_time_enabled` (hardware timestamps mapped to host time) the stamp reflects camera-side time; with system-time stamping it reflects host arrival, hiding the camera-side part. Our measurement should be cross-checked with an LED test before trusting the split.
- Things the lab-console owner could change (we must not): 30 fps colour (halves exposure cap and per-frame quanta), smaller frames queue, publishing YUYV/raw and converting downstream, SENSOR_DATA (best-effort) QoS, `--ipc=host`, check USB 3 enumeration, disable unused streams (depth/IMU/pointcloud) if not needed.

### Gaps
- No published RSUSB-vs-V4L2 latency comparison on Jetson Orin was found.
- No published D435 *colour* rs-latency-tool number in ms was found; the Xavier NX ROS figures are end-to-end and from a forum page that could not be fetched directly.
- Exact semantics of D435 colour `frame_timestamp` vs `sensor_timestamp` (start of exposure vs mid-exposure vs start of USB transfer) were not verified in this session.
- realsense-ros 4.x default for `frames_queue_size` / `global_time_enabled` was not confirmed from the README (not mentioned there).

---

## DDS/ROS 2 transport costs for 640x480 RGB images between containers on Jetson

### Takeaway
A 640×480 RGB8 image is 921,600 B — larger than Fast DDS's default 0.5 MB SHM segment, and `sensor_msgs/Image` is an unbounded type so Fast DDS data-sharing (the "zero-copy-ish" path) never applies. Cross-container SHM requires `--ipc=host` as well as host networking, so our Jazzy→Humble image hop very likely runs over UDP loopback with ~15 fragments per frame. Jazzy↔Humble interop is explicitly unsupported (wire-format changes since Iron) and has a reported memory-blowup bug. Best wins on our side: avoid extra image hops, best-effort depth-1 subscriptions, and a properly sized SHM segment for hops between our own nodes.

### Cited Findings
- Fast DDS data-sharing requires a **bounded** TopicDataType, non-keyed topic, same host/shared memory, preallocated writer memory, no security; under AUTO it is used "Only if the TopicDataType is bounded"; data-sharing "does not prevent data copies between the application and the DataReader and DataWriter" (that requires zero-copy loans) — [Fast DDS data-sharing docs](https://fast-dds.docs.eprosima.com/en/latest/fastdds/transport/datasharing.html)
- Fast DDS loaned messages / data-sharing apply primarily to plain/fixed-size types and need loan/return APIs — [Sensor-in-Memory paper, arXiv 2510.11448](https://arxiv.org/html/2510.11448v1)
- Jazzy publisher → Iron subscriber, 1080p raw Image (4.15 MB), both containers `net: host` + `ipc: host`: default SHM segment (0.5 MB) gave ≈5.5 fps (23 MB/s) vs UDP ≈16 fps (63 MB/s); raising SHM `segment_size` to 4,198,400 B gave ≈25 fps; `/dev/shm` 16→32 GB 22→25 fps; Fast DDS data sharing is on by default in Iron+, manual on Humble; loaned messages are C++-only [forum, Jazzy↔Iron cross-distro] — [ROS Discourse SHM vs UDP thread](https://discourse.openrobotics.org/t/shared-memory-transport-in-fastdds-for-image-publisher-has-lower-frame-rate-than-udp-transport/39874)
- Fast DDS in Docker: `--ipc=host` is needed for SHM; `--network=host` makes participants look like the same host; without IPC sharing, containers are seen as same-host but cannot use SHM — [Fast DDS SHM in Docker docs](https://eprosima-Fast-RTPS.readthedocs.io/en/latest/docker/shm_docker.html)
- Cross-distro: Iron introduced type-description distribution which "required changes to the way messages are serialised"; GID storage changed to 16 bytes; Fast DDS jumped 2.6.x (Humble) → 2.14.x (Jazzy); a Humble subscriber receiving from Jazzy/Rolling publishers was reported to "use up all memory"; Open Robotics: "NOT MIX NODES BETWEEN ROS DISTROS", "zero tests or guarantees"; ROS 2 does not officially support cross-distro or cross-vendor communication — [ROS Discourse: Incompatibility between distributions](https://discourse.openrobotics.org/t/incompatability-between-distributions/43747)
- Kronauer et al. (2021, desktop): ROS 2 adds up to ~50% latency overhead vs raw DDS; RELIABLE vs BEST_EFFORT adds up to ~15%; end-to-end latency depends strongly on the DDS implementation and rises roughly linearly with node count [desktop] — [Kronauer et al., arXiv 2101.02074](https://arxiv.org/abs/2101.02074)
- Sensor-in-Memory (2025, Jetson Orin Nano): authors' own SHM transport reduces transport latency up to 98% vs Fast DDS SHM and Zenoh, mean ≈95% lower, p95/p99 ≈96% lower [Jetson][authors' claim] — [arXiv 2510.11448](https://arxiv.org/html/2510.11448v1)
- A ROS Discourse benchmark (Fast DDS vs memfd backend for `sensor_msgs/Image`) reports a significant latency increase around 1 MiB for ordinary Fast DDS message passing [forum][unverified snippet] — [ROS Discourse rosidl_buffer thread](https://discourse.openrobotics.org/t/has-a-cpu-shared-memory-backend-for-rosidl-buffer-been-explored/57240/7)
- Apex.AI performance_test comparison: Fast DDS data-sharing beat Cyclone+iceoryx especially at large sizes; Cyclone+iceoryx had "severe issues with data rates over 1,000 messages per second" and RouDi crashes [desktop, distro not stated] — [ROS Discourse zero-copy comparison](https://discourse.openrobotics.org/t/zero-copy-dds-performance-comparison-for-rmw-providers-in-ros-2/22696)
- Stereolabs warns that without tuning, large image/point-cloud messages may fail with Fast DDS and recommends Cyclone DDS as most tested [vendor] — [Stereolabs DDS and network tuning](https://www.stereolabs.com/docs/ros2/dds_and_network_tuning)
- realsense-ros supports zero-copy only when the subscriber is loaded in the same process; image_transport compression is disabled with intra-process — [realsense-ros README](https://cdn.jsdelivr.net/gh/realsenseai/realsense-ros@ros2-master/README.md)
- Compressed transport on Xavier NX at 720p was *slower* (≈131 ms) than raw (≈121 ms); at 1080p slightly faster (≈183 vs ≈193 ms) [Jetson][forum][unverified] — [RealSense support forum](https://support.realsenseai.com/hc/en-us/community/posts/51497365301011/comments/51498536570259)

### Inferences
- Our "default Fast DDS dropped ~1 MB images" observation is consistent with the 0.5 MB default SHM segment / default history limits; the custom XML profile is the right fix. Make sure `segment_size` ≥ (message size + overhead) × (history depth + 1) and that our container runs with `--ipc=host` *if* the lab console also does — otherwise SHM silently falls back to UDP for that hop.
- Whether Fast DDS 2.6 (Humble) and 2.14 (Jazzy) can even use SHM between each other is unknown; assume UDP for the console→us hop. We cannot change the publisher; a relay node would add a hop, so don't add one.
- Cyclone DDS for *our* nodes would make the console→us hop cross-vendor *and* cross-distro — doubly unsupported. Not recommended.
- Intra-process composition gives true zero-copy only in C++ with unique_ptr publishing; rclpy cannot benefit. Composition of the camera driver with our detector is impossible here because the driver lives in the lab console.
- Use BEST_EFFORT + KEEP_LAST(1) on the image subscription (compatible with a RELIABLE publisher) to avoid head-of-line blocking and stale-frame queues; keep RELIABLE for small, low-rate command/track topics if needed.
- Compression (JPEG) costs CPU on both ends and helped only at 1080p in the forum report; at 640×480 on a loaded 1.5 GHz CPU it is unlikely to help latency.

### Gaps
- No Jetson-specific Fast DDS vs Cyclone DDS latency benchmark for ~1 MB images under Humble was found.
- No source confirms whether Humble↔Jazzy Fast DDS SHM interoperates; no source quantifies cross-distro latency penalties.
- Numeric latency results from the Apex.AI zero-copy comparison were embedded as images and not extractable.

---

## rclpy performance: executors, timers, GIL, large-message conversion, and when to move to C++

### Takeaway
rclpy's main costs are CPU and large-message conversion, not small-message latency; our Python per-stage compute is < 7 ms, so executor choice is not our bottleneck — our timers are. The rclpy EventsExecutor (up to ~10× lower CPU) exists only in Rolling/Kilted with a Jazzy backport, not Humble. Historic 30–100× rclpy slowness for large messages was a conversion bug since fixed. Moving to C++ pays off mainly when it enables same-process zero-copy with the image producer, which we cannot do.

### Cited Findings
- rclpy EventsExecutor: "as little as a tenth" of the CPU of SingleThreadedExecutor for some workloads; drop-in `rclpy.experimental.EventsExecutor`; single-threaded, ignores callback groups (all callbacks mutually exclusive); may be inefficient with many timers in one process; in Rolling, expected in Kilted, Jazzy backport (rclpy PR #1435) in progress at announcement; Humble not mentioned — [ROS Discourse: Faster rclpy executor now in Rolling](https://discourse.openrobotics.org/t/faster-rclpy-executor-now-in-rolling/42852); a Jazzy API doc page for it exists — [rclpy.experimental.events_executor (Jazzy docs)](https://docs.ros.org/en/jazzy/p/rclpy/rclpy.experimental.events_executor.html)
- The rclpy events executor is a pybind layer over ~1,500 lines of its own C++ sharing no code with rclcpp — [ROS Discourse rcl_executors proposal](https://discourse.openrobotics.org/t/proposal-rcl-executors-a-unified-canonical-reference-executor-package-for-all-client-libraries/57057)
- rclcpp EventsExecutor (iRobot ros2-performance, 10-node system): ~75% lower CPU and latency vs SingleThreadedExecutor, ~50% vs StaticSingleThreadedExecutor [desktop/embedded, rclcpp] — [irobot-ros/events-executor README](https://github.com/irobot-ros/events-executor)
- rclcpp EventsExecutor vs cm_executors EventsCBGExecutor: mean pub/sub latencies "extremely similar", large differences in max latency (2025) — [ROS Discourse executor benchmark](https://discourse.openrobotics.org/t/ros2-state-of-the-events-executors-benchmark-comparison-between-rclcpp-eventsexecutor-and-cm-executors-eventscbgexecutor/50337)
- iRobot's benchmark suite is rclcpp-only; maintainers acknowledge "gaps in our benchmarks for rclpy" — [ROS Discourse iRobot benchmarking suite](https://discourse.openrobotics.org/t/irobots-ros-benchmarking-suite-now-available/51921)
- 2021 (Foxy): publishing a 10 MB PointCloud2 took 2.8 ms in rclcpp vs 92 ms in rclpy (30–100× slower), attributed to Python message conversion; reported fixable after ros2/rosidl_python#129 was merged [desktop] — [ROS Answers: rclpy 30x–100x slower](https://answers.ros.org/question/375827/ros2-performance-rclpy-is-30x-100x-slower-than-rclcpp); [karl-schulz/ros2_latency](https://github.com/karl-schulz/ros2_latency)
- Older report: Python PointCloud2 subscriber ran at 0.4 Hz vs 4 Hz in C++ [old, pre-fix] — [ROS Discourse Image/PointCloud2 Python](https://discourse.openrobotics.org/t/image-and-pointcloud2-performance-issue-on-ros2-python/5391)
- rclpy has no callback tracepoints in ros2_tracing (only rclcpp is instrumented; for Python only message latencies can be analysed) [2022 issue; may be outdated] — [ros2_tracing issue #14](https://github.com/ros2/ros2_tracing/issues/14)

### Inferences
- Timer sampling math: a timer at period T sampling asynchronously arriving data adds a wait ~U(0, T): mean T/2, p90 0.9T. For 10 Hz → mean 50 ms, p90 90 ms (we measure 38/83 ms); for 20 Hz → mean 25 ms, p90 45 ms (we measure 4/49 ms; the low median suggests partial phase alignment). This is the dominant controllable latency in our graph.
- GIL: with a MultiThreadedExecutor in rclpy, Python callbacks still serialize on the GIL; a long detector callback (GPU sync, numpy) in the same process as the tracker delays tracker callbacks. Keep the detector in its own process (as now) and avoid sharing an executor between heavy and latency-critical callbacks.
- Image conversion in Humble rclpy: `msg.data` → `np.frombuffer(msg.data, np.uint8).reshape(h, w, 3)` avoids per-element Python work; avoid `cv_bridge` paths that copy twice; avoid `list(msg.data)`.
- Move to C++ only if (a) we can co-locate with the image producer (not possible) or (b) Python GC/GIL jitter shows up in p99 under ros2_tracing. Expected median gain is single-digit ms.
- Our nodes on Humble cannot use the rclpy EventsExecutor without backporting; the benefit would be CPU (we use ~2.5 cores), not latency.

### Gaps
- No 2023–2026 microbenchmark quantifying rclpy vs rclcpp small-message latency on Jetson was found.
- Exact Humble behaviour of `sensor_msgs/Image.data` type in rclpy (array.array vs bytes) and its conversion cost was not verified in this session.
- No source on rclpy timer jitter magnitude under CPU load on Jetson.

---

## Event-driven vs timer-driven pipeline; latency effects on following stability; compensation by prediction

### Takeaway
Switching tracker and follower to data-triggered callbacks removes ≈40 ms median and ≈100 ms p90 of pure waiting with no new risk, provided a watchdog timer still handles staleness and MAVLink keep-alive. Literature agrees that unmodelled vision delay degrades UAV tracking and can destabilize it, and that predictive compensation (Smith predictor, delayed Kalman filter, learned predictors like PVT++) recovers most of the lost performance.

### Cited Findings
- Vision feedback adds delays/dynamics; if not modelled, "it immensely affects trajectory tracking performance and can cause instability in worst case"; delay-free models lead to the trivial "infinite gain" tuning solution; with a delay-aware model they achieved 5.01 cm RMSE on a lemniscate at 2.09 m/s peak with VO navigation — [Humais et al. 2022, arXiv 2209.01933](https://arxiv.org/abs/2209.01933)
- PVT++ (ICCV 2023): latency-aware predictive tracker for UAVs; up to 60% improvement over the offline tracker in the online (latency-aware) setting; on a real UAV with Jetson AGX Xavier, converted a non-real-time tracker into a predictive tracker with CLE < 20 px [Jetson Xavier] — [PVT++, arXiv 2211.11629](https://arxiv.org/abs/2211.11629)
- Smith-predictor dead-time compensation used for vision-based gimbal tracking on small UAVs; delay sources: communication lag, onboard processing, gimbal mechanics — [NPS thesis](https://calhoun.nps.edu/entities/publication/39df23f5-f2a0-4084-bf3f-066af2eeb84a/full)
- TPC-Tracker (2026) argues latency "not only degrades the accuracy of visual tracking … but also impairs the reliability of UAV physical tracking control systems" and compensates by fusing visual features with motion memory — [Remote Sensing 18(2):328](https://www.mdpi.com/2072-4292/18/2/328)
- ArduCopter guided velocity targets time out after GUID_TIMEOUT (default 3 s) → vehicle slows to stop — [ArduPilot Guided Mode](https://ardupilot.org/copter/docs/ac2_guidedmode.html)

### Inferences
- Recommended structure: detector callback (on image) → range callback (on detections, using latest LiDAR cloud with stamp check) → tracker update callback (on range result) → follower callback (on tracker output) → publish setpoint. Add a 10–20 Hz watchdog that (a) re-publishes the last setpoint with time-decay or zero velocity when the track is stale (> e.g. 300–500 ms), and (b) keeps the FC above its timeout. This mirrors how ArduCopter itself treats stale velocity commands.
- Keep the Kalman filter's *predict* step time-stamped: predict from last update time to the measurement's header.stamp, update, then predict to command time (now + expected actuation delay). Use the drone pose at header.stamp (TF/odometry buffer) to put the measured bearing/range into the world frame before the update.
- Expected new budget after event-driven change: ≈100 (camera/DDS) + 15 (detector) + 13 (range) + ~5 (tracker) + ~5 (follower) ≈ 140–150 ms median; p90 limited by camera/DDS and GPU-contention spikes rather than timers.
- If the follower must output at a fixed rate for the FC (e.g., 10–20 Hz), let it run on a timer but have it *extrapolate the track to the send time* rather than reuse a stale estimate — the timer wait then costs nothing in error terms.

### Gaps
- No paper giving a quantitative maximum tolerable delay for person-following specifically was found; the bounds in the synthesis section are first-principles.
- Quantitative delay values studied by Humais et al. were not extracted.

---

## NVIDIA Isaac ROS (NITROS, image_proc, DNN inference, RealSense) on Jetson with Humble

### Takeaway
Isaac ROS 3.2 (Update 1+) is the Humble/JetPack 6.1–6.2 line; NITROS gains require C++ NITROS-aware nodes and degrade to CPU copies at any non-NITROS (e.g. Python) boundary. PyNITROS lets Python access GPU image pointers but needs `ptrace_scope=0` (a security change on a shared machine). Because our camera comes from a separate Jazzy container and our detector is already 8–15 ms, Isaac ROS offers low benefit for high effort.

### Cited Findings
- Isaac ROS 3.2 Update 1 added JetPack 6.2 support; original 3.2 targeted JetPack 6.1 / Ubuntu 22.04 / CUDA 12.6 — [Isaac ROS Release Notes](https://nvidia-isaac-ros.github.io/releases/index.html); one forum post states Isaac ROS 3.1 only supported up to JetPack 6.0 — [Isaac ROS RealSense setup / forum results](https://nvidia-isaac-ros.github.io/getting_started/sensors/realsense_setup.html)
- NITROS requires Humble's type adaptation and type negotiation — [Isaac ROS NITROS Bridge docs](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nitros_bridge/index.html)
- NVIDIA blog: NITROS "maintains compatibility with non-NITROS nodes", but outputs consumed by non-NITROS nodes are converted to standard messages with "CPU memory copies"; "Managed NITROS can only be integrated with CPP ROS 2 nodes"; Managed NITROS works only with NitrosTensorList; the only quantitative claim is NITROS bridge up to 2.5× faster than ROS 1 bridge for 1080p, and the bridge "doesn't support NVIDIA Jetson platforms yet" (at time of writing) [vendor] — [NVIDIA blog: Boosting custom ROS graphs](https://developer.nvidia.com/blog/boosting-custom-ros-graphs-using-nvidia-isaac-transport-for-ros/)
- PyNITROS: PyNitrosPublisher/Subscriber for NitrosBridgeImage and NitrosBridgeTensorList; subscriber callback gets a PyNitrosView with GPU pointer + metadata; optional raw-ROS fallback; requires PTRACE_ATTACH permission (suggest `ptrace_scope=0`) — [isaac_ros_pynitros docs](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nitros/isaac_ros_pynitros/index.html)
- AGX Orin benchmarks (release-5.0 configs): DetectNet 544p 73.5 fps / 15 ms; RT-DETR 720p 87.3 fps / 13 ms; DNN Image Encoder 1200p 4.5 ms; Rectify 1080p 0.28 ms; no YOLOv8 row; power mode not stated on the page [Jetson][vendor] — [Isaac ROS Performance Summary](https://nvidia-isaac-ros.github.io/performance/index.html)
- Isaac ROS RealSense uses librealsense built with RSUSB (`--force_rsusb`) — [Isaac ROS RealSense Setup](https://nvidia-isaac-ros.github.io/getting_started/sensors/realsense_setup.html)

### Inferences
- The camera→detector hop crosses a container, a ROS distro, and a DDS version boundary we don't own; NITROS cannot accelerate it. NITROS would only help if a NITROS-enabled camera driver and detector shared a process in our container — impossible without the lab console's camera.
- Isaac ROS DNN detection latency (13–15 ms) is in the same range as our TensorRT detector (7.9–14.5 ms), so no detector-latency win is expected.
- PyNITROS' `ptrace_scope=0` requirement is a system-wide security relaxation — not appropriate on a shared Jetson without admin agreement.

### Gaps
- No measured end-to-end camera→detection latency for an Isaac ROS YOLOv8 graph on AGX Orin was found.
- Isaac ROS's current (4.x) JetPack/ROS-distro support for Orin (Jazzy roadmap) was not verified.

---

## Jetson Orin tuning: power modes, clocks, isolation, RT, GPU contention, thermal

### Takeaway
This dev kit is in 50 W mode (12 cores @ ≤1497.6 MHz, GPU ≤816 MHz); MAXN would raise CPU to 2201.6 MHz (+47%) and GPU to 1301 MHz (+59%), but it is a system-wide change on a shared box. Across processes the Orin GPU is time-sliced with no user-space priority control, so the vLLM server's load directly stretches our detector (7.9 → 14.5 ms); within our process only, CUDA stream priority helps. PREEMPT_RT is available for JetPack 6 but has reported boot problems on AGX Orin and addresses µs–ms jitter, not our 10–100 ms bottlenecks.

### Cited Findings
- Jetson Linux r36.4 power modes, AGX Orin 64GB-class: MAXN = 12 CPU @ 2201.6 MHz, GPU 1301 MHz, EMC 3200 MHz; 50W (ID 3) = 12 CPU @ 1497.6 MHz, GPU 816 MHz, EMC 3200 MHz; 30W = 8 CPU @ 1728 MHz, GPU 612 MHz; 15W = 4 CPU @ 1113.6 MHz, GPU 408 MHz, EMC 2133 MHz. AGX Orin 32GB module: MAXN = 8 CPU @ 2188.8 MHz, GPU 930.75 MHz; 40W = 8 CPU @ 1497.6 MHz, GPU 816 MHz — [Jetson Linux r36.4 Platform Power and Performance](https://docs.nvidia.com/jetson/archives/r36.4/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html)
- Same page: MAXN is "an unconstrained power mode"; "hardware throttling is engaged when the total module power exceeds the TDP budget" (60 W for 64GB, 40 W for 32GB); instantaneous CPU_CV_GPU_SOC limits 65 W / 45 W trigger 50% CPU+GPU throttling; software thermal throttling at 99.0 °C, hardware at 103.0 °C — [Jetson Linux r36.4 Power and Performance](https://docs.nvidia.com/jetson/archives/r36.4/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html)
- Local query on this Jetson: `nvpmodel -q` → MODE_50W; CPUs 0–11 online; model "NVIDIA Jetson AGX Orin Developer Kit"; L4T R36.4.7 (run 2026-11-08, read-only)
- On Jetson, GPU contexts from different processes are time-sliced; TSG driver priority gives larger slices, but "there is no interface provided to configure the time slice length and TSG priority settings from the user space"; CUDA stream priority only takes effect within a process boundary; GPU segments are non-preemptive → blocking/priority inversion — [GCAPS, arXiv 2406.05221](https://arxiv.org/html/2406.05221v1)
- Time-slicing avoids concurrent-kernel resource contention but only one application executes per slice (workstation GPU study) [desktop] — [Gilman et al., Performance 2021](https://www.performance2021.deib.polimi.it/www.performance2021.deib.polimi.it/wp-content/uploads/2021/10/perf2021-Guinevere-Gilman.pdf)
- An Orin Nano TensorRT study reported that with ≥4 concurrent processes, time-sharing leads to preemption and increased blocking time, and that higher utilization does not always improve throughput due to issue stalls [Jetson][attribution from search results, likely] — [Muzzini et al., CAPITAL workshop 2024](https://irit.fr/TRACES/site/wp-content/uploads/2024/07/Muzzini_CAPITAL_WS-1.pdf)
- JetPack kernel uses voluntary preemption; NVIDIA distributes a PREEMPT_RT kernel for Jetson Linux (see Jetson Linux "Real-Time Kernel" page) — [Holoscan: Optimizing JetPack](https://docs.nvidia.com/holoscan/sdk-user-guide/4-4-latest/setup/additional-setup/optimizing-jet-pack.md); Isaac ROS PREEMPT_RT setup guide — [Isaac ROS PREEMPT_RT Kernel for Jetson](https://nvidia-isaac-ros.github.io/getting_started/hardware_setup/compute/preempt_setup.html)
- JetPack 6.2 RT packages are the `nvidia-l4t-*-rt-kernel` family — [NVIDIA forum, Orin NX JP 6.2](https://forums.developer.nvidia.com/t/testing-the-rt-kernel-and-troubleshooting-rt-kernel-package-dependencies-on-orin-nx-8gb-jetpack-6-2-l4t-36-4/333802); an AGX Orin dev kit on JP 6.2 froze at boot after installing PREEMPT_RT on an NVMe setup — [NVIDIA forum](https://forums.developer.nvidia.com/t/boot-freezing-when-installing-preemptrt-on-nvme-setup-with-agx-orin-dev-kit-jetpack-6-2/323869/1)

### Inferences
- Our measured detector slowdown (7.9 → 14.5 ms, ×1.8) is consistent with cross-process GPU time-slicing against vLLM; we cannot prioritize our context from user space. Mitigations that stay within our own processes: smaller/INT8/FP16 engine, fewer kernel launches (CUDA graphs), batch=1 static shapes, pinned memory, avoid unnecessary GPU syncs; possibly offload the detector to one of the 2 DLA cores (DLA is a separate engine not used by vLLM) — DLA support for our YOLO layers is unverified.
- MAXN would speed every CPU-bound stage including the console's YUY2→RGB8 conversion and our ~2.5 cores of Python, but changes power/thermal behaviour for everyone; also, under MAXN the 60 W TDP throttling can engage. Treat as a coordinated, measured experiment, not a unilateral fix.
- CPU affinity/priority for our own processes (taskset to cores not used by vLLM/console; `chrt -f` for detector/tracker/follower) is within our control and cheap, but gains are only meaningful if p90 spikes are caused by CPU scheduling (check with ros2_tracing/`perf sched`). Note real-time priorities need CAP_SYS_NICE in the container.
- Memory-bandwidth contention from the LLM server (EMC 3200 MHz shared) can slow both CPU and GPU stages; there is no per-process bandwidth QoS knob in the cited docs.

### Gaps
- No source quantified GPU-latency inflation for a TensorRT detector co-running with an LLM server on AGX Orin.
- What `jetson_clocks` does on r36.4 was not extracted (the section was truncated).
- No source on CUDA context priority / TensorRT context priority across processes on Jetson beyond the GCAPS statement.

---

## Flight-controller side: MAVROS/MAVLink latency, rates, guided timeouts, time sync

### Takeaway
MAVLink/MAVROS is meant for high-level setpoints at "tens of Hz at most"; send velocity setpoints at a steady 10–20 Hz (forum advice is 5–10 Hz minimum), keep well inside GUID_TIMEOUT (3 s), and configure MAVROS timesync (TIMESYNC 10 Hz, BRD_RTC_TYPES=2) so FC and companion clocks align for latency accounting. No published measured MAVROS setpoint latency for ArduCopter was found; the serial hop itself is ~1 ms at 921,600 baud, so FC-side dynamics dominate.

### Cited Findings
- GUID_TIMEOUT: default 3 s; applies to attitude/velocity/acceleration control; on expiry velocity/accel control "slow[s] to a stop", attitude control holds level hover; GUID_OPTIONS bit 4 (16) disables XY position error correction and bit 5 (32) velocity error correction (useful when an external controller closes those loops); bit 6 (64) S-curve planning "cannot be updated quickly" — [ArduPilot Copter Guided Mode](https://ardupilot.org/copter/docs/ac2_guidedmode.html)
- The 3 s velocity timeout dates from ArduCopter 3.3-rc9 to prevent fly-aways on lost links; resend the same packet to keep moving — [Stack Overflow (archived)](https://kiwix.lema.org/stackoverflow.com_en_all_2023-11/questions/32401501/dronekit-set-position-target-local-ned-encode); a user reported no timeout with 5 s spacing (older firmware, unresolved) — [ArduPilot forum](https://discuss.ardupilot.org/t/set-position-target-local-ned-does-not-time-out-when-sending-velocity/64187)
- Rate advice for MAVROS velocity setpoints on ArduCopter 4.0.5: "anything between 5 and 10Hz should be fine"; guided mode improved substantially in 4.1.3 [forum] — [ArduPilot forum: send rate](https://discuss.ardupilot.org/t/send-rate-for-sending-cmd-vel-or-set-position-target-local-ned/80334)
- ArduPilot dev (Feb 2026): MAVLink is for high-level commands at roughly tens of Hz at most; for tighter control use the native ROS 2 DDS interface (avoids MAVROS overhead) or onboard Lua — [ArduPilot forum, Feb 2026](https://discuss.ardupilot.org/t/accurate-timely-control-of-arducopter-by-a-companion-computer/142316)
- MAVROS timesync with ArduPilot: `timesync_rate: 10.0`, `system_time_rate: 1.0`, `timesync_mode: MAVLINK`, `BRD_RTC_TYPES = 2`; MAVROS ignores TIMESYNC if round-trip > 10 ms (raise SCHED_LOOP_RATE if "RTT too high") — [ArduPilot ROS timesync docs](https://ardupilot.org/dev/docs/ros-timesync.html); a SITL user saw "RTT too high for timesync" at 20.48 ms — [ArduPilot forum](https://discuss.ardupilot.org/t/rtt-too-high-for-timesync-with-sitl-mavros/38224)
- Velocity-only type_mask example 0b0000111111000111 for SET_POSITION_TARGET_LOCAL_NED — [DroneKit guided demo](https://dronekit-python.readthedocs.io/en/latest/examples/guided-set-speed-yaw-demo.html)
- A 2023 Sensors paper measured MAVROS-MAVLink vs XRCE-DDS latency on an RTOS FC and reports XRCE-DDS advantages (numbers not retrieved) — [Sensors 23(22):9269](https://www.mdpi.com/1424-8220/23/22/9269)

### Inferences
- Serial transport cost: SET_POSITION_TARGET_LOCAL_NED ≈ 53 B payload + ~12 B MAVLink 2 framing ≈ 65 B ≈ 650 bits → ≈0.7 ms at 921,600 baud (≈5.6 ms at 115,200). Choose ≥921,600 baud on the TELEM/USB link.
- Send setpoints at a fixed 10–20 Hz from the follower watchdog, each carrying the *extrapolated* desired velocity; this satisfies the FC timeout and decouples output rate from perception rate.
- Use MAVROS `setpoint_raw/local` (direct SET_POSITION_TARGET_LOCAL_NED with explicit frame + type_mask) to avoid frame ambiguity; consider body-frame velocity (MAV_FRAME_BODY_OFFSET_NED) or yaw-rate fields for following.
- Request telemetry needed for ego-motion compensation (attitude, local position) at ≥ 20–50 Hz via SRx_ or MAVROS `set_message_interval`, and use the FC timestamps (with timesync) to look up pose at image time.
- For future latency accounting, log FC-side receipt of setpoints (dataflash GUID* / PSC logs) against companion send time using timesync.

### Gaps
- No measured companion→ArduCopter setpoint-to-response latency for MAVROS was found.
- ArduCopter 4.5.x DDS (AP_DDS) availability/latency on CubeOrange+ was not verified.
- No authoritative SRx_ rate recommendations for guided-mode following were found.

---

## End-to-end latency measurement methodology and published system figures

### Takeaway
Combine (1) ros2_tracing/LTTng for message-level timing of our nodes (overhead < 6 µs per message; rclpy callbacks are not instrumented, so add our own timestamps), (2) header.stamp-based probes per stage (already done), and (3) an LED/photodiode glass-to-glass test that does not trust any camera timestamp, reported as histograms. Published UAV perception figures (≈20 ms frame→pose on AGX Orin) cover inference only; end-to-end figures for comparable D435 + ROS + Jetson setups are ~120 ms at 15 fps.

### Cited Findings
- ros2_tracing (RA-L 2022): LTTng-based low-overhead instrumentation for ROS 2 — [Bédard et al., arXiv 2201.00393](https://arxiv.org/abs/2201.00393); end-to-end message latency overhead with all ROS 2 instrumentation enabled "below 0.0055 ms" — [Lajoie, Bédard, Beltrame, arXiv 2204.11778](https://arxiv.org/abs/2204.11778)
- Humble tutorial for tracing and analysing — [ROS 2 Humble: ROS2 Tracing Trace and Analyze](https://docs.ros.org/en/humble/Tutorials/Advanced/ROS2-Tracing-Trace-and-Analyze.html); third-party fast analyzer — [Ros2TraceAnalyzer announcement](https://discourse.openrobotics.org/t/announcing-ros2traceanalyzer-fast-tool-to-analyze-and-visualize-timing-of-ros-2-applications/41751)
- rclpy not instrumented (only rclcpp callbacks traced) [2022] — [ros2_tracing issue #14](https://github.com/ros2/ros2_tracing/issues/14)
- Glass-to-glass practice: LED in camera view + photodiode on display, both timed by one microcontroller/oscilloscope — [eInfochips GStreamer G2G guide](https://www.einfochips.com/blog/optimizing-glass-to-glass-latency-in-the-gstreamer-network-streaming-pipeline/); Optick builds a latency histogram because G2G latency varies with load — [Pengutronix Optick, 2024](https://pengutronix.de/en/blog/2024-05-06-linux-automation-s-optick-glass-to-glass-latency-measurement-tool.html); teleop study measured ≈500 ms over 4G/5G with an LED + phototransistor interrupt — [arXiv 2602.17381](https://www.arxiv.org/pdf/2602.17381); open-source photodiode framework — [UNIMORE](https://iris.unimore.it/handle/11380/1393885)
- Published reference points: FlyPose ≈20 ms acquisition→pose on AGX Orin — [arXiv 2601.05747](https://arxiv.org/pdf/2601.05747); D435 + Xavier NX + ROS 1 at 15 fps ≈121–193 ms — [RealSense forum](https://support.realsenseai.com/hc/en-us/community/posts/51497365301011/comments/51498536570259); D455 IR 90 fps ≈35 ms (rs-latency-tool) — [RealSense forum](https://support.realsenseai.com/hc/en-us/community/posts/28370679789587-Depth-Camera-Latency)

### Inferences — proposed experiments that don't touch the lab console or the other project
1. **Event-driven tracker/follower A/B (Gazebo first, then shadow mode on live topics).** Implement callback triggering + watchdog; run identical Gazebo scenarios (walking 1.3 m/s, jog 3 m/s, abrupt turns) with timer vs event versions; compare probe latencies (median/p90/p99) and follow error (range/bearing RMSE). Then repeat in shadow mode on real topics. Expected: −35 to −45 ms median, −80 to −120 ms p90. Also A/B the timestamp-based prediction on/off for tracking error.
2. **Split the camera/DDS 100 ms without touching the console.** (a) In our container, run a minimal subscriber (rclcpp if possible, plus an rclpy twin) on the colour topic with BEST_EFFORT/depth 1 and RELIABLE/depth 10, logging `now − header.stamp`, inter-arrival jitter, and drop counts; the rclcpp-vs-rclpy delta isolates Python deserialization. (b) Log the RealSense metadata/camera_info if published to check the timestamp domain. (c) LED glass-to-glass: an LED (microcontroller-driven, or phone-screen flash) in view of the D435, with its trigger time recorded on the Jetson clock (USB-serial microcontroller or GPIO), detect the LED onset in received images → true exposure→receipt latency histogram, independent of RealSense timestamps.
3. **ros2_tracing of our nodes.** `ros2 trace` session (LTTng userspace + kernel sched events if allowed) during a shadow-mode run; analyse rmw publish→take latencies per topic, and add custom Python timestamps (or LTTng-UST Python logging) around callbacks since rclpy isn't instrumented. Look for p90 outliers caused by CPU scheduling vs GPU waits.
4. **DDS settings on our own topics only.** With two of our nodes exchanging a synthetic 921,600 B Image at 15 Hz: Fast DDS UDP vs SHM (segment 0.5 MB vs 2 MB) vs `--ipc=host` on/off; plus BEST_EFFORT/depth-1. Use `performance_test` or a small rclpy pair; keep CPU usage modest (runs of a few minutes) given the shared machine. This tells us whether keeping any image hop inside our graph is worthwhile.

### Gaps
- No ROS-specific LED/glass-to-glass tool or published ROS 2 G2G study on Jetson was found.
- Exact overhead figures from the main ros2_tracing paper were not extracted (only the follow-up's < 0.0055 ms).
- No published aerial person-following system reporting a full perception→actuation latency budget on Jetson was located.
