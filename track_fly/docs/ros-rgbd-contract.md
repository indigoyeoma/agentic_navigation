# Proposed ROS RGB-D adapter contract

A preliminary read-only adapter is implemented as `rgbd_read_only`.
ROS 2 Jazzy's `rclpy`, `sensor_msgs`, `tf2_ros`, `cv_bridge`, and
`message_filters` import on the workstation. This does not validate camera
messages, a TF tree, driver configuration, or the target Jetson environment.
The optional ONNX detector node is described in `inference-tooling.md`; there is
no standard ROS message for `PersonMeasurement`.
The adapter accepts `vision_msgs/Detection2DArray` with exact RGB header stamp
and frame, selects results with a configurable class label (default `person`),
and emits `std_msgs/String` JSON with schema `track_fly.measurements.v1`, a
batch `stamp_ns` and `frame`, and a `measurements` array containing the
`PersonMeasurement` fields. Empty batches retain their source stamp and frame. This is an
internal experimental contract, not a stable wire interface.
When depth is unavailable, the position is null and the observation includes
the calibrated camera origin and unit bearing through the detection-box centre
in the world frame at the RGB timestamp. This does not estimate range, and the
current belief filter does not yet update its state from a bearing-only ray.

## Inputs and validity

* Subscribe to explicitly configured, rectified RGB, depth aligned to that RGB,
  RGB `CameraInfo`, and detector boxes tied to the exact RGB header stamp and
  optical frame. Do not fabricate a box or infer identity from a detector ID.
  Record the precise RealSense wrapper version, topic names and output frame
  behavior when the hardware is configured; do not assume a topic is aligned
  because of its name.
* Use bounded queues and a fixed maximum age. Match the detection to the exact
  RGB frame, then pair depth within `DepthConfig.max_sync_ns`. Reject missing,
  zero, future, out-of-order or stale timestamps, unknown time domains, frame
  mismatches, unsupported encodings, dimensions, stride and buffers. ROS time
  for `now_ns` and all stamps must be the same clock, including when simulation
  time is used. Detect resets and flush pending messages. If synchronization,
  calibration or TF is unavailable, drop the observation; never reuse old
  data as current.
* Validate `CameraInfo` against the actual rectified RGB resolution and frame.
  Use the rectified projection parameters `P` only after verifying rectification,
  ROI, binning, lens model, and driver conventions; this core assumes a simple
  pinhole model with no stereo projection offsets. Validate alignment using a
  documented physical calibration check; matching dimensions alone is not
  evidence of alignment. A deployment configuration flag is an operator
  attestation, not automatic calibration verification.
* Look up `world_from_camera` in TF for the **RGB observation timestamp**, using
  the RGB optical frame as source and the configured localization world frame
  as destination. Supply the evaluated observation timestamp to `fuse_depth`,
  including when TF interpolates or a static transform is used. Reject missing,
  extrapolated, invalid or non-unit transforms and prohibit silently substituting
  latest TF. Bound the lookup wait, or perform a nonblocking availability check;
  never wait for TF on a control loop.
* Convert only `16UC1` millimetres or `32FC1` metres with their original depth
  encoding and correct endianness, dimensions and row stride. Convert RGB to a
  consistent `rgb8` layout for appearance. Use `Camera`, `RigidTransform`, and
  `fuse_depth` with the original timestamps, validated alignment and calibration
  attestations, and the detector box and confidence. Bearing-only results retain
  `position=None`; do not substitute origin. Depth-only segmentation cannot
  distinguish every background-only crop from a person.

## Lifecycle, output and verification

The adapter defaults disabled: no subscriptions, publications, or control
interfaces until explicitly enabled. It must never arm, change mode, or publish
PX4 or planner commands. The current node uses sensor-data QoS for images and CameraInfo and a bounded
queue for detections. Future work must add configurable QoS, a separate worker,
and counters for dropped, invalid, stale, unsynchronized and missing-TF frames. The result contract must
carry source stamp, world frame, optional 3-D position and uncertainty,
appearance, confidence, box and detector ID, preserving the semantics in
`PersonMeasurement`. Whether to use a custom ROS message or another explicit
schema remains an integration decision; a standard detector box alone is not
an identity decision.

Before enabling any real sensor, add synthetic ROS tests with a simulated clock,
recorded messages or generated arrays, and a local TF buffer. Cover both depth
encodings and row padding, conversion and nonidentity timestamped TF,
interpolation, static TF, missing/extrapolated TF, RGB/depth stamp tolerance,
future/stale/reset clock behavior, frame/calibration/dimension mismatches,
queue overflow, disabled state and no vehicle-command publications. Then verify
with recorded D435i data and measured calibration on the intended device.
Performance, tracking identity, flight control, and hardware safety remain
separate and unvalidated.

## Running the preliminary adapter

After the build and setup in `ros-build.md`, the default invocation
`ros2 run track_fly rgbd_read_only` leaves it disabled and creates no sensor
subscriptions or measurement publisher. To enable it in a controlled test, set
`enabled`, `calibration_validated`, and `alignment_validated` to `true`, and
provide nonempty `rgb_topic`, `depth_topic`, `camera_info_topic`,
`detections_topic`, and `world_frame` ROS parameters. Enablement and
attestations are read at startup; restart the node to change them. Verify the
attestations independently. A `person_label` parameter defaults to `person`.
The only output is the private `~/measurements` JSON topic. No planner or
vehicle command interface exists. Each batch carries its RGB `stamp_ns`, world
`frame`, and a nullable `depth_stamp_ns` for the depth message actually paired,
including when no person is detected. A paired message is not proof of usable
depth ranges, correct physical alignment, or sensor health.

The current node attempts each detection immediately and retains at most one
latest batch while waiting for its matching RGB, CameraInfo, and exact-time TF.
A 10 ms nonblocking timer retries until the original observation exceeds its
250 ms age limit. Newer detections replace pending older work; the node never
substitutes latest TF. It uses the nearest available depth within the
synchronization limit when the attempt succeeds; a later depth message is not
awaited.
Missing depth gives bearing-only output; missing RGB, calibration or TF drops
the batch. Stream timestamp resets cause subsequent frames to be rejected until
the node is restarted; automatic reset detection and drop counters are not yet
implemented. `buffer_frames` bounds the RGB, depth, and CameraInfo histories
to 12 snapshots each by default (configurable from 1 to 64); it must cover the
detector latency without exceeding available memory. The measurement age limit
still applies even when a frame remains buffered. CameraInfo is matched by
timestamp and optical frame, rather than using whichever message arrived last.
Image
conversion and TF lookup run in callbacks and have not been profiled on Nano.
ROS synthetic tests exercise both depth encodings and row padding, calibration
and box checks, interpolation and extrapolation rejection with a local TF
buffer, replay rejection and disabled startup. They do not
replace real sensor, calibration, queue-load or flight validation.
