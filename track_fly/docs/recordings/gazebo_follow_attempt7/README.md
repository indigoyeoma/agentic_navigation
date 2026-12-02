# Gazebo implementation prototype: run 7

[Watch the camera and overview preview](../gazebo_prototype.mp4).

The rendered camera feeds ONNX person detection, calibrated RGB-D fusion and the selected-person belief. Observed LiDAR occupancy feeds multiple viewing-distance candidates and a temporal route score. Patched SUPER receives a bounded target/map snapshot, optimizes a soft sight cost, plans target-facing yaw, and streams commands independently of optimization. The Gazebo controller pairs each curve/sample with its actual goal commit.

This is the current implementation preview, not a completed course. The drone moved 0.372 m and the person was lost behind a pillar at 14.7 s, where the drone stopped. There were 115 observed-map/target snapshots and 992 recorded SUPER samples. The next behavioral improvement is earlier lateral positioning around the occluder; the user requested showing this prototype before completing that tuning.

The preview aligns actual camera and overview frames by recorded source timestamps and overlays recorded detections, tracker state and commands. The full 60-second trace, model/world/configuration, source hashes and logs are preserved here. Full raw videos remain in `/tmp/track-fly-gazebo-pillars-follow7`. Evaluation-only actor poses are recorded separately and never supplied to control.

Recreate the preview from the raw run:

```bash
python scripts/render_gazebo_preview.py /tmp/track-fly-gazebo-pillars-follow7 \
  --output /tmp/track-fly-preview.mp4 --until 22
```
