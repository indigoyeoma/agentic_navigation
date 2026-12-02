# Detector choice during the recorded pillar occlusion

The prototype retains YOLOv8n while the viewing behavior is improved. In an
offline comparison of 17 camera frames from Gazebo run 7, YOLOv8s increased
confidence on some partially visible bodies but did not extend the last sampled
observation above the tracker's 0.60 confidence threshold.

| ONNX model | Last accepted sampled frame | Median measured CPU frame runtime |
| --- | --- | --- |
| YOLOv8n | 13.53 s | 84.4 ms |
| YOLOv8s | 13.53 s | 235 ms |

At 13.728 s, confidence was 0.116 for n and 0.53 for s; both were below the
tracking threshold. No accepted detection followed as the pillar covered the
person. This supports prioritizing earlier viewing-position changes over
switching to the larger detector for this particular failure.

The comparison used one CPU thread and decoded MP4 frames, which can differ
from the live sensor images. It is a small workstation example, not an accuracy
benchmark or an Orin Nano measurement. Source video/model hashes and per-frame
results are in [the recorded results](gazebo_partial_occlusion_detectors.json).
