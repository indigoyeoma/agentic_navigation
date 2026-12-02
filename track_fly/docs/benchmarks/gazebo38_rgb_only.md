# RGB-only simulation: run 38

Run 38 used rendered RGB, actual ONNX detections, observation-time camera TF
and an explicit flat-floor foot-ray estimate. No depth image was subscribed.
LiDAR supplied obstacle observations; Gazebo drone odometry supplied temporary
simulation localization. Actor pose was recorded only for evaluation.

This was a failed sustained-following run. The drone traveled 3.73 m in the
recorded samples and ended 1.89 m from its start. It lost the selected person
at 14.704 s, automatically reacquired the same identity at 16.943 s, resumed
briefly around 25 s, then lost again at 26.048 s. The second search expired at
34.055 s. The recording was stopped gracefully after 84.1 wall seconds.

The geometric target estimates were much closer than the drone's detour:
173 valid observations from 3–20 s had median horizontal error 0.195 m and
p90 0.286 m against nearest evaluation-only actor poses. This is one rendered
person in one course, not a calibrated physical measurement accuracy result.
The controller's instantaneous-velocity heading reversed to −3.086 radians
while the person was effectively stationary. The drone detoured north and
its view crossed a pillar near the first loss. Native trajectory carryover
also contributed; the latest goal alone does not explain every sample.

The follow-up RGB-only heading estimator retains the initial measured
drone-to-person direction until displacement across actual observations is
large enough relative to uncertainty. It excludes predicted/repeated samples
and stale planning work. Position and raw velocity forecasts remain unchanged.
A sensor-only run-38 regression rejects the false reversal, and a synthetic
90-degree turn still changes heading. These checks do not prove live recovery.

[Run manifest](../recordings/gazebo_rgb_only38/run.json),
[recording summary](../recordings/gazebo_rgb_only38/summary.json), and
[sampled evaluation](../recordings/gazebo_rgb_only38/audit.json) preserve the
run settings and partial results. The complete local trace and videos are in
`/tmp/track-fly-gazebo-rgb38/`. The manifest's `duration_wall_s` is the requested
300-second limit; the recorder summary reports the actual shortened duration.
The sampled pillar clearance minimum was 0.184 m after subtracting the
0.55 m vehicle proxy; this is not a continuous clearance certificate.
