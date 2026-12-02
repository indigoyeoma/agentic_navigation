# Gazebo following attempt 11: incomplete

This 90.0 s wall-clock prototype used one explicit person
selection and the modified straight actor corridor course. The sampled drone
path was 2.759 m (net displacement
2.673 m). At 23.882 s a missing SUPER sample caused a hard latch; motion did not resume.
This run did not establish sustained following or occlusion recovery.

Over the 88.596 s selected window, recorded tracker heartbeats
were time-weighted as 96.2% tracking,
3.6% predicted, 0.0% lost and
0.0% unknown. The maximum gap between reported
observation timestamps was 0.396 s.
These are tracker-reported states, not proof of visibility, identity or following.
The sampled actor-root horizontal distance had median
7.933 m and p95
9.727 m; minimum sampled
pillar clearance after the 0.55 m simulated collision radius was
0.246 m.

The compressed `perception.json.gz`, event stream, logs, world, model, config,
snapshot and run metadata are preserved here. `evaluation_audit.json` records
sample counts and metric assumptions. Camera and overview videos remain in
`/tmp/track-fly-gazebo-pillars-follow11/` on this workstation and are not
durable repository evidence. Distances and clearance use discrete samples;
rendered actor-root latency is unknown. The simulation uses ground-truth
localization and ideal velocity actuation, not PX4 or real flight.

To rerun the audit from the repository root:

```bash
gzip -dc docs/recordings/gazebo_follow_attempt11/perception.json.gz > /tmp/track-fly-audit-11.json
python scripts/audit_gazebo_evaluation.py /tmp/track-fly-audit-11.json \
  --world docs/recordings/gazebo_follow_attempt11/world.sdf \
  --drone-model docs/recordings/gazebo_follow_attempt11/drone_model.sdf
```
