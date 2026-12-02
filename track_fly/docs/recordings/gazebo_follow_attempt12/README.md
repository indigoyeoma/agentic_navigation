# Gazebo following attempt 12: incomplete

This 90.0 s wall-clock prototype used one explicit person
selection and the modified straight actor corridor course. The sampled drone
path was 2.824 m (net displacement
2.564 m). The recoverable planner-command hold began around 24.638 s, motion resumed at 56.295 s, then a sample invalidation latched the gate at 57.745 s. The original log does not identify the invalidated sample’s source timestamp.
This run did not establish sustained following or occlusion recovery.

Over the 88.562 s selected window, recorded tracker heartbeats
were time-weighted as 96.1% tracking,
3.6% predicted, 0.0% lost and
0.0% unknown. The maximum gap between reported
observation timestamps was 0.528 s.
These are tracker-reported states, not proof of visibility, identity or following.
The sampled actor-root horizontal distance had median
8.043 m and p95
9.837 m; minimum sampled
pillar clearance after the 0.55 m simulated collision radius was
0.283 m.

The compressed `perception.json.gz`, event stream, logs, world, model, config,
snapshot and run metadata are preserved here. `evaluation_audit.json` records
sample counts and metric assumptions. Camera and overview videos remain in
`/tmp/track-fly-gazebo-pillars-follow12/` on this workstation and are not
durable repository evidence. Distances and clearance use discrete samples;
rendered actor-root latency is unknown. The simulation uses ground-truth
localization and ideal velocity actuation, not PX4 or real flight.

To rerun the audit from the repository root:

```bash
gzip -dc docs/recordings/gazebo_follow_attempt12/perception.json.gz > /tmp/track-fly-audit-12.json
python scripts/audit_gazebo_evaluation.py /tmp/track-fly-audit-12.json \
  --world docs/recordings/gazebo_follow_attempt12/world.sdf \
  --drone-model docs/recordings/gazebo_follow_attempt12/drone_model.sdf
```
