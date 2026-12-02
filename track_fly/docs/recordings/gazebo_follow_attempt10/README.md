# Gazebo following attempt 10: incomplete

This 90.0 s wall-clock prototype used one explicit person
selection and the modified straight actor corridor course. The sampled drone
path was 2.181 m (net displacement
2.060 m). After brief motion, the supervisor entered a no-viewpoint hold at 20.585 s and did not resume in the recorded window.
This run did not establish sustained following or occlusion recovery.

Over the 88.596 s selected window, recorded tracker heartbeats
were time-weighted as 97.6% tracking,
2.1% predicted, 0.0% lost and
0.0% unknown. The maximum gap between reported
observation timestamps was 0.396 s.
These are tracker-reported states, not proof of visibility, identity or following.
The sampled actor-root horizontal distance had median
8.547 m and p95
10.341 m; minimum sampled
pillar clearance after the 0.55 m simulated collision radius was
0.569 m.

The compressed `perception.json.gz`, event stream, logs, world, model, config,
snapshot and run metadata are preserved here. `evaluation_audit.json` records
sample counts and metric assumptions. Camera and overview videos remain in
`/tmp/track-fly-gazebo-pillars-follow10/` on this workstation and are not
durable repository evidence. Distances and clearance use discrete samples;
rendered actor-root latency is unknown. The simulation uses ground-truth
localization and ideal velocity actuation, not PX4 or real flight.

To rerun the audit from the repository root:

```bash
gzip -dc docs/recordings/gazebo_follow_attempt10/perception.json.gz > /tmp/track-fly-audit-10.json
python scripts/audit_gazebo_evaluation.py /tmp/track-fly-audit-10.json \
  --world docs/recordings/gazebo_follow_attempt10/world.sdf \
  --drone-model docs/recordings/gazebo_follow_attempt10/drone_model.sdf
```
