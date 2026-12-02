# Gazebo following attempt 14: incomplete

This 45.0 s wall-clock prototype used one explicit person
selection and the modified straight actor corridor course. The sampled drone
path was 2.725 m (net displacement
2.555 m). After a planner-command hold, motion resumed at 35.604 s. The projected 2-D step failed the observed-free check at 36.997 s and the gate latched.
This run did not establish sustained following or occlusion recovery.

Over the 43.896 s selected window, recorded tracker heartbeats
were time-weighted as 98.0% tracking,
1.6% predicted, 0.0% lost and
0.0% unknown. The maximum gap between reported
observation timestamps was 0.265 s.
These are tracker-reported states, not proof of visibility, identity or following.
The sampled actor-root horizontal distance had median
3.399 m and p95
7.632 m; minimum sampled
pillar clearance after the 0.55 m simulated collision radius was
0.282 m.

`backup_problem.json` is the captured optimizer input; `backup_replay.log` and
`backup_replay_wrapper.log` are the offline replay outputs. In that one replay,
all three configurations with acceleration weight 100,000 reported failure,
while those with weights 1,000,000 and 10,000,000 reported optimizer success.
The output includes positive maximum raw corridor-plane residuals of roughly
0.009 at 5 ms samples for successful cases; optimizer success is not proof of continuous
feasibility or flight safety.

The compressed `perception.json.gz`, event stream, logs, world, model, config,
snapshot and run metadata are preserved here. `evaluation_audit.json` records
sample counts and metric assumptions. Camera and overview videos remain in
`/tmp/track-fly-gazebo-pillars-follow14/` on this workstation and are not
durable repository evidence. Distances and clearance use discrete samples;
rendered actor-root latency is unknown. The simulation uses ground-truth
localization and ideal velocity actuation, not PX4 or real flight.

To rerun the audit from the repository root:

```bash
gzip -dc docs/recordings/gazebo_follow_attempt14/perception.json.gz > /tmp/track-fly-audit-14.json
python scripts/audit_gazebo_evaluation.py /tmp/track-fly-audit-14.json \
  --world docs/recordings/gazebo_follow_attempt14/world.sdf \
  --drone-model docs/recordings/gazebo_follow_attempt14/drone_model.sdf
```
