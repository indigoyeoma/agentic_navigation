# Gazebo following attempt 8: stopped after loss

This 45-second prototype run used the dense pillar course and one explicit
selection. The sampled drone path length was 1.264 m (net displacement
1.037 m). The controller held at 5.46 s and resumed at 8.96 s; the target was
last reported observed at 12.738 s, marked lost at 14.8 s, and the gate
latched. It did not demonstrate sustained following.

Over the 44.012 s selected window, recorded tracker heartbeat states weighted
by time were 20.4% tracking, 6.1% predicted and 72.8% lost; 0% was unknown
under the audit's 0.3 s heartbeat hold. The maximum reported observation gap
was 34.112 s. These are tracker-reported states, not verified person visibility
or identity. The minimum sampled pillar clearance after the 0.55 m simulated
collision radius was 1.692 m. The paired actor-root horizontal distances had
median 4.024 m and p95 5.606 m.

See `evaluation_audit.json` for sample counts, maximum gaps and assumptions.
The original logs, world, vehicle model, snapshot, recorded events and metadata
are archived here. Videos remain in `/tmp/track-fly-gazebo-pillars-follow8/`
on this workstation and are not durable repository evidence. Distance and
clearance are discrete samples; rendered actor-root latency is unknown.
