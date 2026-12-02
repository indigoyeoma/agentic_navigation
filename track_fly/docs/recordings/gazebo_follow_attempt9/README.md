# Gazebo following attempt 9: target tracked while vehicle held

This 90-second prototype run used a modified straight actor path through the
pillar scene and one explicit selection. The sampled drone path length was
0.994 m (net displacement 0.970 m). The vehicle held for no reachable
viewpoint from about 10.23 s, with a brief return to a pending goal around
11.41 s; it held again at 12.02 s for the rest of the recorded run. This did
not demonstrate sustained following.

Over the 88.796 s selected window, recorded tracker heartbeat states weighted
by time were 98.1% tracking, 1.7% predicted and 0% lost; 0% was unknown under
the audit's 0.3 s heartbeat hold. The maximum reported observation gap was
0.396 s. These are tracker-reported states, not verified person visibility,
identity or successful following. The paired actor-root horizontal distance had
median 9.638 m, p95 11.432 m and maximum 11.432 m. Minimum sampled pillar
clearance after the 0.55 m simulated collision radius was 1.475 m.

See `evaluation_audit.json` for sample counts, maximum gaps and assumptions.
The original logs, world, vehicle model, snapshot, recorded events and metadata
are archived here. Videos remain in `/tmp/track-fly-gazebo-pillars-follow9/`
on this workstation and are not durable repository evidence. Distance and
clearance are discrete samples; rendered actor-root latency is unknown.
