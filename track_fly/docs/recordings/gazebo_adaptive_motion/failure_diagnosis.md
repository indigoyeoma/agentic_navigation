# Adaptive motion runs 52 and 53: failure diagnosis

Evidence: `/tmp/track-fly-motion-adaptive52/perception.json`,
`/tmp/track-fly-motion-live53/perception.json`, and their follower/SUPER logs.
All event times below are **simulation seconds**, not recording wall time.
Actor positions are used only for retrospective evaluation, never as tracker input.

## Live53: control stops before the camera loses the person

| Time | Recorded observation | Interpretation |
| --- | --- | --- |
| 4.8–9.2 s | Intermittent input freshness holds; at 9.173 s mapping reports `scan/odometry pair expired during mapping`. | Processing/freshness failures already occur while the person is observable. |
| 11.37–11.72 s | Last published goal at approximately 11.37 s, goal count 14; movement stops around 11.67 s. Gate reports selected-target reacquisition hold at 11.719 s, while tracker is predicted. | The gate's loss wording is a control hold, not yet the tracker's final `lost` declaration. |
| 13.813–19.035 s | Expired planning candidates; representative processing times 994 ms at 13.813 s, 923 ms at 15.645 s, and 867 ms at 19.035 s. | These exceed the 500 ms source validity budget even before adding input age. New usable goals do not arrive. |
| 12–20.46 s | Camera continues producing accepted `flat_ground_foot_ray` measurements. Drone remains near XY (3.53, 3.55); measured person distance grows from about 6.71 m at 12 s to 11.88 m at 20 s. | The camera still sees the person for roughly nine seconds after movement stops. This is not an initial detector failure or abrupt-turn failure. |
| 20.46–22.2 s | Last accepted camera observation at 20.46 s; detections disappear around 20.6 s; tracker declares `lost` at 22.2 s. | Visual loss follows prolonged control pause and increasing separation. The logs alone do not distinguish small image size, field-of-view loss, and occlusion. |
| 30.2 s | Bounded selected-person search expires. | No reacquisition completes within its allowed interval. |

All live53 recorded motion diagnostics report zero selected window and zero
velocity. In the code used for these runs, motion history advanced only when a
planning result passed its publication checks. Planner stalls therefore starved
the estimator even while accepted camera observations continued. An adaptive
reset after a 500 ms gap then discarded its accumulated motion evidence.

## Adaptive52: pauses, temporary reacquisition, then sustained loss

| Time | Recorded observation | Interpretation |
| --- | --- | --- |
| 32.2–36.5 s | Short predicted intervals, followed by tracking at 32.6 s and 36.5 s. | The first person turn is followed; the run does not fail immediately at a turn. |
| 80–87 s | Goal count stalls at 241. Planning reports roughly 414–588 ms per candidate; several expire after input age is included. Drone remains near XY (8.25, -3.41). | Control/goal freshness fails before the visual observation gap. |
| 85.404–88.1 s | Last accepted image before a gap at 85.404 s; tracker becomes lost at 87.4 s and reacquires at 88.1 s (image source 88.044 s). | A temporary camera observation gap follows the pause. Occlusion versus viewing geometry is not established by these logs. |
| 93.216–96.675 s | Preferred motion heading changes from -0.057 rad at 93.216 s to 1.274 rad with zero window at 94.217 s, then back toward east; another zero-window reset appears at 96.675 s. Person continues east. | Same-identity resets replace travel heading with the vehicle-to-person bearing. This can displace trailing goals; the trace does not prove it alone causes the next loss. |
| 97.378–99.442 s | Map freshness fails at 97.378 s; cloud conversion takes 345 ms. Candidate at 97.481 s takes 664 ms and expires. Further conversion costs around 332–352 ms accompany expired candidates. Goal count stalls at 267. | Processing delays again interrupt usable goals. CPU/GIL contention is a plausible contributor, not a measured attribution. |
| 98.736–108.8 s | Last accepted image at 98.736 s, predicted at 98.9 s, lost at 100.7 s; search expires at 108.8 s. Drone remains near XY (6.57, -1.82). | Sustained camera loss follows the second control pause. |

## Limits and targeted corrections

Live53 started about 161.3 wall seconds after the 180-second adaptive52 run
started. The approximately 19-second overlap can introduce CPU/GPU contention;
live53 is not a clean performance comparison. Retest one simulation at a time.

The integration correction consumes validated, accepted camera target callbacks
independently of planning success. Immutable motion history travels with its
matching target snapshot, and an older planner result cannot overwrite newer
observations. Same-identity observation gaps clear velocity/history while
preserving the last heading. Predicted, repeated, staged-future, and stale image
sources cannot supply new motion samples. Initial bearing requires validated
odometry at or before the image source time.

Planner workload reduction and bounded camera search address separate parts of
the failure chain. Preserve source freshness checks and verify these corrections
in a fresh isolated run; synthetic faster turn response is not evidence of
successful live following.
