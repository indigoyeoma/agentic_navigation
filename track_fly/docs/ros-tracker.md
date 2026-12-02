# Read-only ROS person tracker

`track_fly` provides an opt-in `person_tracker` node. It consumes the
`track_fly.measurements.v1` JSON emitted by `rgbd_read_only`; each batch has
`stamp_ns`, `frame`, `depth_stamp_ns`, and `measurements` even if no person was detected. It
publishes a `track_fly.target.v1` JSON heartbeat on `~/target` at 10 Hz with
the publish clock, frame, filter estimate (or `null`), and reason. Estimate
timestamps and `last_observed_ns` come from the belief filter. Consumers must
check the heartbeat and observation age themselves; a stopped tracker cannot
publish its own failure. The node has no planner or aircraft command output.

Each heartbeat also carries `last_measurement_stamp_ns` and
`measurement_stream_fresh`: the latter is true only while a valid measurement
batch with a sufficiently recent source time has been received. A valid empty
batch means no detected person and renews batch freshness. The separate
`aligned_depth_matched` flag means the latest fresh batch had a time-matched,
correctly shaped depth message; `last_batch_depth_stamp_ns` gives its source
time. A null timestamp means no matched message (including legacy producers
that omit the field). `last_matched_depth_stamp_ns` retains the newest valid
matched depth source timestamp across unmatched batches, and
`depth_stream_fresh` is true only when that timestamp is no more than 500 ms
old and is not in the future relative to the heartbeat clock. These fields
show matched-message freshness, not usable range or physical sensor health.
A person detection with missing depth may carry a bearing
but not a 3-D position. A matched depth message can contain all-invalid ranges;
this flag does not prove alignment, calibration, usable depth, or depth health.
Batch freshness alone does not prove RGB, depth, LiDAR,
localization, calibration or any other sensor is healthy. The future command
supervisor integration must separately require these health checks and reject
stale or missing heartbeats; this node does not perform that integration.

Motion is not enabled by selecting a person. A separate operator interface
must display the exact latest measurement batch, then publish a `std_msgs/String`
to the configured selection topic, for example:

```json
{"schema":"track_fly.selection.v1","stamp_ns":1234567890,"index":0}
```

The index addresses that batch's `measurements` array. The node rejects a
selection if a newer batch has arrived, the batch is too old, the index is
invalid, or the chosen observation lacks reliable 3-D depth. Detector IDs are
not identity. The tracker confirms the chosen person across observations;
after ambiguous identity or, by default, loss, it requires a new explicit selection. Missing
observations cause bounded prediction and multiple appearance-consistent
observations are required to resume after an observation timeout.

During a brief visual gap, the belief propagates the selected person's last
position and velocity and grows its covariance. It keeps the same `track_id`
and original `last_observed_ns`; a predicted heartbeat is not a new sighting.
The default upper prediction lifetime is 3 s, but the 2 m position-standard-
deviation limit can expire it sooner. Three successive spatially and
appearance-consistent observations are required to leave recovery. An invalid
or ambiguous identity still requires explicit reselection. Continuing sensor
batches and matched depth freshness remain separate requirements for the
following adapter.

The Gazebo following profile can explicitly enable `auto_reacquire_lost:=true`.
When confirmed visual tracking expires, its status remains `lost` and its
selected `track_id` is retained while a bounded search runs. This does not
extend the prediction period during which motion may be authorized. The
following adapter suspends translation while lost and must obtain fresh
confirmed tracking, a later acknowledged plan and measured stop before
resuming the same selected identity.

The search opens one fixed 8 s deadline and a 3 m radius around the forecast
center at the time loss is declared. `lost_search_window_s` and
`lost_search_radius_m` configure these bounds, limited to 10 s and 5 m. Empty
batches, predictions and partial confirmation sequences never extend the
deadline. Reacquisition requires three successive real 3-D observations with
confidence at least 0.7, position standard deviation no greater than 0.5 m,
Hellinger appearance distance no greater than 0.25, and consistent bounded
motion. The selected ID is preserved; detector IDs are not used. Ambiguous
candidates, clock/filter faults and an expired search require explicit
reselection. Defaults for the generic belief remain disabled.

All tracker heartbeats include `selected_person_search_active`,
`selected_person_search_deadline_ns`, `selected_person_search_center` and
`selected_person_search_radius_m`. The last two fields are null when inactive.
The live camera and target marker display `SEARCHING` in amber during an active
lost-person search. The image guide illustrates the retained belief; the
detector still searches the full frame. These color/guide fields do not accept
an identity or authorize motion.

`test_belief_recorded_occlusion.py` replays 141 actual rendered-camera RGB-D
batches from Gazebo run 22, with the source hashes in
`test/fixtures/gazebo_person_measurements_run22.json`. Controlled empty batches
replace observations for 1.0, 1.25 and 1.5 s. The unchanged default filter keeps
its selected identity and bounded prediction, then resumes tracking on the
third returned observation, about 0.13 s after the first. With automatic lost
reacquisition disabled, a 3.5 s omission and
an incompatible appearance remain lost rather than silently replacing the
person. The fixture contains no actor-truth positions. These are offline belief
replays with the batch clock used as the processing clock; they do not show an
actual opaque-pillar occlusion, detector behavior during one, live scheduling,
continued drone motion, or full-course following. Those require the separate
live Gazebo experiment.

`test_belief_lost_reacquisition.py` replays the same real observations with
automatic lost reacquisition enabled and injected 3, 4 and 5 s gaps. All retain
the selected ID through `lost` and return to `tracking` only after three
qualifying observations. Separate cases reject wrong appearance, out-of-region
candidates, ambiguous people, low confidence, uncertain depth, replay and
search timeout. These are still offline belief tests, not proof of continued
motion or real-world identity recognition.

To configure an experiment, set `enabled:=true`, `world_frame`,
`measurements_topic`, and `selection_topic`; no data subscriptions or target
publisher are created by default. All participants must use the same ROS clock
and frame, and measurements must preserve their source time. This JSON protocol
is an early integration interface, not a stable message definition or a flight
safety interface. The detector, real sensor configuration and selection UI
still need validation.

## Identity protection and association fields (2026-11-05)

The belief now refuses to let the selected identity drift to another person
during ordinary tracking, not only during recovery:

- **Appearance is required.** Selection needs an appearance descriptor, and a
  detection without one never matches, in any state.
- **Permanent anchor.** The descriptor captured at selection is kept. Every
  accepted observation must stay within Hellinger distance 0.45 of it, so a
  slowly changing impostor cannot drag the identity away.
- **Adaptive template, guarded.** The template follows gradual appearance change
  (range, viewing angle) as a time-based average (time constant 1.3 s, at most
  25 % per update), but learns only from confident, competitor-free
  observations within 1.75 sigma of the prediction.
- **Confidence limit scales with the gate.** A confident match needs template
  distance at most 0.30 while the position gate is narrow (radius up to 1.5 m),
  falling to 0.25 at a 3 m gate: a wide gate (large RGB-only range
  uncertainty) is compensated by stricter appearance.
- **Continuity.** After any missed frame, three consecutive consistent
  confident observations are needed before the belief updates again. People
  seen near the target are remembered for 1 s; a detection that such a person
  explains at least as well is withheld, and a contested one must agree over
  three frames.

The selection may also carry the other detections of the selection batch, so
the bystanders present at that moment are remembered from the start.

Each heartbeat adds these top-level fields (existing fields are unchanged; the
`target` object itself is unchanged):

| Field | Type | Meaning |
| --- | --- | --- |
| `association_stamp_ns` | int or null | Source stamp of the batch described |
| `association_outcome` | str | `none`, `updated`, `held`, `known_other`, `no_candidate`, `ambiguous` or `lost` |
| `association_held_for_confirmation` | bool | The last batch was held while a confirmation run builds |
| `association_consecutive_updates` | int | Consecutive batches that updated the belief |
| `association_pending_matches` | int | Length of the current confirmation run |
| `association_competitors` | int | Other usable detections inside the position gate |
| `association_appearance_distance` | float or null | Distance to the adaptive template |
| `association_anchor_distance` | float or null | Distance to the selection-time anchor |
| `association_appearance_limit` | float or null | Limit applied after gate scaling |
| `association_innovation_sigma` | float or null | Normalised distance from the prediction |
| `association_gate_radius_m` | float or null | Gate radius used for the scaling |
| `association_template_drift` | float or null | Template-to-anchor distance |

Known residual case: a person who was never seen beside the target, whose
appearance is within the confident bound, and who appears inside the gate
while the target itself is undetected, can still be accepted. The dashboard
highlights the box the tracker is following so an operator can see this.
