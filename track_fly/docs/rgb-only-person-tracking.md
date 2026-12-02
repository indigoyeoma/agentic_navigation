> **30 November 2026:** planning and following are now SUPER, on the drone and in Gazebo alike: [super.md](super.md).
> Anything here about the 2-D map, the viewpoint planner, `shadow_follow`, `gazebo_follow` or the `run_gazebo_jetson.sh` /
> `run_gazebo_shadow_drive.sh` scripts is history; that code was removed.

# RGB-only person input in Gazebo

The default simulation uses the rendered front RGB image to detect a person
and match the selected person's appearance. Gazebo creates the scene and sensor
messages; its actor pose and scripted route are not target inputs. The goal is
the requested observable following/reacquisition behavior, with our own
implementation, rather than a claim about Purdue's unpublished algorithms.

The metric planner still needs a range estimate. For this flat-floor prototype,
the RGB adapter projects the midpoint of the detection's bottom edge through
the camera intrinsics, rotates that ray with the observation-time camera pose,
and intersects it with the configured ground plane. It then places the target
reference point above that contact point. This is geometric inference from
an image and a floor assumption; it is not measured depth.

```text
front RGB -> person detector -> image box + RGB appearance
                      |                 |
          camera calibration            |
       + camera pose + flat floor       |
                      v                 v
                selected-person belief
             position/velocity/uncertainty
                          |
LiDAR -> observed obstacle map -> following viewpoint -> SUPER -> Gazebo motion
```

Use `scripts/run_gazebo_perception.py --person-input rgb` (the default).
The person adapter is `track_fly.ros_mono`, publishing
`/track_fly/gazebo_mono/measurements`. It subscribes to RGB, CameraInfo,
detections and TF; it has no depth subscription. The tracker and follower
explicitly select `rgb_ground_plane` as the observation source. An RGB frame's
timestamp is never labeled a matched-depth timestamp. Source time, calibration
and transform matching remain required, including when no person is detected.

The camera is pitched 16 degrees down, with the same mount in rendering,
optical TF and visibility calculations. This improves foot visibility at
the nominal 2.4 m trailing distance and 1.7 m height (allowed body height
1.4–2.0 m). Clipped feet, nearly horizontal rays, invalid transforms and
unreliable range estimates must not create confident metric observations.
Uncertainty includes pixel localization and the declared floor/pose errors.

During a brief visual gap, the belief predicts motion with increasing
uncertainty. On loss, translation stops while a bounded same-person search
continues. A confident, appearance-consistent return over three observations
is required before a new acknowledged plan can resume following. The search
window is 8 seconds and its region is bounded to 3 m. Ambiguity or an expired
search requires a new selection. The amber guide on the front image shows a
prediction/search region, not a detection through an opaque pillar.

LiDAR remains an independent obstacle input and the colored 3-D RViz display.
The 2-D occupancy slice is still used internally for viewpoint selection;
hiding that display does not remove the planner's map. The rig currently
uses simulated drone odometry for localization and ideal body velocity control.
Replacing those adapters with real localization and supervised PX4 control is
separate work.

The foot-ray assumption can fail on stairs, uneven terrain, slopes, occluded
legs or inaccurate boxes even when an intersection is mathematically valid.
The current input checks cannot prove that every visible box bottom is a foot.
Simulation results must report these failures. A physical deployment needs
measured calibration, localization/ground estimates and on-device performance.
The explicit alternative `--person-input rgbd` retains aligned-depth ranging
for comparison; it is not silently enabled in the RGB-only mode.

The current following target is a steady 5 m horizontal gap. A one-second
candidate-position lead uses consistent motion across distinct image
observations, capped at 0.6 m or 25% of stand-off. The candidate rings for this
profile are 4.9, 5.0 and 5.1 m; map and current/future person-clearance checks
remain active. The camera overlay labels the BODY-to-person gap as estimated,
aligned with image time. Neither a requested radius nor that estimate proves
the actual physical separation; monocular range bias and maneuvering remain.

Run 39's [live input graph](recordings/gazebo_rgb_only39/rgb_input_graph.json)
confirms zero depth subscribers. The [actual RViz recording](recordings/gazebo_rgb_only_rviz.mp4)
shows about 50 seconds of continuous tracking followed by first-turn loss;
the bounded search did not recover that gap. The tracker/follower and geometry
regressions passed with the new input, but full-course following is unfinished.
