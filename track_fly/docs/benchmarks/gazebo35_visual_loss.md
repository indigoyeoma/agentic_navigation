# Gazebo run 35: pillar occlusion after a northward detour

This is an offline diagnosis of
`/tmp/track-fly-gazebo-rviz-follow35`, using its camera video, source-stamped
detections and RGB-D measurements, simulation pose records, SUPER commands,
goals and controller diagnostics. Simulator poses and pillar geometry are
evaluation data only. No perception or control code was changed for this audit.

The camera loss is a real pillar occlusion. The drone moves north of the
person's aisle, and pillar `pillar_2_4` at **(8.2, 4.8) m**, radius 0.22 m,
crosses its view of the person walking along y=3.6 m. The image sequence shows
the person's box narrowing behind that pillar. The head and feet are inside
the image before occlusion, so image-boundary cropping does not explain this
loss.

![Actual camera frames before and during loss](gazebo35_camera_loss.jpg)

At 23.562 s the person has a valid 3-D measurement and detector confidence
0.716, with box `(293,159)–(330,325)` pixels. At 23.628 s the box is only
about 18 pixels wide, confidence drops to 0.453 and the measurement has no
3-D position. From 23.695 s onward there are no detections in the inspected
window through 28 s. Matched depth timestamps continue to arrive throughout
the loss. That rules out a matched-depth stream outage; the saved records do
not identify the exact rejected depth-layer condition in the partial box.

The tracker retains a bounded prediction after its last accepted 3-D source
at 23.562 s, and reports lost at 25.6 s when the uncertainty bound expires.
It does not replace the selected identity with a later detection.

![Actual and commanded camera geometry](gazebo35_occlusion_geometry.png)

| Simulation time | Actual drone x,y (m) | Person x,y (m) | Drone–person horizontal distance (m) | Actual-to-SUPER-command horizontal error (m) | Camera-ray clearance to pillar surface (m) |
| --- | --- | --- | --- | --- | --- |
| 22.0 s | 6.383, 3.960 | 11.082, 3.600 | 4.713 | 0.510 | +0.758 |
| 23.0 s | 6.736, 4.510 | 11.440, 3.600 | 4.791 | 0.760 | +0.347 |
| 23.5 s | 6.889, 4.858 | 11.620, 3.600 | 4.895 | 0.687 | +0.065 |
| 23.628 s | 6.927, 4.955 | 11.656, 3.600 | 4.920 | 0.615 | −0.014 |
| 24.0 s | 6.940, 4.991 | 11.800, 3.600 | 5.055 | 0.547 | −0.051 |
| 25.0 s | 6.959, 4.977 | 12.160, 3.600 | 5.379 | 0.342 | −0.065 |

The camera origin includes the actual 0.22 m body-forward offset and measured
body yaw. Negative ray clearance means its horizontal segment intersects the
pillar cylinder; the whole camera-to-person segment is also below the 2.6 m
pillar top. These are sampled root/center-ray checks, not full-body visibility
or continuous-clearance proofs. Renderer pose lag is unknown.

At 23 s the actual drone is about 0.76 m behind the current commanded position.
Its location is closest to a commanded position about 0.84 s earlier on that
locally northward leg. This is a nearest-past-position comparison, not an
independent dynamics time-delay measurement. At 23.5 s it is also about 2.43 m
from the last published viewing goal, while separation from the person is
4.90 m against the preferred 2.4 m stand-off.

Faster tracking of native velocity and yaw is a reasonable next experiment,
but the native path itself also crosses the sight line. Using each command's
position and yaw with the contemporaneous recorded person position gives two
sampled center-ray blockage intervals: 22.728–23.468 s (0.74 s) and
24.117–24.915 s (0.80 s). Actual camera motion merges these into a sampled
23.65–25.35 s blockage (1.70 s), with partial-body hiding and detector
reconfirmation extending the effective observation gap. Reducing lag may
therefore turn the prolonged gap into shorter recoverable gaps; only a live
rerun can establish that outcome.

The diagnostic already forecasts `known_blockage` from 22.315 s on the
committed curve in the 22.129 s status report, while the external viewpoint
selector reports route-visibility cost 0.0. At 23.133 s all six future samples
are blocked but remain inside the camera field of view. This distinguishes
the proposed viewpoint route from SUPER's actual detour: continued loss after
the reactive-control experiment requires improving the visibility of the
committed trajectory, rather than increasing blind prediction time or
changing camera pitch again.
