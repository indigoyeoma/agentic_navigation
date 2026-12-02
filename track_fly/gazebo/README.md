# Gazebo person-following scene

This directory contains a standalone Gazebo Sim 8 (Harmonic) scene and local
assets. It is the start of a simulation environment, not a validated flight
system. The walking actor mesh is pinned and attributed in
[the person asset README](models/track_fly_person/README.md); no other project
workspace or network fetch is needed to load the scene.

To run the visual prototype with a moving person, detector, tracker and SUPER,
follow the [Gazebo follower build and launch steps](../docs/gazebo-follow-controller.md#run-the-prototype).
The runner can open the GUI and records camera and overview video alongside
perception and commands. It uses simulated odometry and an ideal
velocity-controlled rig; it is not a PX4 flight test.

On a host with ROS 2 Jazzy and `ros_gz_sim` installed, from this repository:

```bash
source /opt/ros/jazzy/setup.bash
export GZ_SIM_RESOURCE_PATH="$PWD/gazebo/models${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"
export SDF_PATH="$PWD/gazebo/models${SDF_PATH:+:$SDF_PATH}"
export GZ_PARTITION="track_fly_example_$$"
gz sdf -k gazebo/worlds/person_follow.sdf
gz sim -r -s --headless-rendering gazebo/worlds/person_follow.sdf
```

Use the same unique `GZ_PARTITION` in separate shells used to inspect or
control that simulation; a separate private ROS domain is also needed when
bridging topics. Start a GUI separately only if the machine has a display.
Headless OGRE2 rendering support depends on the machine's graphics drivers.

The model `track_fly_drone` is an idealized sensor rig with gravity disabled
and direct body-frame FLU `gz.msgs.Twist` control on
`/track_fly/drone/cmd_vel`. It is not PX4 SITL, rotor dynamics, or a calibrated
aircraft. Its collision proxy is a fixed cylinder centered on the body, radius
0.55 m and height 0.16 m, enclosing the rendered body, arms and rotor discs.
This proxy does not model moving propellers or guarantee physical clearance;
simulated planner and command checks need clearance at least as large as the
proxy plus any desired margin. Gazebo's VelocityControl retains its most recent command, so the
simulation controller must enforce a watchdog and send zero on stale input or
shutdown. The sensor data and ground-truth odometry are simulation-only:

| Gazebo topic | Meaning |
| --- | --- |
| `/track_fly/rgbd/image`, `/depth_image`, `/camera_info`, `/points` | RGB-D camera outputs; suffixes follow `/track_fly/rgbd` |
| `/track_fly/lidar`, `/track_fly/lidar/points` | Idealized 360-degree multi-layer GPU lidar and points |
| `/track_fly/overview/image` | Fixed 960×540 evaluation camera, 10 Hz; not a perception or control input |
| `/track_fly/ground_truth/odometry` | Simulated model pose and velocity, with world frame `track_fly_world` and child `base_link` |

The RGB-D sensor has a 640×480 pinhole view at translation (0.22, 0, 0) m
from `base_link`, with its viewing axis pitched **16° downward**. Its declared
optical frame is `camera_color_optical_frame`. The body-from-optical TF composes
the same positive Ry(16°) sensor pitch with the optical-axis convention
(x right, y down, z forward); rendering, RGB-D projection and the sampled FOV
diagnostic use that same mount. This is a simulated mount, not a verified
D435i mounting calibration on the physical drone. At a 2.4 m body stand-off,
the illustrative 1.9 m head and ground contact fit at camera heights 1.5–2.0 m,
including the initial spawn and nominal 1.7 m following height. At the allowed
1.4 m minimum, a tall person's head can clip the upper edge; RGB-only ranging
rejects edge-clipped detections. See [the image-only contract](../docs/rgb-only-person-tracking.md).
The simulated lidar is at (0, 0, 0.1) m and
uses a regular scan pattern and an idealized 0.01 m minimum range, with the
rig's own visuals masked from the lidar, so its current map cell can be
observed without carving UNKNOWN. It is not a Livox driver or a MID-360 sensor
model. It has 33 vertical samples across −0.35 to +0.35 radians, including
a horizontal beam for the experimental 2-D map. With 360 horizontal samples
this produces 11,880 genuine simulated rays per scan. At 3 m, adjacent vertical
beams are approximately 0.066 m apart, compared with 0.26 m for the previous
nine-layer profile. In workstation run 37 it reduced the recorded stale actor
voxels that blocked run 36, and the drone passed the first straight leg; a
later stale-map hold remained. This is partial prototype evidence, not a
MID-360 or Orin Nano measurement. It does not observe outside
the same vertical field of view. The simulated lidar uses a
visibility mask that excludes the rig's own visuals while retaining default
world geometry; this does not change collisions, the overview camera, or
validate a physical LiDAR mount or occlusion model.

The scene contains 25 static cylindrical posts, each with matching visual and
collision geometry, radius 0.22 m and height 2.6 m. Their centers form five
columns at x=3, 5, 7, 9, 11 m and five rows at y=−4, −2, 0, 2, 4 m. Nominal
openings between surfaces are 1.56 m. The walking actor holds at (3.4, 1) m for
the first four seconds, then traverses a 236-second looping serpentine path
through centerlines y=±1 m and crossings x=4, 6, 8, 10 m. Its scripted waypoint
segments stay at least 1 m from every pillar center. With tension-1 position
interpolation, the maximum designed actor-origin speed is 0.225 m/s; measure
the live Gazebo motion separately. This geometric assertion
does not establish collision behavior of the animated mesh or moving vehicle.
The fixed overview camera is at (6, −13, 11) m, with pitch 0.70 rad and yaw
π/2, and covers the pillar grid. The walking actor follows the scripted course;
its ground-truth trajectory must remain evaluation-only. Actors are rendered
animated geometry; their collision and lidar behavior must be verified before
using this scene to assess physical obstacle avoidance.

The scene alone does not provide a detector, tracking selection, SUPER bridge,
supervisor, flight control, or closed-loop behavior. Test real image detection,
sensor timing and frames, obstacle avoidance and target reacquisition before
making claims about following performance.
