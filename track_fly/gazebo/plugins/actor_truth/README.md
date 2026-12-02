# Simulator actor pose for evaluation

This optional Gazebo Harmonic system publishes `/track_fly/evaluation/actor_pose`
for the single actor named `person`. The topic is strictly evaluation data and
must never be used by perception, tracking, or control. The default world does
not load this plugin. Build against the ROS Jazzy Gazebo vendor libraries:

```bash
source /opt/ros/jazzy/setup.bash
cmake -S gazebo/plugins/actor_truth -B /tmp/track-fly-actor-truth-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/track-fly-actor-truth-build -j2
```

Build verified with gz-sim 8.11.0, gz-plugin 2.0.4, gz-transport 13.5.0,
gz-msgs 10.3.2. For an isolated simulation experiment, add this plugin to a copy
of the world and prepend the build directory to `GZ_SIM_SYSTEM_PLUGIN_PATH`:

```xml
<plugin filename="libtrack_fly_actor_truth.so" name="track_fly::ActorTruth"/>
```

The bridge forwards `gz.msgs.Pose` to ROS `geometry_msgs/msg/PoseStamped`;
`scripts/record_gazebo_perception.py` records it. To audit an experiment:

```bash
python3 scripts/audit_gazebo_evaluation.py recording.json --world gazebo/worlds/person_follow.sdf
```

The plugin samples `components::WorldPose` set by the Gazebo rendering system
for the actor. This is necessary because SDF-scripted animation is calculated
in the renderer, and the normal dynamic pose broadcaster omits actors. The
message timestamp is the *sample* time, not the time the renderer computed the
pose; rendering is asynchronous and its lag is unknown. The root pose does not
capture the shape of the skinned body. Empty samples mean actor distance cannot
be measured. The audit pairs nearest sample timestamps with a bounded skew,
reports unpaired samples and sampling gaps, and calculates distances at samples
only. Its planar pillar metric subtracts the radius parsed from the simulator
collision proxy (currently 0.55 m), or an explicitly supplied radius. It records
the hashes of the provided world and model; use the same assets as the run.
None of these outputs certifies continuous clearance, actual body
clearance, collision absence, or physical flight safety.

Relevant upstream Gazebo Sim 8 implementation:
[RenderUtil actor world poses and ECM update](https://github.com/gazebosim/gz-sim/blob/gz-sim8/src/rendering/RenderUtil.cc),
[Sensors system ECM update](https://github.com/gazebosim/gz-sim/blob/gz-sim8/src/systems/sensors/Sensors.cc),
[SceneBroadcaster entity selection](https://github.com/gazebosim/gz-sim/blob/gz-sim8/src/systems/scene_broadcaster/SceneBroadcaster.cc).
