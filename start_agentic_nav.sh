#!/usr/bin/env bash
# Starts the whole stack: Track Fly's ROS nodes (the spine: validated pose, LiDAR, person tracking, follower)
# and the navigation core (map, planner, missions, agent, gate, console), as two user services.
#
#   bash start_agentic_nav.sh flight   # on the drone: the autopilot's pose, FAST-LIO2 beside it (compared, not used)
#   bash start_agentic_nav.sh lio      # no GPS / no autopilot position: FAST-LIO2 is the pose (indoors: 0.2 m voxels)
#   bash start_agentic_nav.sh bench    # parked on the bench: a fixed pose, camera and LiDAR live
#   ... [-- extra arguments for scripts/run_nav.py]      e.g.  -- --config config/outdoor_field.yaml
#   TRACK_FLY_ARGS="standoff_m:=6.0 lio_voxel_m:=0.5" bash start_agentic_nav.sh flight     # extra launch arguments
#   TRACK_FLY_ARGS="lidar:=none" bash start_agentic_nav.sh bench     # the LiDAR unpowered: camera-only map, and the
#                                                                    # console says the LiDAR is off, not missing
#
# The planner is SUPER, in Track Fly (the only one since 30 November 2026; the 2-D grid planner was removed): a 3-D
# voxel map, A* and a smooth trajectory, planned over the whole altitude band. A mission or the agent names WHERE
# (x, y; the goal's height is the mission altitude for now); SUPER plans HOW; every step still goes through this
# stack's reflex and gate. Track Fly starts with goal_source:=external (the missions' and the agent's goals only)
# and person_pipeline:=false (no YOLO detector, person ranging or tracker: since 1 December 2026 YOLO belongs to
# yolo_fast_livo_UAV, and follow_person is not offered here), max_speed_m_s:=0.5 and this stack's altitude band
# (scripts/super_band.py). Without a person detector Track Fly measures no people, so the gate's 2 m keep-out
# around people has nothing to act on: a person is only an obstacle in the map (README, "No YOLO").
#
# LIVE COMMANDING IS UNAVAILABLE: --live is refused. SUPER plans through space its map has not seen, and commanding
# with it has not been approved; there is no other planner to go live with. The live code paths (fc_link.py, the
# gate, the console's commanding switch) are kept, unused.
#
# Before flying, check the whole chain in Gazebo: bash scripts/run_gazebo.sh (README, "Check in Gazebo before flying").
#
# Console:        http://127.0.0.1:8096/     (everything: camera, map, missions, the agent's view, who is followed)
# Track Fly's own dashboard: http://127.0.0.1:8097/ (its tracker and follower in detail)
#
# SHADOW unless --live: every setpoint is computed, checked and shown (and published under /agentic_nav), never sent.
# Track Fly publishes no setpoints at all. Both read the lab console's topics (camera, LiDAR, MAVROS) on ROS
# domain 0. The one message shadow mode causes to reach the flight controller is a telemetry request (its position
# and attitude at 30 Hz, forgotten at reboot; link.request_rates_hz=0 turns it off).
#
# LIVE (flight profile only, --live, typed confirmation or AGENTIC_NAV_ALLOW_LIVE=1 when not on a terminal):
# setpoints go to the autopilot as velocity commands through the console's MAVROS, and only while
#   the console's "Commanding" switch is ON (it starts OFF: until you press it, live shows what it would send),
#   the drone is armed, in GUIDED and in the air by the autopilot's own report (never on the ground, while taking
#   off or landing: arming, take-off and choosing GUIDED stay the pilot's or the lab console's; GUIDED is not on the
#   X6's RC mode switch), the pose is fresh at 10 Hz or more, and the gate passes.
# The pilot's RC mode switch always wins: moving it to any other position (LOITER) ends the mission for good.
#
# Keep the vehicle still for the first two seconds in the lio and flight profiles: FAST-LIO2 takes gravity and
# the gyroscope bias from them.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
profile="${1:-}"
[[ $# -gt 0 ]] && shift
[[ "${1:-}" == "--" ]] && shift
case "$profile" in
    flight) tf_args=(console:=live vehicle:=ardupilot lio:=shadow) ;;
    lio)    tf_args=(console:=live vehicle:=lio lio_voxel_m:=0.2) ;;
    bench)  tf_args=(console:=live vehicle:=bench bench_z:=1.0) ;;
    *) echo "usage: bash start_agentic_nav.sh flight|lio|bench [-- run_nav.py arguments]"; exit 2 ;;
esac
for a in "$@"; do
    if [[ "$a" == "--live" ]]; then
        echo "refused: --live. Live commanding is unavailable: every route is planned by SUPER (in Track Fly), which"
        echo "plans through space its map has not seen, and commanding with SUPER has not been approved. There is no"
        echo "other planner. Run without --live: everything is computed, checked and shown, nothing is sent."
        exit 2
    fi
done
if false; then                                  # the live start-up, kept for when commanding is approved again
    if [[ "$profile" != "flight" ]]; then
        echo "--live only with the flight profile (the autopilot's own pose; FAST-LIO2's frame is not the autopilot's)"; exit 2
    fi
    echo "LIVE: agentic_nav will be able to send velocity commands to the drone through the console's MAVROS."
    echo "      They go out only while the console's Commanding switch is ON (it starts OFF), the drone is armed,"
    echo "      in GUIDED and in the air, and every check passes. The pilot's mode switch always wins."
    if [[ "${AGENTIC_NAV_ALLOW_LIVE:-}" != "1" ]]; then
        if [[ -t 0 ]]; then
            read -r -p "Type LIVE to start in live mode (anything else: nothing is started): " answer
            [[ "$answer" == "LIVE" ]] || { echo "not started"; exit 2; }
            export AGENTIC_NAV_ALLOW_LIVE=1
        else
            echo "not on a terminal: set AGENTIC_NAV_ALLOW_LIVE=1 to start live"; exit 2
        fi
    fi
fi
[[ -f "$here/ros_ws/install/setup.bash" ]] || { echo "build the ROS workspace first: bash setup_ros_ws.sh"; exit 1; }
spine_unit=agentic-nav-spine
if systemctl --user is-active --quiet "$spine_unit"; then
    echo "$spine_unit already running (bash stop_agentic_nav.sh first)"; exit 0
fi
systemctl --user reset-failed "$spine_unit" 2>/dev/null || true
mkdir -p "$here/logs"
log="$here/logs/agentic-nav-spine.log"
# shellcheck disable=SC2206
extra=(${TRACK_FLY_ARGS:-})
# Track Fly's altitude band = this stack's (the gate's): SUPER plans only heights the gate lets through.
# shellcheck disable=SC2207
band=($(env -u PYTHONPATH "$here/venv/bin/python" "$here/scripts/super_band.py" "$@")) ||
    { echo "could not read the altitude band from the configuration"; exit 1; }
tf_args+=(goal_source:=external person_pipeline:=false max_speed_m_s:=0.5 "${band[@]}")
echo "starting Track Fly ($profile, planner SUPER): ${tf_args[*]} ${extra[*]:-}"
systemd-run --user --unit "$spine_unit" --collect --property=StandardOutput=append:"$log" \
    --property=StandardError=append:"$log" --working-directory="$here" --property=KillSignal=SIGINT \
    bash -c "source '$here/env.sh' && export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0} && exec ros2 launch track_fly shadow.launch.py \
        mounts_file:='$here/track_fly/src/track_fly/config/vehicle_mounts.yaml' ${tf_args[*]} ${extra[*]:-}"
# the pose must be there before the core starts (the core waits for its camera itself)
echo -n "waiting for /track_fly/vehicle/odometry "
ok=0
for _ in $(seq 1 45); do
    if ! systemctl --user is-active --quiet "$spine_unit"; then
        echo; echo "Track Fly stopped; last lines of $log:"; tail -n 15 "$log"; exit 1
    fi
    if bash -c "source '$here/env.sh' && ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0} timeout 4 ros2 topic echo --once /track_fly/vehicle/status std_msgs/msg/String" >/dev/null 2>&1; then
        ok=1; break
    fi
    echo -n "."
done
echo
[[ $ok == 1 ]] || echo "WARNING: no /track_fly/vehicle/status yet (see $log); starting the core anyway"
core_args=(--link spine --source ros)
if [[ " ${extra[*]:-} " == *" lidar:=none "* ]]; then
    core_args+=(--set spine.lidar=false)         # nothing to integrate: the console shows the LiDAR as off, not as a fault
fi
exec bash "$here/start_nav.sh" "${core_args[@]}" "$@"
