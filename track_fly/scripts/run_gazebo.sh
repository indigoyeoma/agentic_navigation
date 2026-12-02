#!/usr/bin/env bash
# The drone's own launch file, flown in Gazebo (simulation only; see run_gazebo.py).
#   scripts/run_gazebo.sh <new-output-dir> [--course evasion] [--gui] [--launch-arg standoff_m:=4] ...
#   scripts/analyze_gazebo.py <output-dir>
# Prerequisites (once): docs/jetson-setup.md (Gazebo Harmonic, ros_gz, SUPER and track_fly in ~/track_fly_ws/native).
# Inside Agentic_Navigation (this folder is its track_fly/), its own workspace is used instead (bash setup_ros_ws.sh
# --with-gazebo there), and nothing of ~/track_fly_ws.
set -eo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
[[ $# -ge 1 ]] || { echo "usage: run_gazebo.sh <new-output-dir> [options]" >&2; exit 2; }
source /opt/ros/humble/setup.bash
if [[ -f "$repo/../ros_ws/install/setup.bash" && -f "$repo/../setup_ros_ws.sh" ]]; then
    source "$repo/../ros_ws/install/setup.bash"                 # Agentic_Navigation's workspace
    helpers="$repo/../ros_ws/build/gz_helpers"
else
    ws=${TRACK_FLY_WS:-$HOME/track_fly_ws}
    source "$ws/native/install/setup.bash"
    helpers="$ws/gz-helpers"
fi
command -v gz >/dev/null || { echo "Gazebo Harmonic is not installed (docs/jetson-setup.md)" >&2; exit 1; }
plugin="$helpers/actor_truth"
[[ -f "$plugin/CMakeCache.txt" ]] ||
    cmake -S "$repo/gazebo/plugins/actor_truth" -B "$plugin" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$plugin" -j4 >/dev/null
exec /usr/bin/python3 "$repo/scripts/run_gazebo.py" "$@" --actor-truth-plugin-dir "$plugin"
