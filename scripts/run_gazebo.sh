#!/usr/bin/env bash
# The pre-deployment check in Gazebo (simulation only; see scripts/run_gazebo.py):
#   bash scripts/run_gazebo.sh <new-output-dir> --mission goto_point --point 7 1.9
#   bash scripts/run_gazebo.sh <new-output-dir> --mission instruction --instruction "fly to the second pillar"
#   bash scripts/run_gazebo.sh <new-output-dir> --mission pilot --instruction "fly forward about five metres" --gui
#   venv/bin/python scripts/analyze_gazebo.py <output-dir>
# Prerequisites (once): Gazebo Harmonic (track_fly/docs/jetson-setup.md, step 4), bash setup_ros_ws.sh --with-gazebo,
# the venv (setup_env.sh) and models/track_fly/yolov8n.onnx. Everything else comes from this folder.
set -eo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
[[ $# -ge 1 ]] || { echo "usage: bash scripts/run_gazebo.sh <new-output-dir> --mission goto_point --point E N" >&2; exit 2; }
[[ -f "$here/ros_ws/install/setup.bash" ]] || { echo "build the workspace first: bash setup_ros_ws.sh --with-gazebo" >&2; exit 1; }
command -v gz >/dev/null || { echo "Gazebo Harmonic is not installed (track_fly/docs/jetson-setup.md)" >&2; exit 1; }
set +u
source /opt/ros/humble/setup.bash
source "$here/ros_ws/install/setup.bash"
ros2 pkg prefix ros_gz_bridge >/dev/null 2>&1 || { echo "the Gazebo bridge is not built: bash setup_ros_ws.sh --with-gazebo" >&2; exit 1; }
unset AGENTIC_NAV_ALLOW_LIVE
exec /usr/bin/python3 "$here/scripts/run_gazebo.py" "$@"
