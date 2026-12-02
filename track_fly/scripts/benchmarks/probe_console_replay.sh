#!/usr/bin/env bash
# Replay a lab-console recording (real D435i + MID-360 + MAVROS) through the CURRENT shadow
# stack on a private ROS domain, probe it passively for 70 s, then stop only that stack.
# Nothing is commanded: the shadow stack only displays its proposal.
#
#   scripts/benchmarks/probe_console_replay.sh <results dir> [bag (default ~/console/data/bags/test_1)] [domain (63)] [port (8100)]
#
# Summarize with: python3 scripts/benchmarks/probe_analyze.py <results dir>/replay.probe.json --wall-stamps
# (replayed stamps keep the recording's capture-to-recorder delay, about 100 ms on test_1).
set -uo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
results=${1:?usage: probe_console_replay.sh <results dir> [bag] [domain] [port]}
bag=${2:-$HOME/console/data/bags/test_1}
domain=${3:-63}
port=${4:-8100}
mkdir -p "$results"
set +u; source /opt/ros/humble/setup.bash; source "$HOME/track_fly_ws/native/install/setup.bash"; set -u
export ROS_DOMAIN_ID=$domain OPENBLAS_NUM_THREADS=1
start=$(date +%s.%N)
setsid ros2 launch track_fly shadow.launch.py console:=replay console_bag:="$bag" dashboard_port:="$port" \
    > "$results/replay.launch.log" 2>&1 &
launch=$!
sleep 25
python3 "$here/latency_probe.py" 70 "$results/replay.probe.json" --cpu-match track_fly --since "$start" \
    > "$results/replay.probe.log" 2>&1
for p in state.json camera.jpg map.jpg; do
  for _ in $(seq 1 20); do
    curl -s -o /dev/null -m 3 -w "$p %{http_code} %{time_total} %{size_download}\n" "http://127.0.0.1:$port/$p"
    sleep .2
  done
done > "$results/replay.http.log"
kill -INT -- -"$launch" 2>/dev/null
sleep 8
kill -TERM -- -"$launch" 2>/dev/null
