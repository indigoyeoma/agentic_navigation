#!/usr/bin/env bash
# Every automated test of the project: the core (scripts/run_tests.sh, about 5 min) and Track Fly
# (track_fly/run_tests.sh, about 3 min). Nothing here touches the drone's ROS graph or the autopilot.
set -uo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$here"
mkdir -p logs
bash scripts/run_tests.sh > logs/tests_core.log 2>&1; core=$?
bash track_fly/run_tests.sh > logs/tests_track_fly.log 2>&1; tf=$?
echo "core:      $(grep -E '^Ran [0-9]+ tests' logs/tests_core.log | tr '\n' ' ') $(grep -cE '^OK' logs/tests_core.log) of 2 groups OK (exit $core)"
echo "track_fly: $(tail -n 1 logs/tests_track_fly.log) (exit $tf)"
exit $(( core || tf ))
