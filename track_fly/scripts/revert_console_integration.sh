#!/usr/bin/env bash
# Undo the lab console integration of 5 November 2026 (docs/console-integration.md).
#
#   scripts/revert_console_integration.sh            dry run: show what would happen
#   scripts/revert_console_integration.sh --apply    restore / remove the files
#
# Added files are removed and changed files restored from the snapshot taken just
# before the work (~/track_fly_ws/baseline/repo_2026-11-05_pre_console/), but only
# when a file is still exactly as the integration left it (SHA-256 below). A file
# edited since is reported and left alone. Nothing outside this repository is
# touched; the lab console (~/console) never was. Afterwards rebuild:
#   cd ~/track_fly_ws/native && colcon build --packages-select track_fly --symlink-install
set -euo pipefail
cd "$(dirname "$0")/.."
SNAPSHOT="${SNAPSHOT:-$HOME/track_fly_ws/baseline/repo_2026-11-05_pre_console}"
APPLY=0; [ "${1:-}" = "--apply" ] && APPLY=1
MANIFEST=(
  "new 8c7ca32d4288c51a7dd332ec6a164decda0b787531b3610f4be9cde849654a87 src/track_fly/track_fly/mcap_bag.py"
  "new a50ab069aef5e48d430ac87bb91aec6feb5184fd048756be2529fe89ce4ea7c3 src/track_fly/track_fly/console.py"
  "new 458f73df802f4c4bfeffcfa06ce9b8354c9421c228240e0d4194cec1b1362bbf src/track_fly/track_fly/console_health.py"
  "new 5dd0e2febc56f9d224f1a14cb9d595345c6c9714b384ef8834b270be6cb8c328 src/track_fly/track_fly/mount_estimate.py"
  "new 31cb6285bbd2ad1614e151b0a335c9b7d030d32dbcb66d12643f6ebdb0dd7a26 src/track_fly/track_fly/ros_console_link.py"
  "new 4a0689813b48ddbb8d5955ec06fe5df5f3776b99e07c8cbcad1b37bbd1201e21 src/track_fly/track_fly/ros_console_replay.py"
  "new ddeb2def50e7dc3f56f3688d0c02cb3e2fb19773886975e66a8905b73f93aa27 src/track_fly/track_fly/ros_mount_estimate.py"
  "new d0a573fcdd8ef8b4c26d71e401decbdb341aff64fbf9c49db4e21283d9df44fc src/track_fly/config/console_d435i_color_camera_info.yaml"
  "new 3fa0e614380e8ba533835eab36f976c2b01ad99f4fb490bb62a327ab674dcf75 src/track_fly/config/console_tf_static.yaml"
  "new c5801184b75b02a56e3a6dd5eee598e002fce636ed07f5259974f94a0994980f src/track_fly/config/console_test_1_mounts.yaml"
  "new d8c4e29976515c935965c0f94be195a10826f9642e6b5e69be8b23971ab9d1d8 src/track_fly/test/test_console_integration.py"
  "new ac150044d2674178a6f99fd523b064a649dcf176879a6bc621d1f21293c65b62 docs/console-integration.md"
  "mod ccd820d498c1410539bd0cdcfc314d9d7cfc3ba4723ab8315aaa73de3aedb09e src/track_fly/launch/shadow.launch.py"
  "mod 248efad37ea98f5f3399afa92684c29d6ec05b9002d1b2790aae6bb3870e1049 src/track_fly/setup.py"
  "mod 38d675e2c2b06b52bf256f55c7514760bf8b779aec46ebc0cbe16053c066c532 src/track_fly/test/test_shadow_launch.py"
  "mod b31712ebaa9bc7d15840c594a26a4d2d40f6689c04bdb4df6ee2b35d14e3945c src/track_fly/track_fly/ros_dashboard.py"
  "mod 1d2c9c9d66e1d42711f5bc76e508070e29cffe16caea0b77680b289383e4cd40 src/track_fly/track_fly/dashboard_page.py"
  "mod 369f8c148a1db80646f8e3f1cc33779b1d7cc701f42b440ada0c455cd54ca0fb docs/field-test.md"
  "mod 75eabae57dfac71be958a761a2a6758dfe91a7ac0cb530b0210dd3d9d817ba3e docs/shadow-mode.md"
  "mod 7ebf254e9d0125537e587ed4b2f393c0fbbd9fa52bee51b57e73669b4dbf6dc1 docs/RESUME.md"
  "mod d2a060a5e0e7f30693e037ce67f04e20901c74d24e37b85485533fddbc001782 README.md"
)
[ -d "$SNAPSHOT" ] || { echo "snapshot $SNAPSHOT not found" >&2; exit 1; }
skipped=0
for entry in "${MANIFEST[@]}"; do
  read -r kind hash path <<<"$entry"
  if [ ! -e "$path" ]; then echo "already gone      $path"; continue; fi
  if [ "$(sha256sum "$path" | cut -d' ' -f1)" != "$hash" ]; then
    echo "EDITED SINCE, kept $path"; skipped=$((skipped+1)); continue
  fi
  if [ "$kind" = new ]; then
    echo "remove            $path"; [ $APPLY = 1 ] && rm -- "$path"
  else
    echo "restore           $path"; [ $APPLY = 1 ] && cp -p -- "$SNAPSHOT/$path" "$path"
  fi
done
echo "remove            scripts/revert_console_integration.sh (this script)"
if [ $APPLY = 1 ]; then
  rm -- "$0"
  echo "done; $skipped file(s) kept because they changed. Rebuild track_fly (see the top of this script)."
else
  echo "dry run; rerun with --apply. $skipped file(s) would be kept because they changed."
fi
