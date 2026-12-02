#!/usr/bin/env bash
# Builds the project's ROS 2 workspace (ros_ws/) from this folder alone: track_fly and track_fly_drivers (symlinks
# to track_fly/src/), FAST_LIO (the pinned commit with track_fly/patches/fast-lio-cc3c9e8-track-fly.patch),
# vision_msgs, and SUPER (hku-mars/SUPER at the pinned commit with Track Fly's patch series from track_fly/patches,
# in the order of track_fly/docs/gazebo-follow-controller.md; packages mars_quadrotor_msgs, rog_map, super_planner,
# Release). Nothing is taken from ~/track_fly_ws. About 10 minutes the first time; safe to run again (sources
# already fetched and patched are left as they are, and colcon rebuilds what changed).
#   bash setup_ros_ws.sh                       # everything
#   bash setup_ros_ws.sh --packages-select track_fly    # extra arguments go to colcon build
#   SUPER_URL=/path/to/a/SUPER/clone bash setup_ros_ws.sh    # fetch SUPER from a local clone (no network)
#   bash setup_ros_ws.sh --with-gazebo         # also the ROS 2 <-> Gazebo Harmonic bridge (ros_gz at 856e319, about
#                                              # 15 minutes more), for track_fly/scripts/run_gazebo.sh. Gazebo
#                                              # Harmonic itself is a system package (track_fly/docs/jetson-setup.md)
set -eo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
gazebo=0
if [[ "${1:-}" == "--with-gazebo" ]]; then gazebo=1; shift; fi
patches="$here/track_fly/patches"

# Third-party sources (not in git): fetched at their pinned commits on the first run.
fetch() {   # fetch <dir> <url> <commit>
    local dir=$1 url=$2 commit=$3
    [[ -d "$dir/.git" ]] && return 0
    git init -q "$dir"
    git -C "$dir" remote add origin "$url"
    git -C "$dir" fetch -q --depth 1 origin "$commit"
    git -C "$dir" checkout -q FETCH_HEAD
    git -C "$dir" submodule update --init --recursive --depth 1
}
src="$here/ros_ws/src"
mkdir -p "$src"
[[ -e "$src/track_fly" ]] || ln -s ../../track_fly/src/track_fly "$src/track_fly"
# Native C++ drivers and the C++/CUDA Livox adapter (a copy of Track Fly's, in this folder)
[[ -e "$src/track_fly_drivers" ]] || ln -s ../../track_fly/src/track_fly_drivers "$src/track_fly_drivers"
fetch "$src/vision_msgs" https://github.com/ros-perception/vision_msgs.git 5f35e557cfb5e085ac5c6dc0210c5736c2c362f7
if [[ ! -d "$src/FAST_LIO/.git" ]]; then
    fetch "$src/FAST_LIO" https://github.com/hku-mars/FAST_LIO.git cc3c9e8b1469b33b8072764d6db2348ed6dc597f
    git -C "$src/FAST_LIO" apply "$patches/fast-lio-cc3c9e8-track-fly.patch"
fi

# SUPER, the 3-D planner Track Fly's follower steers (planner.backend super). The patch series is applied once,
# into a fresh checkout; a marker file says it is complete (a half-patched tree is removed and fetched again).
SUPER_COMMIT=2ad3419c127a617c6d7df6925e81a14175a9c096
SUPER_SERIES=(
    super-2ad3419-respect-sim-clock.patch
    super-2ad3419-gazebo-trajectory-generation.patch
    super-2ad3419-gazebo-goal-commit.patch
    super-2ad3419-gazebo-visibility-follow-on.patch
    super-2ad3419-gazebo-target-yaw-follow-on.patch
    super-2ad3419-gazebo-command-stream-follow-on.patch
    super-2ad3419-gazebo-visibility-weight-follow-on.patch
    super-2ad3419-gazebo-yaw-acquisition-follow-on.patch
    super-2ad3419-gazebo-backup-integrated-diagnostic.patch
    super-2ad3419-gazebo-backup-remove-duplicate.patch
    super-2ad3419-rog-exact-stamp-follow-on.patch
    super-2ad3419-rog-exact-sync-diagnostics-follow-on.patch
    super-2ad3419-rog-free-ray-follow-on.patch
    super-2ad3419-gazebo-visibility-speed-follow-on.patch
    super-2ad3419-goal-receipt-diagnostics-follow-on.patch
    super-2ad3419-gazebo-planar-height-follow-on.patch
    super-2ad3419-gazebo-measured-rebase-follow-on.patch
    super-2ad3419-gazebo-planar-astar-follow-on.patch
    super-2ad3419-rebase-start-recovery-follow-on.patch
    super-2ad3419-real-time-follow-on.patch
)
super="$src/SUPER"
if [[ -d "$super" && ! -f "$super/.track_fly_patched" ]]; then
    echo "SUPER: $super is not a completely patched checkout; fetching it again"
    rm -rf "$super"
fi
if [[ ! -d "$super" ]]; then
    echo "SUPER: fetching ${SUPER_URL:-https://github.com/hku-mars/SUPER.git} at $SUPER_COMMIT"
    if [[ -d "${SUPER_URL:-}" ]]; then
        # a local clone: its history must contain the pinned commit (its working tree is not used)
        git clone -q --no-checkout "$SUPER_URL" "$super"
        git -C "$super" checkout -q "$SUPER_COMMIT"
    else
        fetch "$super" "${SUPER_URL:-https://github.com/hku-mars/SUPER.git}" "$SUPER_COMMIT"
    fi
    [[ "$(git -C "$super" rev-parse HEAD)" == "$SUPER_COMMIT" ]] || { echo "SUPER is not at $SUPER_COMMIT" >&2; exit 1; }
    git -C "$super" apply "$patches/super-2ad3419-jazzy-gcc13.patch"
    (cd "$super" && bash scripts/select_ros_version.sh ROS2 >/dev/null)
    for patch in "${SUPER_SERIES[@]}"; do
        exclude=()
        # its CMake hunk refers to a test target no patch creates (it only adds test executables)
        [[ "$patch" == super-2ad3419-gazebo-planar-height-follow-on.patch ]] && exclude=(--exclude=super_planner/CMakeLists.txt)
        git -C "$super" apply "${exclude[@]}" "$patches/$patch"
    done
    # only the planner, its map and its messages are built (not SUPER's simulators and mission planner)
    for skip in mission_planner mars_uav_sim/marsim_render mars_uav_sim/perfect_drone_sim; do
        touch "$super/$skip/COLCON_IGNORE"
    done
    echo "$SUPER_COMMIT + ${#SUPER_SERIES[@]} patches from track_fly/patches" > "$super/.track_fly_patched"
fi

# The Gazebo bridge (simulation only): no arm64 binaries exist for Humble + Harmonic.
if (( gazebo )) && [[ ! -d "$src/ros_gz/.git" ]]; then
    fetch "$src/ros_gz" "${ROS_GZ_URL:-https://github.com/gazebosim/ros_gz.git}" 856e319ee4da713609b3f6e58c74ac8db7662482
    for d in ros_gz ros_gz_image ros_gz_point_cloud ros_gz_sim_demos ros_ign ros_ign_bridge ros_ign_gazebo \
             ros_ign_gazebo_demos ros_ign_image ros_ign_interfaces test_ros_gz_bridge; do
        [[ -d "$src/ros_gz/$d" ]] && touch "$src/ros_gz/$d/COLCON_IGNORE"
    done                                         # only the bridge and gz-sim's launch helpers are used
fi
export GZ_VERSION=harmonic

source /opt/ros/humble/setup.bash
cd "$here/ros_ws"
# MAKEFLAGS: super_planner's translation units need about 2 GB each; the model server shares this memory.
MAKEFLAGS="${MAKEFLAGS:--j4}" colcon build --symlink-install --parallel-workers 2 \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF "$@"
echo "built. Use:  source $here/env.sh"
