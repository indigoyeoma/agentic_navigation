#!/usr/bin/env python3
"""Measure how the drone console's Livox MID-360 sits on the airframe, from gravity and the ground it sees.

Stand the drone still and level on open, flat ground (the LiDAR must see ground in every direction it can), then:

  bash scripts/ros_env.sh venv/bin/python scripts/calibrate_lidar.py               # the live /mavros/livox/lidar
  venv/bin/python scripts/calibrate_lidar.py --bag ~/console/data/bags/test_1       # a drone-console recording

Live, the MID-360's IMU gives lidar.mount_roll_deg / mount_pitch_deg (agentic_nav/lidar.py convention: Rz(yaw) Ry(pitch)
Rx(roll) on livox_frame) and says which way is up. A recording without IMU data uses the ground plane's normal, with
the upright or upside-down reading chosen once over all the clouds. Either way the ground plane in ~12 clouds gives
the LiDAR's height above the ground and a cross-check of the tilt. With --base-height-m (body origin above the ground
while standing) it also gives lidar.mount_xyz[2]. Yaw and the horizontal offset are not observable here: use
scripts/calibrate_lidar_camera.py and a tape. Read-only: this prints the values and writes nothing."""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from agentic_nav.lidar import ImuGravity, fit_ground_plane, mount_tilt_from_up, parse_cloud  # noqa: E402


def clouds_from_bag(path, topic, n):
    from agentic_nav.console_bag import decode_pointcloud2, iter_messages
    raw = [m.data for m in iter_messages(path, topics=[topic])]
    if not raw:
        raise SystemExit(f"{path} has no {topic}")
    pick = [raw[int(i)] for i in np.linspace(0, len(raw) - 1, min(n, len(raw)))]
    out = []
    for data in pick:
        m = decode_pointcloud2(data)
        out.append(parse_cloud(m["fields"], m["height"], m["width"], m["point_step"], m["row_step"], m["data"],
                               m["is_bigendian"]))
    return out


def clouds_live(topic, imu_topic, n, timeout):
    """(clouds, ImuGravity.gravity() over the last 2 s, or None if there is no IMU topic)."""
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu, PointCloud2

    from agentic_nav.console_bag import decode_imu, decode_pointcloud2
    rclpy.init()
    node = rclpy.create_node("agentic_nav_calibrate_lidar", enable_rosout=False, start_parameter_services=False)
    got, last = [], [0.0]
    imu = ImuGravity(window_s=2.0, max_age_s=1.0)

    def on_cloud(data):
        if time.time() - last[0] >= 0.4 and len(got) < n:      # spread the samples over a few seconds
            last[0] = time.time()
            m = decode_pointcloud2(data)
            got.append(parse_cloud(m["fields"], m["height"], m["width"], m["point_step"], m["row_step"], m["data"],
                                   m["is_bigendian"]))

    def on_imu(data):
        m = decode_imu(data)
        imu.offer(m["accel"], m["gyro"])
    node.create_subscription(PointCloud2, topic, on_cloud, qos_profile_sensor_data, raw=True)
    if imu_topic:
        node.create_subscription(Imu, imu_topic, on_imu, qos_profile_sensor_data, raw=True)
    t_end = time.time() + timeout
    try:
        while len(got) < n and time.time() < t_end:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        gravity = imu.gravity() if imu_topic else None
        node.destroy_node()
        rclpy.try_shutdown()
    if not got:
        raise SystemExit(f"no clouds on {topic} within {timeout:.0f} s (bash scripts/check_drone_console.py shows why)")
    return got, gravity


def ground_planes(clouds, hint):
    out = []
    for xyz in clouds:
        try:
            out.append(fit_ground_plane(xyz, hint, inlier_m=0.04))
        except ValueError:
            pass
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bag", help="drone-console recording (read only); default: the live topic")
    ap.add_argument("--topic", default="/mavros/livox/lidar")
    ap.add_argument("--imu-topic", default="/mavros/livox/imu", help="live only; empty: use the ground plane alone")
    ap.add_argument("--clouds", type=int, default=12)
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--yaw-deg", type=float, default=0.0, help="the mount's yaw (not observable here), default 0")
    ap.add_argument("--base-height-m", type=float, help="body origin above the ground while standing")
    args = ap.parse_args()
    gravity = None
    if args.bag:
        clouds = clouds_from_bag(args.bag, args.topic, args.clouds)
    else:
        clouds, gravity = clouds_live(args.topic, args.imu_topic, args.clouds, args.timeout)
    up, imu_state = gravity if gravity is not None else (None, "none")
    if imu_state == "moving":
        raise SystemExit("the LiDAR's IMU shows the drone moving: stand it still and run this again")
    if up is not None:
        planes = ground_planes(clouds, up)
    else:                                  # no gravity to say which way is up: one choice for all the clouds
        planes = max(ground_planes(clouds, (0.0, 0.0, 1.0)), ground_planes(clouds, (0.0, 0.0, -1.0)),
                     key=lambda ps: sum(p.inliers for p in ps))
    if not planes and up is None:
        raise SystemExit("no ground plane found in any cloud: the LiDAR must see open, flat ground")
    yaw = math.radians(args.yaw_deg)
    sets_from = None
    height = None
    if planes:
        normals = np.array([p.normal for p in planes])
        n = np.median(normals, axis=0)
        n /= np.linalg.norm(n)
        spread = np.degrees(np.arccos(np.clip(normals @ n, -1, 1)))
        height = float(np.median([p.height for p in planes]))
        print(f"ground: {len(planes)}/{len(clouds)} clouds show it; normals agree within {np.percentile(spread, 95):.2f} deg, "
              f"fit rms {np.median([p.rms for p in planes]) * 1000:.0f} mm")
        pitch, roll = mount_tilt_from_up(n, yaw_rad=yaw)
        print(f"ground: LiDAR {height:.3f} m above it, roll {math.degrees(roll):+.2f} deg, pitch {math.degrees(pitch):+.2f} deg")
        sets_from = (pitch, roll)
    else:
        print("ground: no plane found (the height and the cross-check are not available)")
    if up is not None:
        pitch, roll = mount_tilt_from_up(up, yaw_rad=yaw)
        print(f"IMU:    roll {math.degrees(roll):+.2f} deg, pitch {math.degrees(pitch):+.2f} deg (gravity over the last 2 s)")
        if planes:
            print(f"IMU vs ground: {math.degrees(math.acos(min(1.0, float(up @ n)))):.2f} deg apart")
        sets_from = (pitch, roll)
    pitch, roll = sets_from
    roll_d, pitch_d = math.degrees(roll), math.degrees(pitch)
    if abs(roll_d) > 90:
        print("the MID-360 is UPSIDE DOWN")
    sets = [f"lidar.mount_roll_deg={roll_d:.2f}", f"lidar.mount_pitch_deg={pitch_d:.2f}",
            f"lidar.mount_yaw_deg={args.yaw_deg:.2f}"]
    if args.base_height_m is not None and height is not None:
        sets.append(f"lidar.mount_xyz=[<x>,<y>,{height - args.base_height_m:.3f}]")
    print("use with run_nav.py / start_nav.sh:  " + "  ".join(f"--set {s}" for s in sets))
    print("(yaw and the x/y offset are not measured here; the vehicle was assumed level)")


if __name__ == "__main__":
    main()
