#!/usr/bin/env python3
"""Measure the MID-360's yaw on the airframe against the depth camera (read-only, needs the drone console's topics).

  bash scripts/ros_env.sh venv/bin/python scripts/calibrate_lidar_camera.py

Stand the drone still with structure in front of it (walls, posts, furniture 1-7 m away: a bare floor cannot fix yaw).
It collects LiDAR points and a median depth image for --seconds, projects the LiDAR points into the camera at every
candidate yaw, and counts how many land on the depth image. Roll and pitch come from the LiDAR's IMU, or lidar.mount_*
when it is silent. Yaw and the sideways offset trade off against each other when the overlapping structure is mostly
floor, so it prints the whole range of yaws that fit about as well: trust that range, not the single best value.
The offset it finds is relative to camera.mount_xyz; measure the offset itself with a tape."""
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

from agentic_nav.config import load_config  # noqa: E402
from agentic_nav.geometry import CameraModel, rpy_to_R  # noqa: E402
from agentic_nav.lidar import ImuGravity, mount_tilt_from_up, parse_cloud  # noqa: E402


def capture(cfg, seconds):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu, PointCloud2

    from agentic_nav.camera import RosCameraSource
    from agentic_nav.console_bag import decode_imu, decode_pointcloud2
    c = cfg.camera
    source = RosCameraSource(c.ros_color_topic, c.ros_depth_topic, c.ros_info_topic, width=c.ros_width,
                             transport=c.ros_transport).start()
    node = rclpy.create_node("agentic_nav_calibrate_lidar_camera", enable_rosout=False, start_parameter_services=False)
    raw, imu = [], ImuGravity(window_s=2.0, max_age_s=1.0)

    def on_imu(data):
        m = decode_imu(data)
        imu.offer(m["accel"], m["gyro"])
    node.create_subscription(PointCloud2, cfg.lidar.topic, raw.append, qos_profile_sensor_data, raw=True)
    node.create_subscription(Imu, cfg.lidar.imu_topic, on_imu, qos_profile_sensor_data, raw=True)
    depth, seq = [], -1
    t_end = time.time() + seconds
    while time.time() < t_end:
        rclpy.spin_once(node, timeout_sec=0.01)
        f = source.latest()
        if f is not None and f.seq != seq:
            seq = f.seq
            depth.append(f.depth.copy())
    gravity, K = imu.gravity(), source.K
    source.stop()
    node.destroy_node()
    rclpy.try_shutdown()
    if not raw or not depth:
        raise SystemExit(f"got {len(raw)} clouds and {len(depth)} depth frames: is the drone console publishing?")
    clouds = []
    for data in raw:
        m = decode_pointcloud2(data)
        clouds.append(parse_cloud(m["fields"], m["height"], m["width"], m["point_step"], m["row_step"], m["data"],
                                  m["is_bigendian"]))
    return np.concatenate(clouds).astype(float), np.median(np.stack(depth), axis=0).astype(float), K, gravity


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--tol-m", type=float, default=0.08, help="a LiDAR point agrees if it is this close to the depth image")
    ap.add_argument("--config", action="append")
    ap.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(*(args.config or []), overrides=args.set)
    P, D, K, gravity = capture(cfg, args.seconds)
    r = np.linalg.norm(P, axis=1)
    P = P[(r > cfg.lidar.min_range_m) & (r < cfg.camera.max_depth_m + 1.0)]
    if len(P) > 150000:
        P = P[np.random.default_rng(0).choice(len(P), 150000, replace=False)]
    up, state = gravity if gravity is not None else (None, "none")
    if state == "moving":
        raise SystemExit("the LiDAR's IMU shows the drone moving: stand it still and run this again")
    cam = CameraModel.from_cfg(K, cfg.camera)

    def tilts(yaw_rad):
        if up is not None:
            return mount_tilt_from_up(up, yaw_rad=yaw_rad)
        return math.radians(cfg.lidar.mount_pitch_deg), math.radians(cfg.lidar.mount_roll_deg)

    def score(yaw_deg, xy):
        y = math.radians(yaw_deg)
        pitch, roll = tilts(y)
        t = np.array([xy[0], xy[1], cfg.lidar.mount_xyz[2]])
        pc = (P @ rpy_to_R(roll, pitch, y).T + t - cam.t_body_cam) @ cam.R_body_cam
        u, v, front = cam.project(pc)
        ok = front & (u >= 0) & (u < cam.width - 1) & (v >= 0) & (v < cam.height - 1)
        d = D[np.rint(v[ok]).astype(int), np.rint(u[ok]).astype(int)]
        val = (d > cfg.camera.min_depth_m) & (d < cfg.camera.max_depth_m)
        if np.count_nonzero(val) < 200:
            return 0.0
        return float((np.abs(pc[ok, 2][val] - d[val]) < args.tol_m).mean())

    # the offset is unknown here: use the camera's position as the starting guess for the coarse sweep
    start = (float(cam.t_body_cam[0]), float(cam.t_body_cam[1]))
    sweep = [(score(a, start), a) for a in range(-180, 180, 5)]
    best_s, best_yaw = max(sweep)
    print("coarse yaw sweep, best four:", ", ".join(f"{a:+d} deg: {s:.2f}" for s, a in sorted(sweep, reverse=True)[:4]))
    if best_s < 0.3:
        raise SystemExit("no yaw matches the depth image well: is there structure in front of the drone and the camera mount right?")
    grid = [(score(y, (x, s)), float(y), float(x), float(s))
            for y in np.arange(best_yaw - 8.0, best_yaw + 8.01, 1.0)
            for x in np.arange(start[0] - 0.3, start[0] + 0.301, 0.05)
            for s in np.arange(start[1] - 0.3, start[1] + 0.301, 0.05)]
    grid.sort(reverse=True)
    top = [g for g in grid if g[0] >= 0.95 * grid[0][0]]
    print(f"best: score {grid[0][0]:.3f} at yaw {grid[0][1]:+.1f} deg, body x {grid[0][2]:+.2f} y {grid[0][3]:+.2f} m")
    print(f"yaws that fit within 5% of the best: {min(g[1] for g in top):+.1f} .. {max(g[1] for g in top):+.1f} deg, "
          f"x {min(g[2] for g in top):+.2f} .. {max(g[2] for g in top):+.2f}, y {min(g[3] for g in top):+.2f} .. {max(g[3] for g in top):+.2f}")
    print(f"tilt: {'the LiDAR IMU' if up is not None else 'lidar.mount_* (no IMU)'}")
    print("use a round value inside that range for lidar.mount_yaw_deg, and a tape for lidar.mount_xyz")


if __name__ == "__main__":
    main()
