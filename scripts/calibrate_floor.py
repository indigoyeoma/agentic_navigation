#!/usr/bin/env python3
"""Estimate the RealSense mounting from the floor: camera height, pitch and roll.

Put the drone on flat, level ground with open floor in the lower half of the camera view, then run

    venv/bin/python scripts/calibrate_floor.py                 # opens the RealSense (USB)
    bash scripts/ros_env.sh venv/bin/python scripts/calibrate_floor.py --source ros
                                  # reads the drone console's RealSense topics when the console owns the camera

It fits a plane to the floor with RANSAC over ~10 frames and prints the camera's height above the
floor and its pitch (positive = looking down) and roll relative to that plane, plus the config lines
to use (camera.mount_pitch_down_deg / mount_roll_deg, and link.bench_pose_xyz for bench runs).
The result is saved to results/calibration/floor_<time>.json."""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentic_nav import durable  # noqa: E402
from agentic_nav.bench import fit_floor  # noqa: E402  (the stack levels the bench pose with the same fit)
from agentic_nav.camera import RealSenseSource, RosCameraSource  # noqa: E402
from agentic_nav.config import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--source", choices=["auto", "realsense", "ros"], default="auto",
                    help="auto: ros if a realsense2_camera_node runs (it owns the camera), else realsense")
    args = ap.parse_args()
    cfg = load_config()
    source = args.source
    if source == "auto":
        busy = subprocess.run(["pgrep", "-f", "realsense2_camera_node"], capture_output=True).returncode == 0
        source = "ros" if busy else "realsense"
    if source == "ros":
        c = cfg.camera
        src = RosCameraSource(c.ros_color_topic, c.ros_depth_topic, c.ros_info_topic, width=c.ros_width,
                              transport=c.ros_transport).start()
    else:
        src = RealSenseSource().start()
    print(f"camera source: {source} (ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', 'unset')})" if source == "ros"
          else "camera source: RealSense (USB)", flush=True)
    rng = np.random.default_rng(0)
    res = []
    seq = -1
    try:
        for _ in range(args.frames):
            f = src.wait_newer(seq, 3.0)
            seq = f.seq
            r = fit_floor(f.depth, f.K, rng)
            if r is not None:
                res.append(r)
            time.sleep(0.1)
    finally:
        src.stop()
    if not res:
        raise SystemExit("no floor plane found: the lower half of the view must show open, flat floor")
    n = np.mean([r[0] for r in res], 0)
    n /= np.linalg.norm(n)
    d = float(np.median([r[1] for r in res]))
    inl = float(np.median([r[2] for r in res]))
    # optical frame: x right, y down, z forward. Up = -n... n points up (toward -y when level).
    height = abs(d)                                         # distance from the camera centre to the plane
    pitch_down = math.degrees(math.atan2(n[2], n[1]))       # floor normal tilted toward +z = camera looks down
    # a camera rolled right-side-down by phi sees 'up' as (-sin phi, -cos phi, 0), so n = (sin phi, cos phi, 0);
    # positive = right side down, the same sense as camera.mount_roll_deg (rotation about forward +x)
    roll = math.degrees(math.atan2(n[0], n[1]))
    body_z = height - cfg.camera.mount_xyz[2]
    out = {"time": time.strftime("%F %T"), "source": source, "frames_used": len(res), "floor_inlier_fraction": round(inl, 3),
           "camera_height_m": round(height, 3), "pitch_down_deg": round(pitch_down, 2), "roll_deg": round(roll, 2),
           "normal_optical": np.round(n, 4).tolist(),
           "suggested_config": {"camera.mount_pitch_down_deg": round(pitch_down, 1),
                                "camera.mount_roll_deg": round(roll, 1),
                                "link.bench_pose_xyz": [0.0, 0.0, round(body_z, 3)]}}
    path = ROOT / "results" / "calibration" / f"floor_{time.strftime('%Y%m%d_%H%M%S')}.json"
    durable.write_json(path, out)
    print(f"camera {height:.3f} m above the floor, pitched down {pitch_down:.1f} deg, roll {roll:.1f} deg "
          f"({len(res)} frames, {inl:.0%} floor inliers)")
    print("suggested overrides:", " ".join(f"--set {k}={v}" for k, v in out["suggested_config"].items()))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
