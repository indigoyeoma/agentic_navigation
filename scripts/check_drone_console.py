#!/usr/bin/env python3
"""Read-only check of the drone console (console v2, drone_vla/console_v2) from agentic_nav's side.

  bash scripts/ros_env.sh venv/bin/python scripts/check_drone_console.py            # 6 s look at domain 0
  bash scripts/ros_env.sh venv/bin/python scripts/check_drone_console.py --lidar    # the MID-360 is required too
  bash scripts/ros_env.sh venv/bin/python scripts/check_drone_console.py --lab      # the lab console instead (~/console,
                                              # docker console-console-1; off by default, only when asked for)
  bash scripts/ros_env.sh venv/bin/python scripts/check_drone_console.py --lab --save-calibration

It reports which drivers the console runs, who owns the flight controller (on this drone: the console's own MAVROS,
on this Jetson, over USB), whether that MAVROS would take agentic_nav's live setpoints, the camera, pose and LiDAR
rates agentic_nav would actually receive here, and anything else on the graph that can command the drone. It only
subscribes and asks the graph; it publishes nothing and changes nothing in the console.

--save-calibration (with --lab) stores what the lab console's RealSense driver publishes about itself (colour and depth camera_info,
the static TF tree with the factory extrinsics) in config/drone_console/, which --source console_bag uses to align
recorded depth. Exit code 1 if something a shadow test needs is missing (the camera, its depth; MAVROS with --need-mavros;
the LiDAR with --lidar)."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
COL = {"ok": "\033[32m", "warn": "\033[33m", "fail": "\033[31m", "info": "\033[36m"}
RESET = "\033[0m"


class Rate:
    def __init__(self):
        self.t = []

    def tick(self, *_):
        self.t.append(time.time())

    def hz(self):
        t = [x for x in self.t if x > time.time() - 4.0]
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) >= 2 and t[-1] > t[0] else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--duration", type=float, default=6.0)
    ap.add_argument("--ns", default="/mavros")
    ap.add_argument("--lidar", action="store_true", help="agentic_nav will run with --lidar: the MID-360 is required")
    ap.add_argument("--need-mavros", action="store_true", help="a missing MAVROS is a failure (the field test)")
    ap.add_argument("--save-calibration", action="store_true", help="write config/drone_console/*.yaml")
    ap.add_argument("--lab", action="store_true", help="check the lab console instead of console v2")
    args = ap.parse_args()
    if args.save_calibration and not args.lab:
        ap.error("--save-calibration reads the lab console's RealSense driver: add --lab (console v2 has no RealSense)")
    if os.environ.get("ROS_LOCALHOST_ONLY") == "1":
        print("note: ROS_LOCALHOST_ONLY=1 in this shell")
    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image, PointCloud2
    from geometry_msgs.msg import PoseStamped
    from tf2_msgs.msg import TFMessage

    from agentic_nav import drone_console as dc
    kind = "lab" if args.lab else dc.console_kind()
    lab = kind == "lab"
    rclpy.init()
    mon = dc.DroneConsoleMonitor(args.ns, period_s=1.0, kind=kind).start()
    node = rclpy.create_node("agentic_nav_console_check", enable_rosout=False, start_parameter_services=False)
    rates = {k: Rate() for k in ("color", "depth", "pose", "lidar")}
    ns = args.ns.rstrip("/")
    node.create_subscription(CompressedImage if lab else Image, dc.topic("color", ns, kind), rates["color"].tick,
                             qos_profile_sensor_data, raw=True)
    if lab:
        node.create_subscription(CompressedImage, dc.topic("depth", ns, kind), rates["depth"].tick,
                                 qos_profile_sensor_data, raw=True)
    node.create_subscription(PoseStamped, dc.topic("pose", ns, kind), rates["pose"].tick, qos_profile_sensor_data, raw=True)
    node.create_subscription(PointCloud2, dc.topic("lidar", ns, kind), rates["lidar"].tick, qos_profile_sensor_data, raw=True)
    calib = {"color": None, "depth": None, "tf": {}}
    if args.save_calibration:
        node.create_subscription(CameraInfo, f"{ns}/realsense/color/camera_info",
                                 lambda m: calib.__setitem__("color", m), qos_profile_sensor_data)
        node.create_subscription(CameraInfo, f"{ns}/realsense/depth/camera_info",
                                 lambda m: calib.__setitem__("depth", m), qos_profile_sensor_data)
        latched = QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)

        def on_tf(m):
            for t in m.transforms:
                calib["tf"][t.child_frame_id] = t
        node.create_subscription(TFMessage, f"{ns}/tf_static", on_tf, latched)
    t_end = time.time() + args.duration
    while time.time() < t_end:
        rclpy.spin_once(node, timeout_sec=0.1)
    mon.graph = mon.poll_graph()
    rows = mon.rows(link_kind="mavros", link_mode="shadow", lidar_enabled=args.lidar)
    hz = {k: r.hz() for k, r in rates.items()}

    def add(name, status, value, hint=""):
        rows.append({"name": name, "status": status, "value": value, "hint": hint})
    if lab:
        add("Camera (compressed)", "ok" if hz["color"] >= 10 and hz["depth"] >= 10 else ("warn" if hz["color"] > 0 else "fail"),
            f"colour {hz['color']:.1f} Hz, depth {hz['depth']:.1f} Hz", "what --source ros receives; the console runs 15 fps")
    else:
        add("Camera (USB)", "ok" if hz["color"] >= 8 else ("warn" if hz["color"] > 0 else "fail"),
            f"colour {hz['color']:.1f} Hz of 10", "systemctl --user status usb-camera")
        add("Camera depth", "fail", "console v2's USB camera has no depth",
            "--source ros needs colour + aligned depth (a RealSense driver): the stack cannot run from console v2's camera alone")
    if mon.graph["publishers"].get("pose"):
        add("Pose", "ok" if hz["pose"] >= 20 else ("warn" if hz["pose"] >= 10 else "fail"), f"{hz['pose']:.1f} Hz",
            "needs >= 20 Hz: raise SRn_POSITION / SRn_EXTRA1 on the CubeOrange+ port")
    if mon.graph["publishers"].get("lidar"):
        add("LiDAR received", "ok" if hz["lidar"] >= 8 else "warn",
            f"{hz['lidar']:.1f} Hz of 10 Hz" + (" (the MID-360's scans)" if lab else " (the voxel world)"),
            "frames lost over UDP: sudo bash sudo_setup.sh --udp-buffers")
    print(f"drone console check ({'lab console' if lab else 'console v2'}), ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '0')}, {args.duration:.0f} s")
    color = sys.stdout.isatty()
    worst = 0
    for r in rows:
        st = r["status"]
        tag = f"{COL[st]}{st.upper():4}{RESET}" if color else f"{st.upper():4}"
        print(f"  [{tag}] {r['name']:<20} {r['value']}")
        if r.get("hint") and st != "ok":
            print(f"         {'':<20} -> {r['hint']}")
        fatal = st == "fail" and (r["name"].startswith("Camera") or (args.need_mavros and r["name"] in ("MAVROS", "Pose"))
                                  or (args.lidar and "LiDAR" in r["name"]))
        worst = max(worst, 1 if fatal else 0)
    if args.save_calibration:
        save_calibration(calib, ROOT / "config" / "drone_console")
    node.destroy_node()
    mon.stop()
    rclpy.try_shutdown()
    return worst


def save_calibration(calib, out: Path):
    import yaml
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    for key in ("color", "depth"):
        m = calib[key]
        if m is None:
            print(f"  no {key} camera_info received: not saved")
            continue
        d = {"image_width": int(m.width), "image_height": int(m.height), "frame_id": m.header.frame_id,
             "camera_matrix": {"rows": 3, "cols": 3, "data": [float(v) for v in m.k]},
             "distortion_model": m.distortion_model,
             "distortion_coefficients": {"rows": 1, "cols": len(m.d), "data": [float(v) for v in m.d]},
             "rectification_matrix": {"rows": 3, "cols": 3, "data": [float(v) for v in m.r]},
             "projection_matrix": {"rows": 3, "cols": 4, "data": [float(v) for v in m.p]},
             "captured_from": "the drone console's realsense2_camera", "captured_at": stamp}
        (out / f"{key}_camera_info.yaml").write_text(yaml.safe_dump(d, sort_keys=False))
        print(f"  saved {out / (key + '_camera_info.yaml')}")
    if calib["tf"]:
        items = [{"parent": t.header.frame_id, "child": c,
                  "translation_m": [t.transform.translation.x, t.transform.translation.y, t.transform.translation.z],
                  "rotation_xyzw": [t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z,
                                    t.transform.rotation.w]} for c, t in sorted(calib["tf"].items())]
        (out / "tf_static.yaml").write_text(yaml.safe_dump({"captured_from": "the drone console's /mavros/tf_static",
                                                            "captured_at": stamp, "transforms": items}, sort_keys=False))
        print(f"  saved {out / 'tf_static.yaml'} ({len(items)} transforms)")
    else:
        print("  no static TF received: not saved")


if __name__ == "__main__":
    sys.exit(main())
