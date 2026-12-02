#!/usr/bin/env python3
"""Run the Agentic Navigation stack with its console on http://127.0.0.1:8096/.

  # bench, on the parked drone: RealSense + Molmo2 + YOLO, nothing is commanded (default)
  venv/bin/python scripts/run_nav.py
  # simulation: Gazebo only, with the real launch file (track_fly/scripts and scripts/run_gazebo.sh); the Python
  # simulator and ArduPilot SITL were removed on 30 November 2026
  # on the drone: poses from MAVROS on the NUC, proposals published on /agentic_nav/* (shadow)
  venv/bin/python scripts/run_nav.py --link mavros
  # replay a recording
  venv/bin/python scripts/run_nav.py --source replay --replay results/runs/<date>/<run>/recording
  # the camera as published on ROS by the drone console's realsense2_camera node (it owns the device)
  venv/bin/python scripts/run_nav.py --source ros --link mavros
  # ... plus the drone console's Livox MID-360 in the 3D map (measure the mount first: scripts/calibrate_lidar.py)
  venv/bin/python scripts/run_nav.py --source ros --link mavros --lidar
  # a drone-console recording (~/console/data/bags/<name>): colour, depth, LiDAR, MAVROS poses if recorded
  venv/bin/python scripts/run_nav.py --source console_bag --bag ~/console/data/bags/test_1 --lidar \
      --config config/console_test_1.yaml

Options: --mission goto_object --target "red box" starts a mission right away; --no-vlm/--no-detector
turn layers off; --record saves RGB-D +
poses; --set section.key=value overrides config/default.yaml; --config adds a YAML on top; --lidar adds the
MID-360 (DRONE_CONSOLE.md); --no-drone-console skips watching the drone console (agentic_nav/drone_console.py)."""
from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from pathlib import Path

# numpy's OpenBLAS pool busy-waits when several threads call it (perception, control, camera, tracker):
# 11 threads, ~6.5 cores burnt for nothing (measured 647% -> 60% CPU, same rates). Must be set before numpy loads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "models" / ".ultralytics"))
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

from agentic_nav.config import load_config  # noqa: E402


def _start_camera(args, cfg, link):
    """The live RealSense: opened directly (--source realsense) or read from the drone console's ROS topics
    (--source ros). Waits up to --camera-wait s for the first frame; on failure stops what build() already
    started (the MAVROS link's ROS threads, left running, made the process abort with "terminate called without
    an active exception") and exits with the camera's diagnosis instead of a traceback."""
    from agentic_nav.camera import RealSenseSource, RosCameraSource
    from agentic_nav.drone_console import console_processes
    if args.source == "realsense" and console_processes().get("drivers", {}).get("RealSense"):
        if link is not None:
            link.stop()
        raise SystemExit("--source realsense: a realsense2_camera node (the drone console's) owns the RealSense. Only one "
                         "program can stream it, and a second one probing it over USB can disturb its stream. Use "
                         "--source ros to read that node's topics (start_nav.sh and flight_test.sh pick it by themselves).")
    wait = float(getattr(args, "camera_wait", None) or 20.0)    # build() callers with their own Namespace
    try:
        if args.source == "realsense":
            return RealSenseSource(cfg.camera.width, cfg.camera.height, cfg.camera.fps).start(wait_s=wait)
        c = cfg.camera
        return RosCameraSource(c.ros_color_topic, c.ros_depth_topic, c.ros_info_topic, width=c.ros_width,
                               transport=c.ros_transport).start(timeout=wait)
    except RuntimeError as exc:
        if link is not None:
            link.stop()
        raise SystemExit(f"camera: {exc}") from None


def build(args):
    """Construct (cfg, source, link, backend, detector, tracker) from the command line."""
    overrides = list(args.set or [])
    if args.source == "replay" and not args.link:
        args.link = "replay"
    bag_poses = False
    if args.source == "console_bag":
        if not args.bag:
            raise SystemExit("--source console_bag needs --bag <recording dir>")
        from agentic_nav.console_bag import bag_topics, layout
        bag_poses = layout(bag_topics(args.bag)).pose is not None
        if not args.link:                    # recorded MAVROS poses, else the bench pose (link none)
            args.link = "replay" if bag_poses else "none"
    if args.lidar:
        overrides.append("lidar.enabled=true")
    if args.link:
        overrides.append(f"link.kind={args.link}")
    if args.url:
        overrides.append(f"link.url={args.url}")
    if args.live:
        overrides.append("link.mode=live")
    cfg = load_config(*(args.config or []), overrides=overrides)
    from agentic_nav.fc_link import make_link
    if cfg.link.kind == "replay" and not (args.source == "replay" or (args.source == "console_bag" and bag_poses)):
        raise SystemExit("--link replay only works with --source replay (or a console recording with MAVROS poses)")
    link = None if cfg.link.kind == "replay" else make_link(cfg, allow_live=args.live)
    if link is not None:
        link.start()

    if args.source in ("realsense", "ros"):
        source = _start_camera(args, cfg, link)
    elif args.source == "replay":
        from agentic_nav.camera import ReplaySource
        from agentic_nav.fc_link import ReplayLink
        if not args.replay:
            raise SystemExit("--source replay needs --replay <recording dir>")
        source = ReplaySource(args.replay, speed=args.replay_speed).start()
        if link is None:
            link = ReplayLink(source).start()
    elif args.source == "console_bag":
        from agentic_nav.console_bag import ConsoleBagPlayer
        from agentic_nav.lidar import BagLidarSource
        player = ConsoleBagPlayer(args.bag, speed=args.replay_speed, loop=args.bag_loop,
                                  lidar=BagLidarSource() if args.lidar else None)
        if args.lidar and player.layout.lidar is None:
            raise SystemExit(f"--lidar: {args.bag} has no LiDAR topic")
        if link is None:
            link = player.link
        source = player.frames.start()
        args._lidar = player.lidar
    else:
        raise SystemExit(f"unknown source {args.source}")
    if args.lidar and getattr(args, "_lidar", None) is None:     # live: the drone console's MID-360 topic
        from agentic_nav.lidar import RosLidarSource
        args._lidar = RosLidarSource(cfg.lidar.topic, cfg.lidar.scan_s, cfg.lidar.imu_topic).start()
    if not args.no_drone_console and args.source in ("ros", "realsense"):
        try:                                                  # needs rclpy (ros_env.sh / start_nav.sh provide it)
            from agentic_nav.drone_console import DroneConsoleMonitor
            args._drone_console = DroneConsoleMonitor(cfg.link.mavros_ns).start()
        except ImportError:
            print("note: rclpy not available, the drone console is not watched", flush=True)

    backend = None
    if not args.no_vlm:
        from agentic_nav.vlm import make_backend
        backend = make_backend(cfg.vlm)
        if not backend.info().get("ready"):
            print(f"WARNING: the {cfg.vlm.backend} server is not ready at {cfg.vlm.url} (missions that need it will "
                  "refuse to start)",
                  flush=True)
    detector = tracker = None
    if not args.no_detector:
        from agentic_nav.detector import make_detector
        try:
            detector, tracker = make_detector(cfg.detector, ROOT)
        except FileNotFoundError as exc:
            print(f"WARNING: {exc}; running without YOLO", flush=True)
    return cfg, source, link, backend, detector, tracker, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="realsense", choices=["realsense", "ros", "replay", "console_bag"],
                    help="ros: the RealSense as published by a running realsense2_camera node (the drone console's); "
                         "console_bag: a drone-console recording (--bag)")
    ap.add_argument("--bag", help="drone-console recording (rosbag2 MCAP directory) for --source console_bag")
    ap.add_argument("--bag-loop", action="store_true", help="--source console_bag: play the recording in a loop")
    ap.add_argument("--lidar", action="store_true",
                    help="add the drone console's Livox MID-360 to the 3D map (live topic, or the recording's)")
    ap.add_argument("--no-drone-console", action="store_true", help="do not watch the drone console (MAVROS owner, ...)")
    ap.add_argument("--camera-wait", type=float, default=20.0, metavar="S",
                    help="--source ros/realsense: wait this long for the first camera frame, saying every 5 s why it is "
                         "missing (flight_test.sh uses 180 s, time to restart the drone console's sensors)")
    ap.add_argument("--link", choices=["none", "mavlink", "mavros", "spine", "replay"],
                    help="spine: pose, LiDAR and person tracking from Track Fly's ROS nodes (start_agentic_nav.sh "
                         "starts them); the vehicle's own state and, with --live, the setpoints go through MAVROS")
    ap.add_argument("--url", help="MAVLink URL for --link mavlink (default tcp:127.0.0.1:5760)")
    ap.add_argument("--replay", help="recording directory for --source replay")
    ap.add_argument("--replay-speed", type=float, default=1.0)
    ap.add_argument("--no-vlm", action="store_true")
    ap.add_argument("--no-detector", action="store_true")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--mission", choices=["goto_object", "goto_point", "survey", "instruction", "pilot"])   # follow_person: yolo_fast_livo_UAV's
    ap.add_argument("--target", default="", help="goto_object: the object")
    ap.add_argument("--instruction", default="", help="--mission instruction or pilot: what to do, in words")
    ap.add_argument("--point", nargs=2, type=float, metavar=("EAST", "NORTH"))
    ap.add_argument("--no-approval", action="store_true", help="do not wait for the operator to approve goals")
    ap.add_argument("--config", action="append", help="extra YAML applied on top of config/default.yaml")
    ap.add_argument("--set", action="append", metavar="SECTION.KEY=VALUE")
    ap.add_argument("--port", type=int)
    ap.add_argument("--run-root", help="write the run's logs under this directory (default results/runs)")
    ap.add_argument("--console-host", help="127.0.0.1 (default: this Jetson only) or 0.0.0.0 (also other machines on the "
                                           "network, with an access token printed below)")
    ap.add_argument("--live", action="store_true",
                    help="refused since 30 November 2026: every route is planned by SUPER, and commanding with it "
                         "is not approved (see README)")
    args = ap.parse_args()
    if args.live:
        # The live code paths stay (fc_link.py, the gate, the console's commanding switch); starting them does not.
        from agentic_nav.stack import LIVE_REFUSED
        raise SystemExit("--live refused: " + LIVE_REFUSED)

    cfg, source, link, backend, detector, tracker, _ = build(args)
    from agentic_nav.console import serve
    from agentic_nav.mission import MissionSpec
    from agentic_nav.stack import NavStack
    lidar, watcher = getattr(args, "_lidar", None), getattr(args, "_drone_console", None)
    stack = NavStack(cfg, source, link, backend, detector, tracker, record=args.record or cfg.record.enabled,
                     tag=args.mission or "console", lidar=lidar, drone_console=watcher,
                     run_root=args.run_root).start()
    port = args.port or cfg.console.port
    httpd = serve(stack, port, args.console_host or cfg.console.host)
    print(f"agentic_nav ready: http://127.0.0.1:{port}/  (source {source.name}, link {link.kind}/{link.mode}, "
          f"YOLO {'on' if detector else 'off'}, VLM {'on' if backend else 'off'}, "
          f"LiDAR {stack.lidar.name if stack.lidar else 'off'}); logs in {stack.run_dir}", flush=True)
    for u in httpd.urls[1:]:
        print(f"console from another machine: {u}", flush=True)
    if args.mission:
        spec = MissionSpec(type=args.mission, target=args.target, instruction=args.instruction,
                           point_xy=list(args.point) if args.point else None,
                           require_approval=False if args.no_approval else None)
        stack.start_mission(spec)
    stop = {"flag": False}

    def on_signal(*_):
        stop["flag"] = True
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    while not stop["flag"]:
        time.sleep(0.2)
    print("stopping", flush=True)
    httpd.shutdown()
    stack.stop()
    source.stop()
    link.stop()
    for extra in (lidar, watcher):
        if extra is not None:
            extra.stop()


if __name__ == "__main__":
    main()
