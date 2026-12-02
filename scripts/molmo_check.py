#!/usr/bin/env python3
"""Evidence that Molmo2 works, on the live camera: point at objects (one that is NOT there as a control), yes/no
questions (present and absent), one free question. Saves an annotated image and a JSON record.

  bash scripts/ros_env.sh venv/bin/python scripts/molmo_check.py                     # camera via the drone console
  bash scripts/ros_env.sh venv/bin/python scripts/molmo_check.py --targets "orange cone,car,person" --absent giraffe
  venv/bin/python scripts/molmo_check.py --source realsense                            # camera opened directly

Read the image: every point should sit on the named object; the absent object must get no point and a "No".
Output: results/molmo_checks/<time>.jpg and .json (works while the stack runs; it only reads the camera)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentic_nav import durable  # noqa: E402
from agentic_nav.config import load_config  # noqa: E402
from agentic_nav.vlm import make_molmo_backend, trim_repetition  # noqa: E402

COLOURS = [(0, 255, 255), (255, 0, 255), (0, 200, 0), (255, 128, 0), (0, 128, 255), (255, 255, 0)]


def grab_frame(source: str, cfg):
    if source == "auto":
        busy = subprocess.run(["pgrep", "-f", "realsense2_camera_node"], capture_output=True).returncode == 0
        source = "ros" if busy else "realsense"
    if source == "ros":
        from agentic_nav.camera import RosCameraSource
        c = cfg.camera
        src = RosCameraSource(c.ros_color_topic, c.ros_depth_topic, c.ros_info_topic, width=c.ros_width,
                              transport=c.ros_transport).start()
    else:
        from agentic_nav.camera import RealSenseSource
        src = RealSenseSource().start()
    try:
        time.sleep(0.5)
        return src.latest(), source
    finally:
        src.stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["auto", "ros", "realsense"], default="auto")
    ap.add_argument("--targets", default="chair,book,computer monitor,person",
                    help="comma-separated things that should be in view")
    ap.add_argument("--absent", default="giraffe", help="something that is surely NOT in view (control)")
    ap.add_argument("--question", default="What objects are closest to the camera? Answer briefly.")
    args = ap.parse_args()
    cfg = load_config()
    be = make_molmo_backend(cfg.vlm.molmo_url)
    info = be.info()
    if not info.get("ready"):
        raise SystemExit(f"Molmo2 server not ready at {cfg.vlm.molmo_url}: bash scripts/start_molmo.sh")
    f, source = grab_frame(args.source, cfg)
    img = cv2.cvtColor(f.color, cv2.COLOR_RGB2BGR)
    rec = {"time": time.strftime("%F %T"), "camera": source, "model": info.get("model"), "point": [], "yes_no": [],
           "question": None}
    targets = [t.strip() for t in args.targets.split(",") if t.strip()] + [args.absent]
    for i, target in enumerate(targets):
        t0 = time.time()
        r = be.point(f.color, target, mode="fast")
        pts = [(round(p["x"], 1), round(p["y"], 1)) for p in r.get("points", [])]
        absent = target == args.absent
        rec["point"].append({"target": target, "control_absent": absent, "points_px": pts, "s": round(time.time() - t0, 2)})
        print(f"point to {target!r}{' (control: not in view)' if absent else ''}: {len(pts)} point(s) {pts} "
              f"[{time.time() - t0:.1f} s]")
        col = COLOURS[i % len(COLOURS)]
        for x, y in pts:
            cv2.circle(img, (int(x), int(y)), 10, col, 3)
            for c, w in (((0, 0, 0), 3), (col, 1)):
                cv2.putText(img, target, (int(x) + 12, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, w)
    for target in (targets[0], args.absent):
        q = f"Is there a {target} in this image? Answer yes or no."
        t0 = time.time()
        a = be.ask(f.color, q, max_tokens=3)["text"].strip()
        rec["yes_no"].append({"question": q, "answer": a, "expected": "no" if target == args.absent else "yes",
                              "s": round(time.time() - t0, 2)})
        print(f"{q} -> {a!r} [{time.time() - t0:.1f} s]")
    t0 = time.time()
    a = trim_repetition(be.ask(f.color, args.question, max_tokens=60)["text"]).strip()
    rec["question"] = {"question": args.question, "answer": a, "s": round(time.time() - t0, 2)}
    print(f"{args.question} -> {' '.join(a.split())} [{time.time() - t0:.1f} s]")
    ok_absent = not rec["point"][-1]["points_px"] and rec["yes_no"][-1]["answer"].lower().startswith("no")
    ok_present = rec["yes_no"][0]["answer"].lower().startswith("yes")
    rec["summary"] = {"absent_control_passed": ok_absent, "present_yes": ok_present}
    out = ROOT / "results" / "molmo_checks" / time.strftime("%Y%m%d_%H%M%S")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.putText(img, f"Molmo2 check {rec['time']} ({source})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
    cv2.putText(img, f"Molmo2 check {rec['time']} ({source})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.imwrite(str(out) + ".jpg", img)
    durable.write_json(Path(str(out) + ".json"), rec)
    print(f"absent-object control {'PASSED' if ok_absent else 'FAILED'}; '{targets[0]}' present -> "
          f"{'Yes' if ok_present else 'not Yes'}")
    print(f"saved {out}.jpg (check that every point sits on its object) and {out}.json")
    return 0 if (ok_absent and ok_present) else 1


if __name__ == "__main__":
    sys.exit(main())
