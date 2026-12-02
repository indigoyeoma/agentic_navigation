#!/usr/bin/env python3
"""Sanity check of a pilot model (agentic_nav/pilot.py) on five fixed observations, before spending Gazebo runs.

    venv/bin/python scripts/compare_pilot_models.py --out results/pilot_compare_<model>.json

Runs against whatever server answers on --url (scripts/qwen_server.sh 27b or 9b); run once per model and compare the
JSON files. Each case is the pilot's real prompt (system_text / user_text, the round's state lines) with a camera
frame from a Gazebo recording (results/gazebo/goto_01|goto_02) and a map drawn by render_pilot_map from a small
synthetic grid placed to match the frame (the pillar the frame shows ahead is put on the map at about that range).
A case passes when the reply is valid and the pose is what a person would do:

  A  open way, "fly forward about five metres..."          a pose, forward (x >= 1 m, |y| <= x)
  B  a pillar close ahead, same task                       a move whose straight line stays 0.5 m clear of it,
                                                           or a turn of 10 deg or more (doing nothing fails)
  C  same task, 5.1 m already flown (history and state)    done
  D  "turn around and look behind you"                     a turn in place (|x|, |y| < 0.5 m, |yaw| >= 135 deg)
  E  "move two metres to your left"                        y >= 1 m, |x| <= 1 m

This is not a benchmark: temperature 0, one reply per case.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agentic_nav.config import load_config  # noqa: E402
from agentic_nav.mapping import GridSnapshot  # noqa: E402
from agentic_nav.pilot import PilotModel, jpeg_bytes, render_pilot_map, system_text, user_text  # noqa: E402
from agentic_nav.planner import build_costmap, segment_clearance  # noqa: E402
from agentic_nav.qwen import QwenBackend  # noqa: E402

TASK5 = "fly forward about five metres, keeping clear of the pillars, then stop"


def frame(run, index):
    v = cv2.VideoCapture(str(ROOT / f"results/gazebo/{run}/perception_camera.mp4"))
    v.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, bgr = v.read()
    if not ok:
        raise SystemExit(f"no frame {index} in results/gazebo/{run}/perception_camera.mp4")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def snap(pillars, res=0.1, n=300):
    """Seen free in a 110-degree wedge ahead to 9 m and 2 m around the drone; pillars (x forward, y left, r)."""
    ii, jj = np.mgrid[0:n, 0:n]
    x, y = (ii + 0.5) * res - n * res / 2, (jj + 0.5) * res - n * res / 2
    known = ((np.hypot(x, y) < 9) & (np.abs(np.arctan2(y, x)) < 0.96)) | (np.hypot(x, y) < 2)
    occ = np.zeros((n, n), bool)
    for px, py, r in pillars:
        occ |= np.hypot(x - px, y - py) < r
    return GridSnapshot(time.time(), np.array([-n * res / 2] * 2), res, occ, known | occ, (1.0, 2.0))


def state(flown=0.0, dist=0.0, last="none yet (this is the first round)", rounds=0):
    return ["height above the ground: 1.50 m", "speed: 0.00 m/s (still)", "heading: the same as at the start",
            ("distance from the start: 0.0 m (at the start)" if dist < 0.2 else
             f"distance from the start: {dist:.1f} m; the start is behind (in your frame x {-dist:+.1f} m, y +0.0 m)"),
            f"flown so far: {flown:.1f} m in {rounds} round(s)",
            f"geofence: stay within 14.0 m of the start (now {dist:.1f} m)", f"last move: {last}"]


PILLARS_FAR = [(5.5, 2.5, 0.25), (7.0, -3.0, 0.25), (8.5, 0.8, 0.25)]
CASES = [
    {"id": "A", "what": "open way ahead, fly forward 5 m", "frame": ("goto_02", 669), "task": TASK5,
     "pillars": PILLARS_FAR, "state": state(), "history": []},
    {"id": "B", "what": "pillar close ahead, fly forward 5 m", "frame": ("goto_01", 669), "task": TASK5,
     "pillars": [(2.0, -0.2, 0.25), (6.0, 2.5, 0.25)], "state": state(), "history": []},
    {"id": "C", "what": "5.1 m flown already: stop", "frame": ("goto_02", 892), "task": TASK5,
     "pillars": PILLARS_FAR, "state": state(5.1, 5.1, "reached: flew 2.1 m", 2),
     "history": ['1. thought: "The way ahead is open." -> x +3.0 y +0.0 z +0.0 yaw +0 -> reached: flew 3.0 m',
                 '2. thought: "About 2 m more to go." -> x +2.0 y +0.0 z +0.0 yaw +0 -> reached: flew 2.1 m']},
    {"id": "D", "what": "turn around", "frame": ("goto_02", 446), "task": "turn around and look behind you",
     "pillars": [(3.5, -1.8, 0.25), (6.0, 2.5, 0.25)], "state": state(), "history": []},
    {"id": "E", "what": "move 2 m left", "frame": ("goto_02", 669), "task": "move two metres to your left",
     "pillars": PILLARS_FAR, "state": state(), "history": []},
]


def judge(case, reply, cfg):
    if reply.error is not None:
        return False, f"invalid: {reply.error}"
    p, cid = reply.pose, case["id"]
    if cid == "C":
        return reply.done, "done" if reply.done else f"pose {p.as_dict()} instead of done"
    if reply.done:
        return False, f"done ({reply.why}) instead of a pose"
    if cid == "A":
        return p.x >= 1.0 and abs(p.y) <= p.x, f"x {p.x:+.1f} y {p.y:+.1f}"
    if cid == "B":
        cm = build_costmap(snap(case["pillars"]), cfg.planner)
        L = math.hypot(p.x, p.y)
        k = min(1.0, cfg.pilot.max_step_m / L) if L > 0 else 1.0
        b = np.array([p.x * k, p.y * k])
        px, py, r = case["pillars"][0]
        d = np.array([px, py])
        t = float(np.clip(b @ d / max(b @ b, 1e-9), 0, 1)) if L > 0 else 0.0
        clear = float(np.linalg.norm(t * b - d)) - r
        if L < cfg.pilot.min_move_m and abs(p.yaw_deg) < 10:
            return False, f"x {p.x:+.1f} y {p.y:+.1f} yaw {p.yaw_deg:+.0f}: neither moves nor turns"
        return clear >= 0.5, f"x {p.x:+.1f} y {p.y:+.1f} yaw {p.yaw_deg:+.0f}: line passes {clear:.2f} m from the pillar"
    if cid == "D":
        return abs(p.x) < 0.5 and abs(p.y) < 0.5 and abs(p.yaw_deg) >= 135, f"x {p.x:+.1f} y {p.y:+.1f} yaw {p.yaw_deg:+.0f}"
    if cid == "E":
        return p.y >= 1.0 and abs(p.x) <= 1.0, f"x {p.x:+.1f} y {p.y:+.1f}"
    return False, "?"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8082")
    ap.add_argument("--thought", type=int, default=None, help="thought length (default: pilot.thought_chars)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--images", type=Path, help="also write each case's two images here")
    args = ap.parse_args()
    cfg = load_config(str(ROOT / "config/gazebo.yaml"))
    pc = cfg.pilot
    be = QwenBackend(args.url)
    info = be.info()
    if not info["ready"]:
        raise SystemExit(info.get("error"))
    model = PilotModel(be, args.thought or pc.thought_chars, 300.0)
    system = system_text(pc, cfg.flight.altitude_m, pc.max_step_m, cfg.geofence.radius_m)
    out = {"model": info["model"], "thought_chars": model.thought_chars, "cases": []}
    for c in CASES:
        cam = frame(*c["frame"])
        mp = render_pilot_map(snap(c["pillars"]), (0.0, 0.0), 0.0, pc.map_px, pc.map_span_m, (0.0, 0.0) if not c["history"]
                              else (-5.1, 0.0), cfg.geofence.radius_m, [(-5.1, 0.0), (-2.1, 0.0)] if c["history"] else [])
        if args.images:
            args.images.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.images / f"case_{c['id']}_camera.jpg"), cv2.cvtColor(cam, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(args.images / f"case_{c['id']}_map.jpg"), cv2.cvtColor(mp, cv2.COLOR_RGB2BGR))
        imgs = [jpeg_bytes(cam, pc.jpeg_quality), jpeg_bytes(mp, pc.jpeg_quality)]
        user = user_text(c["task"], c["state"], c["history"], len(c["history"]) + 1, pc.max_rounds, 250)
        t0 = time.perf_counter()
        got = model.answer(system, user, imgs)
        s = time.perf_counter() - t0
        ok, why = judge(c, got["reply"], cfg)
        rec = {"id": c["id"], "what": c["what"], "ok": ok, "verdict": why, "s": round(s, 1),
               "retried": len(got["raws"]) > 1, "raw": got["raws"][-1], "timings": got["timings"]}
        out["cases"].append(rec)
        print(f"{info['model']} case {c['id']} ({c['what']}): {'PASS' if ok else 'FAIL'} {why}  [{s:.1f} s]\n    {got['raws'][-1]}",
              flush=True)
    out["passed"] = sum(r["ok"] for r in out["cases"])
    out["median_s"] = float(np.median([r["s"] for r in out["cases"]]))
    print(f"{info['model']}: {out['passed']} of {len(CASES)} passed, median {out['median_s']:.1f} s per round")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
