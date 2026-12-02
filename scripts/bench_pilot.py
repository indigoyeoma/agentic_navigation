#!/usr/bin/env python3
"""How long one pilot round takes in the model on this machine (agentic_nav/pilot.py), at several thought lengths.

    venv/bin/python scripts/bench_pilot.py [--thought 60 300 600] [--repeats 3] [--out results/bench_pilot.json]

The observation is the pilot's own (system and user text from pilot.system_text / user_text, the camera image and
the heading-up map as JPEGs, as the mission sends them): camera frames from a Gazebo recording
(results/gazebo/*/perception_camera.mp4) and a map drawn from a synthetic grid with pillars. Needs the Qwen server
(scripts/qwen_server.sh). Prints, per thought length: prompt tokens, prompt seconds, reply tokens, decode tokens per
second, seconds per round; and the raw replies.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agentic_nav.config import load_config  # noqa: E402
from agentic_nav.mapping import GridSnapshot  # noqa: E402
from agentic_nav.pilot import PilotModel, jpeg_bytes, parse_reply, render_pilot_map, system_text, user_text  # noqa: E402
from agentic_nav.qwen import QwenBackend  # noqa: E402


def frames(n):
    vids = sorted(ROOT.glob("results/gazebo/*/perception_camera.mp4"))
    if not vids:
        raise SystemExit("no Gazebo recording to take camera frames from (results/gazebo/*/perception_camera.mp4)")
    v = cv2.VideoCapture(str(vids[-1]))
    total = int(v.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for k in range(n):
        v.set(cv2.CAP_PROP_POS_FRAMES, int(total * (0.2 + 0.6 * k / max(1, n - 1))))
        ok, bgr = v.read()
        if ok:
            out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return out


def snapshot():
    res, n = 0.1, 300
    occ = np.zeros((n, n), bool)
    known = np.zeros((n, n), bool)
    ii, jj = np.mgrid[0:n, 0:n]
    x, y = (ii + 0.5) * res - 15, (jj + 0.5) * res - 15
    known[(np.hypot(x, y) < 9) & (np.abs(np.arctan2(y, x)) < 0.9)] = True
    known[np.hypot(x, y) < 2] = True
    for px, py, r in ((4.0, 1.2, 0.3), (6.5, -1.5, 0.3), (8.0, 2.5, 0.3)):
        occ[np.hypot(x - px, y - py) < r] = True
    return GridSnapshot(time.time(), np.array([-15.0, -15.0]), res, occ & known | occ, known | occ, (1.0, 2.0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thought", nargs="+", type=int, default=[60, 300, 600])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--url", default="http://127.0.0.1:8082")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    cfg = load_config(str(ROOT / "config/gazebo.yaml"))
    pc = cfg.pilot
    be = QwenBackend(args.url)
    info = be.info()
    if not info["ready"]:
        raise SystemExit(info.get("error"))
    cams = frames(args.repeats)
    mp = render_pilot_map(snapshot(), (0.0, 0.0), 0.0, pc.map_px, pc.map_span_m, (0.0, 0.0), cfg.geofence.radius_m)
    system = system_text(pc, cfg.flight.altitude_m, pc.max_step_m, cfg.geofence.radius_m)
    state = ["height above the ground: 1.50 m", "speed: 0.00 m/s (still)", "heading: the same as at the start",
             "distance from the start: 0.0 m (at the start)", "flown so far: 0.0 m in 2 round(s)",
             "geofence: stay within 14.0 m of the start (now 0.0 m)", "last move: reached: flew 2.9 m"]
    hist = ['1. thought: "Open floor ahead with a pillar to the front left; fly forward." -> x +3.0 y +0.0 z +0.0 '
            'yaw +0 -> reached: flew 2.9 m'] * 2
    task = "fly forward about five metres, keeping clear of the pillars, then stop"
    results = {"model": info["model"], "image_px": {"camera": list(cams[0].shape[1::-1]), "map": [pc.map_px] * 2},
               "configs": []}
    for tc in args.thought:
        model = PilotModel(be, tc, 300.0)
        runs = []
        for k, cam in enumerate(cams):
            imgs = [jpeg_bytes(cam, pc.jpeg_quality), jpeg_bytes(mp, pc.jpeg_quality)]
            user = user_text(task, state, hist, 3, pc.max_rounds, 240)
            t0 = time.perf_counter()
            raw, tm = model.complete(model.messages(system, user, imgs))
            s = time.perf_counter() - t0
            rep = parse_reply(raw)
            runs.append({"s": round(s, 2), **tm, "thought_chars_written": len(rep.thought), "ok": rep.error is None,
                         "raw": raw})
            print(f"thought<= {tc:4d}  run {k + 1}: {s:5.1f} s  prompt {tm['prompt_tokens']} tok in "
                  f"{(tm['prompt_ms'] or 0) / 1000:.1f} s, reply {tm['completion_tokens']} tok at "
                  f"{tm['tokens_per_s'] or 0:.2f} tok/s  -> {raw[:160]}", flush=True)
        med = lambda key: statistics.median([r[key] for r in runs if r.get(key) is not None])  # noqa: E731
        results["configs"].append({"thought_chars": tc, "max_tokens": model.max_tokens, "runs": runs,
                                   "median_s": med("s"), "median_prompt_tokens": med("prompt_tokens"),
                                   "median_prompt_s": round(med("prompt_ms") / 1000, 2),
                                   "median_reply_tokens": med("completion_tokens"),
                                   "median_tokens_per_s": round(med("tokens_per_s"), 2)})
    print(json.dumps([{k: v for k, v in c.items() if k != "runs"} for c in results["configs"]], indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
