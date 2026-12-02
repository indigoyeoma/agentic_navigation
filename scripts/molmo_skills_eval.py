#!/usr/bin/env python3
"""Molmo2 capability tests for the planner role, on the live RealSense (bench, nothing moves).

  venv/bin/python scripts/molmo_skills_eval.py --tag lab_lights_on               # automatic tests
  venv/bin/python scripts/molmo_skills_eval.py --tag tape --only accuracy --scene config/scenes/tape.yaml

Tests (each answers a question the planner design depends on):
  absent     ask for things that are not in the scene: how often does Molmo2 invent a target?
  stability  same query on 20 consecutive frames of a still scene: pixel jitter + hit rate
  crops      1 / 2 / 4 / 8 crops: latency and how far the point moves from the 8-crop answer
  landing    "point to open floor where a drone could land": is the 3D point on flat floor?
  plan_json  can Molmo2 return a machine-readable next action (JSON) and how long does it take?
  accuracy   scene file with tape-measured distances: 3D error of the pointed target (manual setup)
  referring  distractor / relational queries: saved as annotated images for a human to mark

The camera must be free (stop the Molmo console first: Molmo_testing/server/stop_molmo_server.sh
stops both; start only the model with Molmo_testing/server/serve_molmo_vllm.sh, or keep molmo-vllm
running and stop just molmo-console). Results are checkpointed after every query to
results/molmo_skills/<tag>.json; re-running the same tag resumes."""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentic_nav import durable  # noqa: E402
from agentic_nav.camera import RealSenseSource  # noqa: E402
from agentic_nav.config import load_config  # noqa: E402
from agentic_nav.geometry import CameraModel, Pose, depth_at  # noqa: E402
from agentic_nav.vlm import make_molmo_backend  # noqa: E402

ABSENT = ["giraffe", "horse", "fire hydrant", "traffic light", "stop sign", "bicycle", "motorcycle", "car",
          "pizza", "banana", "surfboard", "skateboard", "umbrella", "dog", "cat", "elephant", "toilet", "bed",
          "christmas tree", "boat", "basketball", "guitar", "tennis racket", "red balloon"]
PRESENT_DEFAULT = ["chair", "table", "drone", "exit sign", "water bottle", "computer monitor"]
REFERRING_DEFAULT = ["the chair closest to the camera", "the drone on the floor", "the second drone from the left on the table",
                     "the tallest object on the table", "the open floor between the chairs", "the black office chair on the right"]
PLAN_PROMPT = ('You control a drone with this forward camera. Instruction: "{instr}". Reply with JSON only, '
               'no other text: {{"action": "approach" | "search" | "hold" | "land", "target": "<object>", '
               '"reason": "<at most 10 words>"}}')
PLAN_INSTR = ["fly to the chair", "find the exit sign", "land next to the table", "stop and wait", "go to the giraffe"]


class Ckpt:
    def __init__(self, path):
        self.path = Path(path)
        self.data = durable.read_json(self.path, {}) or {}

    def done(self, key):
        return key in self.data.get("rows", {})

    def put(self, key, row):
        self.data.setdefault("rows", {})[key] = row
        durable.write_json(self.path, self.data)

    def rows(self, prefix):
        return {k: v for k, v in self.data.get("rows", {}).items() if k.startswith(prefix)}


def fresh(src, after_seq=-1, settle=0.0):
    if settle:
        time.sleep(settle)
    f = src.wait_newer(after_seq, 3.0)
    if f is None:
        raise RuntimeError("no camera frame")
    return f


def point(backend, frame, target, crops=None):
    r = backend.point(frame.color, target, mode="fast", max_crops=crops)
    return r, [(p["x"], p["y"]) for p in r["points"]]


def save_annot(path, frame, pts, label):
    img = cv2.cvtColor(frame.color, cv2.COLOR_RGB2BGR)
    for u, v in pts:
        cv2.circle(img, (int(u), int(v)), 8, (0, 255, 255), 2)
    cv2.putText(img, label[:70], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
    cv2.putText(img, label[:70], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])


def test_absent(ck, backend, src, items):
    for name in items:
        key = f"absent/{name}"
        if ck.done(key):
            continue
        f = fresh(src)
        r, pts = point(backend, f, name)
        ck.put(key, {"target": name, "n_points": len(pts), "text": r["text"][:200], "ms": r["timing"]["model_ms"]})
        print(f"  absent {name!r}: {len(pts)} point(s)  {r['timing']['model_ms']:.0f} ms", flush=True)


def test_stability(ck, backend, src, targets, n=20, outdir=None):
    for name in targets:
        for i in range(n):
            key = f"stability/{name}/{i:02d}"
            if ck.done(key):
                continue
            f = fresh(src)
            r, pts = point(backend, f, name)
            ck.put(key, {"target": name, "i": i, "points": pts, "ms": r["timing"]["model_ms"], "seq": f.seq})
            if i == 0 and outdir:
                save_annot(outdir / f"stability_{name.replace(' ', '_')}.jpg", f, pts, f"{name}: {len(pts)} pt")
        rows = list(ck.rows(f"stability/{name}/").values())
        print(f"  stability {name!r}: " + summarize_stability(rows)["text"], flush=True)


def summarize_stability(rows):
    firsts = [r["points"][0] for r in rows if r["points"]]
    hit = len(firsts) / max(1, len(rows))
    if len(firsts) >= 2:
        a = np.array(firsts)
        med = np.median(a, axis=0)
        dev = np.linalg.norm(a - med, axis=1)
        jitter = float(np.median(dev))
        far = float(np.mean(dev > 25))
    else:
        jitter, far = None, None
    ms = [r["ms"] for r in rows]
    return {"hit_rate": round(hit, 3), "median_jitter_px": None if jitter is None else round(jitter, 1),
            "jump_rate_25px": None if far is None else round(far, 3), "median_ms": round(statistics.median(ms), 1),
            "text": f"hit {hit:.0%}, median jitter {jitter if jitter is None else round(jitter, 1)} px, "
                    f">25 px jumps {far if far is None else round(far * 100)}%, {statistics.median(ms):.0f} ms"}


def test_crops(ck, backend, src, targets, crops_list=(1, 2, 4, 8), reps=3):
    for name in targets:
        for rep in range(reps):
            key = f"crops/{name}/{rep}"
            if ck.done(key):
                continue
            f = fresh(src)
            row = {"target": name, "rep": rep}
            for c in crops_list:
                r, pts = point(backend, f, name, None if c == 8 else c)
                row[str(c)] = {"points": pts, "ms": r["timing"]["model_ms"]}
            ck.put(key, row)
        print(f"  crops {name!r}: done", flush=True)


def summarize_crops(rows, crops_list=(1, 2, 4, 8)):
    out = {}
    for c in crops_list:
        ms, d, agree, n = [], [], 0, 0
        for r in rows:
            ref = r["8"]["points"]
            cur = r[str(c)]["points"]
            ms.append(r[str(c)]["ms"])
            if ref:
                n += 1
                if cur:
                    dd = min(math.dist(cur[0], q) for q in ref)
                    d.append(dd)
                    agree += dd < 20
        out[str(c)] = {"median_ms": round(statistics.median(ms), 1) if ms else None,
                       "agree_with_8crops_20px": round(agree / n, 3) if n else None,
                       "median_offset_px": round(statistics.median(d), 1) if d else None, "n": len(rows)}
    return out


def test_landing(ck, backend, src, cam, pose, cfg, queries, outdir=None, reps=3):
    for q in queries:
        for rep in range(reps):
            key = f"landing/{q}/{rep}"
            if ck.done(key):
                continue
            f = fresh(src)
            r, pts = point(backend, f, q)
            row = {"query": q, "rep": rep, "points": pts, "ms": r["timing"]["model_ms"], "text": r["text"][:200]}
            if pts:
                row["checks"] = [floor_check(f.depth, cam, pose, u, v, cfg) for u, v in pts]
            ck.put(key, row)
            if rep == 0 and outdir:
                save_annot(outdir / f"landing_{len(ck.rows('landing/'))}.jpg", f, pts, q)
        print(f"  landing {q!r}: done", flush=True)


def floor_check(depth, cam, pose, u, v, cfg, half_px=25):
    """Is the pointed spot flat floor? 3D point near the ground plane + local plane fit nearly level."""
    z = depth_at(depth, u, v, 9, 0.2, 8.0)
    if z is None:
        return {"depth": None, "floor": False, "why": "no depth"}
    R, t = cam.cam_to_world(pose)
    p = R @ cam.deproject(u, v, z) + t
    h, w = depth.shape
    vs, us = np.mgrid[max(0, int(v) - half_px):min(h, int(v) + half_px):3, max(0, int(u) - half_px):min(w, int(u) + half_px):3]
    zz = depth[vs, us]
    ok = (zz > 0.2) & (zz < 8.0)
    if ok.sum() < 20:
        return {"depth": round(z, 3), "world_z": round(float(p[2]), 3), "floor": False, "why": "too few depth pixels"}
    P = (R @ cam.deproject(us[ok], vs[ok], zz[ok]).T).T + t
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c)
    n = vt[2] if vt[2][2] >= 0 else -vt[2]
    tilt = math.degrees(math.acos(min(1.0, abs(n[2]))))
    resid = float(np.std((P - c) @ n))
    near_ground = abs(p[2] - cfg.map.ground_z_m) < 0.15
    flat = tilt < 12 and resid < 0.03
    return {"depth": round(z, 3), "world_z": round(float(p[2]), 3), "tilt_deg": round(tilt, 1),
            "plane_resid_m": round(resid, 4), "floor": bool(near_ground and flat)}


def test_plan_json(ck, backend, src, reps=4):
    for instr in PLAN_INSTR:
        for rep in range(reps):
            key = f"plan_json/{instr}/{rep}"
            if ck.done(key):
                continue
            f = fresh(src)
            r = backend.ask(f.color, PLAN_PROMPT.format(instr=instr), max_tokens=80)
            text = r["text"]
            parsed, err = None, None
            m = re.search(r"\{.*\}", text, re.S)
            try:
                parsed = json.loads(m.group(0)) if m else None
                if parsed is None:
                    err = "no JSON object"
                elif parsed.get("action") not in ("approach", "search", "hold", "land"):
                    err = f"bad action {parsed.get('action')!r}"
            except ValueError as exc:
                err = f"invalid JSON: {exc}"
            ck.put(key, {"instr": instr, "rep": rep, "text": text[:300], "parsed": parsed, "error": err,
                         "ms": r["timing"]["model_ms"]})
        print(f"  plan_json {instr!r}: done", flush=True)


def test_accuracy(ck, backend, src, cam, pose, scene):
    """scene YAML: targets: [{name: "orange cone", distance_m: 3.00}, ...] (distance from the camera glass
    along the optical axis to the object's front surface, tape-measured)."""
    for tgt in scene.get("targets", []):
        for rep in range(3):
            key = f"accuracy/{tgt['name']}/{rep}"
            if ck.done(key):
                continue
            f = fresh(src)
            r, pts = point(backend, f, tgt["name"])
            row = {"target": tgt["name"], "true_m": tgt["distance_m"], "points": pts, "ms": r["timing"]["model_ms"]}
            if pts:
                u, v = pts[0]
                z = depth_at(f.depth, u, v, 7, 0.2, 10.0)
                row["depth_m"] = z
                row["error_m"] = None if z is None else round(z - tgt["distance_m"], 3)
            ck.put(key, row)
        print(f"  accuracy {tgt['name']!r}: done", flush=True)


def test_referring(ck, backend, src, queries, outdir):
    for q in queries:
        key = f"referring/{q}"
        if ck.done(key):
            continue
        f = fresh(src)
        r, pts = point(backend, f, q)
        fname = f"referring_{len(ck.rows('referring/')):02d}.jpg"
        save_annot(outdir / fname, f, pts, q)
        ck.put(key, {"query": q, "points": pts, "ms": r["timing"]["model_ms"], "image": fname,
                     "human_correct": None})
        print(f"  referring {q!r}: {len(pts)} point(s) -> {fname}", flush=True)


def summary(ck):
    s = {}
    absent = list(ck.rows("absent/").values())
    if absent:
        fp = [r for r in absent if r["n_points"] > 0]
        s["absent"] = {"n": len(absent), "false_point_rate": round(len(fp) / len(absent), 3),
                       "false_points_for": [r["target"] for r in fp],
                       "median_ms": round(statistics.median(r["ms"] for r in absent), 1)}
    stab = ck.rows("stability/")
    if stab:
        by = {}
        for r in stab.values():
            by.setdefault(r["target"], []).append(r)
        s["stability"] = {t: {k: v for k, v in summarize_stability(rows).items() if k != "text"} for t, rows in by.items()}
    crops = list(ck.rows("crops/").values())
    if crops:
        s["crops"] = summarize_crops(crops)
    land = list(ck.rows("landing/").values())
    if land:
        by = {}
        for r in land:
            d = by.setdefault(r["query"], {"n": 0, "pointed": 0, "on_floor": 0})
            d["n"] += 1
            if r["points"]:
                d["pointed"] += 1
                d["on_floor"] += bool(r.get("checks") and r["checks"][0].get("floor"))
        s["landing"] = by
    pj = list(ck.rows("plan_json/").values())
    if pj:
        ok = [r for r in pj if r["error"] is None]
        s["plan_json"] = {"n": len(pj), "valid_rate": round(len(ok) / len(pj), 3),
                          "median_ms": round(statistics.median(r["ms"] for r in pj), 1),
                          "examples": {r["instr"]: r["text"][:120] for r in pj if r["rep"] == 0}}
    acc = list(ck.rows("accuracy/").values())
    if acc:
        errs = [abs(r["error_m"]) for r in acc if r.get("error_m") is not None]
        s["accuracy"] = {"n": len(acc), "with_depth": len(errs),
                         "median_abs_error_m": round(statistics.median(errs), 3) if errs else None,
                         "max_abs_error_m": round(max(errs), 3) if errs else None}
    ref = list(ck.rows("referring/").values())
    if ref:
        s["referring"] = {"n": len(ref), "pointed": sum(1 for r in ref if r["points"]),
                          "note": "mark human_correct in the JSON after looking at the saved images"}
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default=time.strftime("bench_%Y%m%d_%H%M"))
    ap.add_argument("--only", nargs="+", choices=["absent", "stability", "crops", "landing", "plan_json", "accuracy",
                                                   "referring"])
    ap.add_argument("--targets", nargs="+", default=PRESENT_DEFAULT, help="objects that ARE in the scene")
    ap.add_argument("--absent", nargs="+", default=ABSENT, help="objects that are NOT in the scene")
    ap.add_argument("--referring", nargs="+", default=REFERRING_DEFAULT)
    ap.add_argument("--scene", help="YAML with tape-measured targets for the accuracy test")
    ap.add_argument("--stability-n", type=int, default=20)
    ap.add_argument("--camera-height", type=float, default=0.35, help="camera height above the floor (m) for the landing test")
    args = ap.parse_args()
    tests = args.only or ["absent", "stability", "crops", "landing", "plan_json", "referring"]
    cfg = load_config()
    out = ROOT / "results" / "molmo_skills" / f"{args.tag}.json"
    imgdir = out.with_suffix("")
    ck = Ckpt(out)
    ck.data.setdefault("meta", {"tag": args.tag, "started": time.strftime("%F %T"), "tests": tests,
                                "targets": args.targets})
    backend = make_molmo_backend(cfg.vlm.molmo_url)
    info = backend.info()
    if not info.get("ready"):
        raise SystemExit(f"Molmo2 server not ready at {cfg.vlm.molmo_url}: {info}")
    ck.data["meta"]["model"] = info.get("model")
    src = RealSenseSource().start()
    cam = CameraModel.from_cfg(src.K, cfg.camera)
    pose = Pose.from_xyz_yaw(time.time(), [0.0, 0.0, args.camera_height - cfg.camera.mount_xyz[2]], 0.0)
    try:
        f0 = fresh(src)
        save_annot(imgdir / "scene.jpg", f0, [], f"scene {args.tag}")
        if "absent" in tests:
            test_absent(ck, backend, src, args.absent)
        if "stability" in tests:
            test_stability(ck, backend, src, args.targets[:3], args.stability_n, imgdir)
        if "crops" in tests:
            test_crops(ck, backend, src, args.targets)
        if "landing" in tests:
            test_landing(ck, backend, src, cam, pose, cfg,
                         ["open floor where a drone could land", "a flat clear spot on the floor"], imgdir)
        if "plan_json" in tests:
            test_plan_json(ck, backend, src)
        if "accuracy" in tests:
            if not args.scene:
                print("  accuracy: skipped (needs --scene with tape-measured distances)")
            else:
                test_accuracy(ck, backend, src, cam, pose, yaml.safe_load(Path(args.scene).read_text()))
        if "referring" in tests:
            test_referring(ck, backend, src, args.referring, imgdir)
    finally:
        src.stop()
    ck.data["summary"] = summary(ck)
    ck.data["meta"]["finished"] = time.strftime("%F %T")
    durable.write_json(out, ck.data)
    print(json.dumps(ck.data["summary"], indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
