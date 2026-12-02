#!/usr/bin/env python3
"""Detector runtime comparison on this Jetson (results/bench_detector.json; checkpointed per case).

For every model (yolo26n/s, yolo11n/s) and runtime:
  trt_direct      agentic_nav.detector.TrtYolo: our TensorRT runner (pinned upload, GPU normalise, no NMS for YOLO26)
  ultra_engine    Ultralytics predictor on the same .engine
  ultra_pt_fp16   Ultralytics predictor on the PyTorch weights (half precision)
on the same recorded RealSense frames (latency per frame: upload + inference + post-processing),
timed over 200 frames after a 2 s back-to-back warm-up, so the GPU governor is at its maximum clock
(816 MHz in MODE_50W; recorded per case). At the stack's light 30 Hz load the governor clocks lower.
Correctness: our runner's boxes are matched (IoU >= 0.5, same class) against the Ultralytics engine
predictor on those frames (should agree; differences come only from FP16 rounding).
With --with-molmo, the YOLO loop is also timed while Molmo2 answers point requests back to back
(the GPU is shared), and Molmo2's latency is measured with and without YOLO running."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "models" / ".ultralytics"))
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

from agentic_nav import durable  # noqa: E402

OUT = ROOT / "results" / "bench_detector.json"
FRAMES = ROOT / "results" / "bench_frames.npz"


def capture_frames(n=60):
    if FRAMES.exists():
        return np.load(FRAMES)["frames"]
    from agentic_nav.camera import RealSenseSource
    src = RealSenseSource().start()
    frames, seq = [], -1
    try:
        while len(frames) < n:
            f = src.wait_newer(seq, 3.0)
            seq = f.seq
            frames.append(f.color.copy())
            time.sleep(0.1)
    finally:
        src.stop()
    arr = np.stack(frames)
    np.savez_compressed(FRAMES, frames=arr)
    return arr


def stats(ts):
    return {"median_ms": round(statistics.median(ts), 2), "p90_ms": round(float(np.percentile(ts, 90)), 2),
            "mean_ms": round(statistics.mean(ts), 2), "n": len(ts)}


def iou(a, b):
    x0, y0 = np.maximum(a[:2], b[:2])
    x1, y1 = np.minimum(a[2:], b[2:])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def agreement(ours, ref):
    tp = 0
    used = set()
    for (b, c) in ours:
        best, bj = 0, None
        for j, (rb, rc) in enumerate(ref):
            if j in used or rc != c:
                continue
            v = iou(b, rb)
            if v > best:
                best, bj = v, j
        if best >= 0.5:
            tp += 1
            used.add(bj)
    p = tp / len(ours) if ours else 1.0
    r = tp / len(ref) if ref else 1.0
    return {"precision": round(p, 3), "recall": round(r, 3), "n_ours": len(ours), "n_ref": len(ref)}


WARM_S, N_TIMED = 2.0, 200     # back-to-back warm-up until the GPU governor sits at its maximum clock


def gpu_mhz():
    try:
        return int(Path("/sys/class/devfreq/17000000.gpu/cur_freq").read_text()) // 1_000_000
    except (OSError, ValueError):
        return None


def bench_trt(engine, frames, conf):
    from agentic_nav.detector import TrtYolo
    det = TrtYolo(engine, conf=conf)
    t_end, i = time.time() + WARM_S, 0
    while time.time() < t_end:
        det.detect(frames[i % len(frames)])
        i += 1
    ts, clk = [], []
    for k in range(N_TIMED):
        ts.append(det.detect(frames[k % len(frames)]).total_ms)
        clk.append(gpu_mhz())
    dets = []
    for f in frames:
        d = det.detect(f)
        dets.append([(b, int(c)) for b, c in zip(d.xyxy, d.cls)])
    del det
    out = stats(ts)
    out["gpu_mhz_median"] = statistics.median([c for c in clk if c]) if any(clk) else None
    return out, dets


def bench_ultra(weights, frames, conf, half):
    from ultralytics import YOLO
    m = YOLO(str(weights), task="detect")
    bgr = [f[..., ::-1].copy() for f in frames]
    kw = dict(imgsz=(480, 640), conf=conf, verbose=False, device=0, half=half)
    t_end, i = time.time() + WARM_S, 0
    while time.time() < t_end:
        m.predict(bgr[i % len(bgr)], **kw)
        i += 1
    ts, clk = [], []
    import torch
    for k in range(N_TIMED):
        torch.cuda.synchronize()
        t = time.perf_counter()
        m.predict(bgr[k % len(bgr)], **kw)
        ts.append((time.perf_counter() - t) * 1000)
        clk.append(gpu_mhz())
    dets = []
    for f in bgr:
        r = m.predict(f, **kw)[0]
        dets.append([(b, int(c)) for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy())])
    del m
    out = stats(ts)
    out["gpu_mhz_median"] = statistics.median([c for c in clk if c]) if any(clk) else None
    return out, dets


def molmo_contention(engine, frames, n_molmo=12):
    """Molmo2 latency alone vs with a 30 Hz YOLO loop; YOLO latency alone vs during Molmo2 requests."""
    from agentic_nav.config import load_config
    from agentic_nav.detector import TrtYolo
    from agentic_nav.vlm import make_molmo_backend
    cfg = load_config()
    be = make_molmo_backend(cfg.vlm.molmo_url)
    if not be.info().get("ready"):
        return {"error": "Molmo2 server not ready"}
    det = TrtYolo(engine, conf=0.35)
    img = frames[len(frames) // 2]
    for _ in range(2):
        be.point(img, "chair", mode="fast")

    def molmo_runs(n):
        return [be.point(frames[i % len(frames)], "chair", mode="fast")["timing"]["model_ms"] for i in range(n)]

    alone = molmo_runs(n_molmo)
    stop = threading.Event()
    yolo_ts = []

    def yolo_loop():
        i = 0
        while not stop.is_set():
            t = time.perf_counter()
            yolo_ts.append(det.detect(frames[i % len(frames)]).total_ms)
            i += 1
            time.sleep(max(0.0, 1 / 30 - (time.perf_counter() - t)))
    th = threading.Thread(target=yolo_loop, daemon=True)
    th.start()
    with_yolo = molmo_runs(n_molmo)
    stop.set()
    th.join()
    yolo_alone = [det.detect(frames[i % len(frames)]).total_ms for i in range(200)]
    return {"molmo_point_alone": stats(alone), "molmo_point_with_yolo_30hz": stats(with_yolo),
            "yolo_alone": stats(yolo_alone), "yolo_during_molmo": stats(yolo_ts)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["yolo26n", "yolo26s", "yolo11n", "yolo11s"])
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--with-molmo", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    res = {} if args.fresh else (durable.read_json(OUT, {}) or {})
    res.setdefault("cases", {})
    frames = capture_frames()
    res["frames"] = {"n": int(len(frames)), "shape": list(frames.shape[1:]), "source": "RealSense D435i, lab"}
    for name in args.models:
        eng = ROOT / "models" / f"{name}_480x640_fp16.engine"
        pt = ROOT / "models" / f"{name}.pt"
        if not eng.exists():
            print(f"[skip] {eng.name} not built", flush=True)
            continue
        key = f"{name}"
        if key in res["cases"] and not args.fresh:
            print(f"[skip] {key} done", flush=True)
            continue
        row = {}
        row["trt_direct"], ours = bench_trt(eng, frames, args.conf)
        row["ultra_engine"], ref = bench_ultra(eng, frames, args.conf, half=False)
        row["ultra_pt_fp16"], _ = bench_ultra(pt, frames, args.conf, half=True)
        agg = [agreement(o, r) for o, r in zip(ours, ref)]
        row["trt_direct_vs_ultra_engine"] = {
            "precision": round(statistics.mean(a["precision"] for a in agg), 3),
            "recall": round(statistics.mean(a["recall"] for a in agg), 3)}
        row["detections_per_frame"] = round(statistics.mean(len(o) for o in ours), 2)
        classes = {}
        from agentic_nav.detector import COCO80
        for o in ours:
            for _, c in o:
                classes[COCO80[c]] = classes.get(COCO80[c], 0) + 1
        row["classes_seen"] = dict(sorted(classes.items(), key=lambda kv: -kv[1]))
        res["cases"][key] = row
        durable.write_json(OUT, res)
        print(key, json.dumps({k: v for k, v in row.items() if k != "classes_seen"}), flush=True)
    if args.with_molmo:
        best = min((k for k in res["cases"]), key=lambda k: res["cases"][k]["trt_direct"]["median_ms"])
        res["contention"] = {"engine": best, **molmo_contention(ROOT / "models" / f"{best}_480x640_fp16.engine", frames)}
        durable.write_json(OUT, res)
        print("contention", json.dumps(res["contention"]), flush=True)
    res["time"] = time.strftime("%F %T")
    durable.write_json(OUT, res)


if __name__ == "__main__":
    main()
