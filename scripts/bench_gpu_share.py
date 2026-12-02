#!/usr/bin/env python3
"""How the GPU's tenants slow each other: Qwen (llama.cpp server), the two detectors and the LiDAR adapter.

Identical recorded inputs throughout: the RealSense frame tests/data/realsense_frame.jpg (for Qwen and both detectors) and the
real MID-360 scan of 10 November plus a synthetic 20,000-point outdoor scan (for the LiDAR adapter, through
track_fly_drivers' livox_adapter_replay). Phases:

  idle    each workload alone (Qwen: a few requests with nothing else running)
  loaded  Qwen answers back to back, with prompts drawn at random, while the detectors and the LiDAR adapter (CPU and
          CUDA) are timed; Qwen's latency is recorded meanwhile

    source env.sh   # (Track Fly's install for livox_adapter_replay)
    venv/bin/python scripts/bench_gpu_share.py --qwen http://127.0.0.1:8082 --out results/gpu_share/<name>.json

Nothing here touches a sensor, the lab console or ROS.
"""
from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import random
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "track_fly/src/track_fly"))
YOLO_ROOT = ROOT / "track_fly"                        # this project's copy of Track Fly

PROMPTS = ["What is in front of the drone? Answer in at most 12 words.",
           "Is there a person in this image? Answer yes or no, then where.",
           "Name the three largest objects you see. Short answer.",
           "Is the way straight ahead clear to fly 2 metres? Answer yes or no and why, briefly.",
           "Describe the floor or ground in at most 10 words.",
           "Which direction looks most open: left, ahead or right? One word, then a reason."]


def summary(ms):
    if not ms:
        return None
    a = np.asarray(ms)
    return {"n": len(ms), "p50": round(float(np.median(a)), 3), "p90": round(float(np.percentile(a, 90)), 3),
            "min": round(float(a.min()), 3)}


class Qwen:
    def __init__(self, url, width=560, max_tokens=40):
        self.url = url.rstrip("/") + "/v1/chat/completions"
        img = cv2.imread(str(ROOT / "tests" / "data" / "realsense_frame.jpg"))
        h, w = img.shape[:2]
        if w != width:
            img = cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
        self.image = "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", img)[1].tobytes()).decode()
        self.max_tokens = max_tokens
        self.rng = random.Random(0)

    def ask(self):
        prompt = self.rng.choice(PROMPTS)
        body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": self.image}},
                                                           {"type": "text", "text": prompt}]}],
                "max_tokens": self.max_tokens, "temperature": 0.0}
        t0 = time.perf_counter()
        r = requests.post(self.url, json=body, timeout=120)
        r.raise_for_status()
        ms = (time.perf_counter() - t0) * 1e3
        usage = r.json().get("usage") or {}
        return ms, usage.get("completion_tokens")


V8_SNIPPET = """
import json, sys, time
import cv2
sys.path.insert(0, {src!r})
from track_fly.trt_detector import TrtPersonDetector
d = TrtPersonDetector({model!r}, class_count=80, confidence=.4)
f = cv2.resize(cv2.cvtColor(cv2.imread({frame!r}), cv2.COLOR_BGR2RGB), (640, 480))
for _ in range(10):
    d.detect(f)
out = []
for _ in range({n}):
    t0 = time.perf_counter(); d.detect(f); out.append((time.perf_counter() - t0) * 1e3)
d.close()
print(json.dumps(out))
"""


def yolov8n_times(n):
    """Track Fly's YOLOv8n (TensorRT through pycuda, which only the system Python has): its own process."""
    code = V8_SNIPPET.format(src=str(ROOT / "track_fly/src/track_fly"), model=str(ROOT / "models/track_fly/yolov8n.onnx"),
                             frame=str(ROOT / "tests" / "data" / "realsense_frame.jpg"), n=n)
    r = subprocess.run(["/usr/bin/python3", "-c", code], capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-800:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def detectors(frame_rgb):
    from agentic_nav.detector import TrtYolo
    y26 = TrtYolo(str(ROOT / "models/yolo26s_480x640_fp16.engine"))
    return {"yolo26s_core": y26.detect}


def time_calls(fn, n, warm=10):
    for _ in range(warm):
        fn()
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1e3)
    return out


LIDAR_SNIPPET = """
import importlib.util, json, sys
from pathlib import Path
sys.path.insert(0, {src!r})
spec = importlib.util.spec_from_file_location('bench', {bench!r})
bench = importlib.util.module_from_spec(spec); spec.loader.exec_module(bench)
nat = bench.nat
data, layout, frame, h, arr = nat.real_scan()
poses = nat.moving_poses(h - 300_000_000, arr + 100_000_000)
mount = nat.lidar_mount()
for name, (d, l) in {{'real_scan': (data, layout), 'outdoor_20k': bench.synthetic_scan(20_000, h)}}.items():
    path = Path({tmp!r}) / name
    path.mkdir()
    nat.native_adapter(path, d, l, frame, h, arr, poses, mount, 'cpu')
print(json.dumps(str(nat.TOOL)))
"""


def lidar_dirs(tmp):
    """Replay directories for livox_adapter_replay (the real scan, a synthetic 20k outdoor scan), written by Track
    Fly's own test helpers (system Python: they import pytest)."""
    code = LIDAR_SNIPPET.format(src=str(YOLO_ROOT / "src/track_fly"),
                                bench=str(YOLO_ROOT / "scripts/native_drivers/bench_livox_adapter.py"), tmp=str(tmp))
    r = subprocess.run(["/usr/bin/python3", "-c", code], capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-800:])
    tool = Path(json.loads(r.stdout.strip().splitlines()[-1]))
    return tool, {name: Path(tmp) / name for name in ("real_scan", "outdoor_20k")}


def lidar_times(tool, dirs, repeat):
    out = {}
    for name, path in dirs.items():
        for backend in ("cpu", "cuda"):
            subprocess.run([str(tool), str(path), "--backend", backend, "--repeat", str(repeat)], check=True,
                           timeout=300)
            r = json.loads((path / f"result_{backend}.json").read_text())
            out[f"{name}_{backend}"] = {"p50": round(r["ms_p50"], 3), "p90": round(r["ms_p90"], 3),
                                        "min": round(r["ms_min"], 3)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen", default="http://127.0.0.1:8082")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--repeat", type=int, default=200)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    frame = cv2.cvtColor(cv2.imread(str(ROOT / "tests" / "data" / "realsense_frame.jpg")), cv2.COLOR_BGR2RGB)
    frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_LINEAR)
    qwen = Qwen(a.qwen)
    dets = detectors(frame)
    result = {"when": time.strftime("%F %T"), "frame": "realsense_frame.jpg resized to 640x480",
              "qwen": {"url": a.qwen, "image_width": 560, "max_tokens": qwen.max_tokens}}
    with tempfile.TemporaryDirectory() as tmp:
        tool, dirs = lidar_dirs(tmp)
        # ---- idle: each alone
        print("idle ...", flush=True)
        idle = {k: summary(time_calls(lambda f=f: f(frame), a.frames)) for k, f in dets.items()}
        idle["yolov8n_trackfly"] = summary(yolov8n_times(a.frames))
        idle["lidar"] = lidar_times(tool, dirs, a.repeat)
        q_alone = [qwen.ask() for _ in range(8)]
        idle["qwen_ms"] = summary([m for m, _ in q_alone])
        idle["qwen_tokens"] = summary([t for _, t in q_alone if t is not None])
        result["idle"] = idle
        print(json.dumps(idle, indent=1), flush=True)
        # ---- loaded: Qwen back to back, the rest timed meanwhile
        print("loaded ...", flush=True)
        stop, q_ms, q_tok = threading.Event(), [], []

        def qwen_loop():
            while not stop.is_set():
                m, t = qwen.ask()
                q_ms.append(m)
                if t is not None:
                    q_tok.append(t)

        th = threading.Thread(target=qwen_loop, daemon=True)
        th.start()
        time.sleep(3.0)
        try:
            loaded = {k: summary(time_calls(lambda f=f: f(frame), a.frames)) for k, f in dets.items()}
            loaded["yolov8n_trackfly"] = summary(yolov8n_times(a.frames))
            loaded["lidar"] = lidar_times(tool, dirs, a.repeat)
        finally:
            stop.set()
            th.join(timeout=150)
        loaded["qwen_ms_meanwhile"] = summary(q_ms)
        loaded["qwen_tokens"] = summary(q_tok)
        result["loaded"] = loaded
        print(json.dumps(loaded, indent=1), flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
