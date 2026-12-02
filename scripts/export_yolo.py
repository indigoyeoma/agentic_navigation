#!/usr/bin/env python3
"""Download YOLO weights and build TensorRT engines for this Jetson (resumable).

    venv/bin/python scripts/export_yolo.py                      # yolo26n yolo26s yolo11n yolo11s, FP16
    venv/bin/python scripts/export_yolo.py --models yolo26n --int8

Engines are built for the RealSense frame size (480x640, batch 1, static), so inference needs no
letterbox padding. YOLO26 engines use the NMS-free end-to-end head (300 boxes out, no NMS step).
A TensorRT engine is tied to this GPU + TensorRT version (10.3, JetPack 6.2); rebuild after a
JetPack upgrade. Finished engines are recorded in models/manifest.json (written
atomically after each one), and a re-run skips engines that exist and deserialize."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "models" / ".ultralytics"))
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

from agentic_nav import durable  # noqa: E402

MODELS = ROOT / "models"


def engine_ok(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1_000_000:
        return False
    try:
        import tensorrt as trt
        from agentic_nav.detector import read_engine_file
        blob, _ = read_engine_file(path)
        return trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(blob) is not None
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["yolo26n", "yolo26s", "yolo11n", "yolo11s"])
    ap.add_argument("--imgsz", nargs=2, type=int, default=[480, 640], metavar=("H", "W"))
    ap.add_argument("--int8", action="store_true", help="INT8 (calibrated on coco128) instead of FP16")
    ap.add_argument("--workspace", type=float, default=2.0, help="GiB for the TensorRT builder")
    args = ap.parse_args()
    from ultralytics import YOLO

    manifest_path = MODELS / "manifest.json"
    manifest = durable.read_json(manifest_path, {})
    h, w = args.imgsz
    prec = "int8" if args.int8 else "fp16"
    os.chdir(MODELS)                       # Ultralytics downloads weights into the working directory
    for name in args.models:
        out = MODELS / f"{name}_{h}x{w}_{prec}.engine"
        if engine_ok(out):
            print(f"[skip] {out.name} exists and loads", flush=True)
            continue
        pt = MODELS / f"{name}.pt"
        t0 = time.time()
        model = YOLO(str(pt.name))         # downloads <name>.pt here if missing
        print(f"[export] {name} -> {out.name}", flush=True)
        kw = dict(format="engine", imgsz=(h, w), batch=1, device=0, workspace=args.workspace, simplify=True,
                  dynamic=False, verbose=False)
        if args.int8:
            kw.update(int8=True, data="coco128.yaml", fraction=1.0)
        else:
            kw.update(half=True)
        if name.startswith("yolo26"):
            # YOLO26 has an NMS-free (one-to-one) head; Ultralytics 8.4 exports it only with nms=False
            # (the default exports the one-to-many head, which then needs NMS). TensorRT 10.3 INT8 on
            # JetPack 6 cannot build it; Ultralytics falls back to one-to-many there (and says so).
            kw.update(nms=False)
        produced = Path(model.export(**kw))
        shutil.move(str(produced), out)
        onnx = produced.with_suffix(".onnx")
        if onnx.exists():
            shutil.move(str(onnx), MODELS / f"{name}_{h}x{w}_{prec}.onnx")
        if not engine_ok(out):
            raise RuntimeError(f"{out} does not load after export")
        manifest[out.name] = {"model": name, "precision": prec, "imgsz": [h, w], "built": time.strftime("%F %T"),
                              "build_s": round(time.time() - t0, 1), "bytes": out.stat().st_size,
                              "tensorrt": __import__("tensorrt").__version__}
        durable.write_json(manifest_path, manifest)
        print(f"[done] {out.name} in {time.time() - t0:.0f} s", flush=True)
    print("all engines ready:", ", ".join(sorted(manifest)), flush=True)


if __name__ == "__main__":
    main()
