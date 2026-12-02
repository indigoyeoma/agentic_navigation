"""Fast perception: YOLO (TensorRT FP16 engine) + ByteTrack, and the Molmo2 -> track handoff.

TrtYolo runs an Ultralytics-exported .engine directly with the TensorRT runtime: pinned-memory
upload, normalisation on the GPU, one enqueue, and (for YOLO26) no NMS at all because the model is
end-to-end. The engine is built for the camera's exact 480x640 input, so there is no letterbox
padding (25% fewer pixels than the usual 640x640). scripts/bench_detector.py measures this against
the Ultralytics predictor (PyTorch and TensorRT) on the same frames; see README for the numbers.

TargetTracker keeps a few seconds of track history so that a Molmo2 answer about frame N (which
arrives ~1 s later) can be matched to the YOLO track that contained the pointed pixel *in frame N*.
From then on the target's 3D position is refreshed at camera rate from the tracked box + depth."""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .geometry import depth_in_box

COCO80 = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
          "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
          "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
          "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
          "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
          "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
          "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
          "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
          "teddy bear", "hair drier", "toothbrush"]


@dataclass
class Detections:
    xyxy: np.ndarray        # (N, 4) float32, pixels in the input frame
    conf: np.ndarray        # (N,)
    cls: np.ndarray         # (N,) int
    names: list
    infer_ms: float = 0.0
    total_ms: float = 0.0

    @property
    def xywh(self):
        x0, y0, x1, y1 = self.xyxy.T
        return np.stack([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0], 1)

    def __getitem__(self, m):     # boolean / index selection (ByteTrack splits detections this way)
        return Detections(self.xyxy[m], self.conf[m], self.cls[m], self.names)

    def __len__(self):
        return len(self.conf)


def read_engine_file(path) -> tuple[bytes, dict]:
    data = Path(path).read_bytes()
    n = int.from_bytes(data[:4], "little")
    if 0 < n <= len(data) - 4:
        try:
            return data[4 + n:], json.loads(data[4:4 + n])
        except ValueError:
            pass
    return data, {}


class TrtYolo:
    def __init__(self, engine_path, conf=0.35, iou=0.5, max_det=100):
        import tensorrt as trt
        import torch
        self.torch, self.trt = torch, trt
        self.conf, self.iou, self.max_det = conf, iou, max_det
        blob, self.meta = read_engine_file(engine_path)
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(blob)
        if self.engine is None:
            raise RuntimeError(f"cannot deserialize {engine_path} (built with another TensorRT version?)")
        self.ctx = self.engine.create_execution_context()
        self.dev = torch.device("cuda")
        self.stream = torch.cuda.Stream()
        self.inputs, self.outputs = [], []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dt = trt.nptype(self.engine.get_tensor_dtype(name))
            t = torch.empty(shape, dtype=torch.from_numpy(np.empty(0, dt)).dtype, device=self.dev)
            self.ctx.set_tensor_address(name, int(t.data_ptr()))
            (self.inputs if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else self.outputs).append((name, t))
        if len(self.inputs) != 1:
            raise RuntimeError("expected one input tensor")
        _, self.inp = self.inputs[0]
        self.in_h, self.in_w = self.inp.shape[2], self.inp.shape[3]
        names = self.meta.get("names")
        self.names = [names[str(i)] if isinstance(names, dict) and str(i) in names else
                      (names[i] if isinstance(names, dict) and i in names else COCO80[i] if i < 80 else str(i))
                      for i in range(len(names) if names else 80)]
        self.end2end = bool(self.meta.get("end2end", False))
        out = self.outputs[0][1]
        if out.dim() == 3 and out.shape[2] == 6 and out.shape[1] <= 1000:
            self.end2end = True
        self._pinned = None

    def _preprocess(self, rgb: np.ndarray):
        torch = self.torch
        h, w = rgb.shape[:2]
        if self._pinned is None or self._pinned.shape != rgb.shape:
            self._pinned = torch.empty(rgb.shape, dtype=torch.uint8).pin_memory()
        self._pinned.numpy()[:] = rgb
        x = self._pinned.to(self.dev, non_blocking=True).permute(2, 0, 1).unsqueeze(0)
        if (h, w) == (self.in_h, self.in_w):
            scale, pad = 1.0, (0.0, 0.0)
            x = x.to(self.inp.dtype) / 255.0
        else:  # letterbox to the engine size
            scale = min(self.in_h / h, self.in_w / w)
            nh, nw = int(round(h * scale)), int(round(w * scale))
            x = torch.nn.functional.interpolate(x.float(), size=(nh, nw), mode="bilinear", align_corners=False) / 255.0
            canvas = torch.full((1, 3, self.in_h, self.in_w), 114 / 255.0, device=self.dev)
            py, px = (self.in_h - nh) // 2, (self.in_w - nw) // 2
            canvas[:, :, py:py + nh, px:px + nw] = x
            x, pad = canvas.to(self.inp.dtype), (px, py)
        self.inp.copy_(x)
        return scale, pad

    def detect(self, rgb: np.ndarray) -> Detections:
        torch = self.torch
        t0 = time.perf_counter()
        with torch.cuda.stream(self.stream):
            scale, pad = self._preprocess(rgb)
            ti = time.perf_counter()
            self.ctx.execute_async_v3(self.stream.cuda_stream)
            out = self.outputs[0][1]
            if self.end2end:
                o = out[0].float()
                o = o[o[:, 4] >= self.conf][: self.max_det]
                boxes, scores, cls = o[:, :4], o[:, 4], o[:, 5]
            else:
                o = out[0].float().T                         # (anchors, 4 + nc)
                scores, cls = o[:, 4:].max(1)
                keep = scores >= self.conf
                o, scores, cls = o[keep], scores[keep], cls[keep]
                cxcy, wh = o[:, :2], o[:, 2:4]
                boxes = torch.cat([cxcy - wh / 2, cxcy + wh / 2], 1)
                import torchvision
                k = torchvision.ops.batched_nms(boxes, scores, cls, self.iou)[: self.max_det]
                boxes, scores, cls = boxes[k], scores[k], cls[k]
            res = torch.cat([boxes, scores[:, None], cls[:, None].float()], 1).cpu().numpy()   # syncs the stream
        t1 = time.perf_counter()
        b = res[:, :4]
        if pad != (0.0, 0.0) or scale != 1.0:
            b = (b - np.array([pad[0], pad[1], pad[0], pad[1]], np.float32)) / scale
        h, w = rgb.shape[:2]
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
        return Detections(b.astype(np.float32), res[:, 4].astype(np.float32), res[:, 5].astype(int), self.names,
                          infer_ms=(t1 - ti) * 1000, total_ms=(t1 - t0) * 1000)


class TargetTracker:
    """ByteTrack over the detections, track history for late VLM handoff, and the locked target."""

    def __init__(self, dcfg):
        from ultralytics.trackers.byte_tracker import BYTETracker
        args = SimpleNamespace(track_high_thresh=max(0.25, dcfg.conf), track_low_thresh=0.1,
                               new_track_thresh=max(0.25, dcfg.conf), track_buffer=dcfg.track_buffer,
                               match_thresh=0.8, fuse_score=True)
        self.bt = BYTETracker(args)              # track_buffer is in frames
        self.history: deque = deque()              # (seq, stamp, tracks ndarray (N, 8))
        self.history_s = dcfg.history_s
        self.locked_id = None
        self.locked_cls = None
        self.lock_t = 0.0
        self.target_w = None
        self.target_t = 0.0
        self.target_box = None
        self.last_tracks = np.zeros((0, 8))
        self._lock = threading.Lock()
        self.update_ms = 0.0

    def update(self, dets: Detections, frame, pose, cam):
        t0 = time.perf_counter()
        tracks = self.bt.update(dets)
        tracks = np.asarray(tracks, float).reshape(-1, 8) if len(tracks) else np.zeros((0, 8))
        with self._lock:
            self.last_tracks = tracks
            self.history.append((frame.seq, frame.stamp, tracks))
            while self.history and frame.stamp - self.history[0][1] > self.history_s:
                self.history.popleft()
            if self.locked_id is not None:
                m = tracks[:, 4] == self.locked_id
                if m.any():
                    box = tracks[m][0, :4]
                    self.target_box = box
                    z = depth_in_box(frame.depth, box)
                    if z is not None and pose is not None and cam is not None:
                        u, v = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                        R, t = cam.cam_to_world(pose)
                        self.target_w = R @ cam.deproject(u, v, z) + t
                        self.target_t = frame.stamp
                elif frame.stamp - self.target_t > 2.0 and frame.stamp - self.lock_t > 2.0:
                    self.locked_id, self.target_box = None, None        # lost for 2 s: drop the lock
        self.update_ms = (time.perf_counter() - t0) * 1000

    def lock_at(self, seq: int, u: float, v: float, window: int = 5):
        """Lock the track whose box contained pixel (u, v) in frame `seq` (the frame Molmo2 saw), or, when YOLO
        missed the object there (intermittent detections, e.g. at the image edge), in the nearest frame within
        +-window frames (1/3 s at 15 fps: the view moves at most ~10 deg at the 30 deg/s yaw limit)."""
        with self._lock:
            best_cand, best_dt = None, None
            for s, st, tr in self.history:
                dt = abs(s - seq)
                if dt > window or not len(tr):
                    continue
                inside = (tr[:, 0] <= u) & (u <= tr[:, 2]) & (tr[:, 1] <= v) & (v <= tr[:, 3])
                if inside.any() and (best_dt is None or dt < best_dt):
                    best_cand, best_dt = tr[inside], dt
            if best_cand is None:
                return None
            cand = best_cand
            areas = (cand[:, 2] - cand[:, 0]) * (cand[:, 3] - cand[:, 1])
            best = cand[int(np.argmin(areas))]
            self.locked_id, self.locked_cls = int(best[4]), int(best[6])
            self.lock_t = time.time()
            self.target_w, self.target_t = None, 0.0
            return self.locked_id

    def unlock(self):
        with self._lock:
            self.locked_id, self.target_w, self.target_box = None, None, None

    def target_world(self, max_age_s=0.5):
        with self._lock:
            if self.locked_id is None or self.target_w is None or time.time() - self.target_t > max_age_s:
                return None
            return self.target_w.copy()

    def info(self):
        return {"tracks": int(len(self.last_tracks)), "locked_id": self.locked_id,
                "locked_cls": None if self.locked_cls is None else COCO80[self.locked_cls] if self.locked_cls < 80 else self.locked_cls,
                "target_w": None if self.target_w is None else np.round(self.target_w, 3).tolist(),
                "update_ms": round(self.update_ms, 2)}


def make_detector(dcfg, root: Path):
    if not dcfg.enabled:
        return None, None
    path = Path(dcfg.engine)
    if not path.is_absolute():
        path = root / path
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: build it with  venv/bin/python scripts/export_yolo.py")
    det = TrtYolo(path, dcfg.conf, dcfg.iou, dcfg.max_det)
    det.detect(np.zeros((det.in_h, det.in_w, 3), np.uint8))       # warm up (CUDA context, kernels)
    return det, TargetTracker(dcfg)
