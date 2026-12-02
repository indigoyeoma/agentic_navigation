"""Records RGB-D frames + poses for offline replay (camera.ReplaySource), e.g. during a manual
flight, so the whole stack can be re-run on the bench. Lossless: color PNG (fast compression),
depth 16-bit PNG in millimetres. Writing happens on a background thread; if the disk falls behind,
frames are dropped (counted), never the camera loop."""
from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from . import durable
from .geometry import R_to_quat


class Recorder:
    def __init__(self, out_dir, K: dict, hz: float = 5.0, extra_meta: dict | None = None):
        self.dir = Path(out_dir)
        (self.dir / "color").mkdir(parents=True, exist_ok=True)
        (self.dir / "depth").mkdir(parents=True, exist_ok=True)
        durable.write_json(self.dir / "meta.json", {"K": K, "created": time.time(), **(extra_meta or {})})
        self.index = durable.JsonlLog(self.dir / "frames.jsonl", fsync_s=1.0)
        self.period = 1.0 / hz
        self._last = 0.0
        self._q: queue.Queue = queue.Queue(maxsize=8)
        self.n_saved, self.n_dropped = 0, 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="recorder")
        self._thread.start()

    def offer(self, frame, pose):
        if frame.stamp - self._last < self.period:
            return
        self._last = frame.stamp
        try:
            self._q.put_nowait((frame, pose))
        except queue.Full:
            self.n_dropped += 1

    def _loop(self):
        while not self._stop.is_set() or not self._q.empty():
            try:
                frame, pose = self._q.get(timeout=0.3)
            except queue.Empty:
                continue
            name = f"{frame.seq:07d}"
            cv2.imwrite(str(self.dir / "color" / f"{name}.png"), cv2.cvtColor(frame.color, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_PNG_COMPRESSION, 1])
            depth_mm = np.clip(frame.depth * 1000.0, 0, 65535).astype(np.uint16)
            cv2.imwrite(str(self.dir / "depth" / f"{name}.png"), depth_mm, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            rec = {"seq": frame.seq, "stamp": frame.stamp, "color": f"color/{name}.png", "depth": f"depth/{name}.png"}
            if pose is not None:
                rec["pose"] = {"xyz": [float(v) for v in pose.t], "quat": [float(v) for v in R_to_quat(pose.R)]}
            self.index.write(rec)
            self.n_saved += 1

    def close(self):
        self._stop.set()
        self._thread.join(timeout=10)
        self.index.close()

    def info(self):
        return {"dir": str(self.dir), "saved": self.n_saved, "dropped": self.n_dropped}
