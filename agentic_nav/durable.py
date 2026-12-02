"""Power-cut-safe writes (the Jetson has lost power mid-run before).

write_json / write_bytes: temp file + fsync + rename + directory fsync, so a file is either the old
or the new version, never torn. JsonlLog: append + flush (+ fsync at most every `fsync_s`), so a
log survives a power cut up to its last synced line and a torn last line is skipped on reading."""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path


def _fsync_dir(d: Path):
    try:
        fd = os.open(str(d), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def write_bytes(path, data: bytes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def write_json(path, obj, indent=1):
    write_bytes(path, (json.dumps(obj, indent=indent, default=_default) + "\n").encode())


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def read_jsonl(path) -> list:
    out = []
    try:
        for line in Path(path).read_text().splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass  # torn last line after a power cut
    except OSError:
        pass
    return out


def _default(o):
    try:
        import numpy as np
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
    except ImportError:
        pass
    if hasattr(o, "as_dict"):
        return o.as_dict()
    return str(o)


class JsonlLog:
    def __init__(self, path, fsync_s: float = 1.0):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", buffering=1)
        self._lock = threading.Lock()
        self.fsync_s = fsync_s
        self._last_sync = 0.0
        self.n = 0

    def write(self, obj: dict, sync: bool = False):
        line = json.dumps(obj, default=_default)
        with self._lock:
            if self._f.closed:
                return
            self._f.write(line + "\n")
            self._f.flush()
            self.n += 1
            now = time.time()
            if sync or now - self._last_sync >= self.fsync_s:
                os.fsync(self._f.fileno())
                self._last_sync = now

    def close(self):
        with self._lock:
            if not self._f.closed:
                self._f.flush()
                os.fsync(self._f.fileno())
                self._f.close()
