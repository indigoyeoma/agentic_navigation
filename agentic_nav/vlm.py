"""Molmo2 skills for the planner, run asynchronously so the fast loops never wait for the VLM.

The VLM answers "what and where", never "how": a skill returns pixel points that are lifted to
3D world points with the depth image and the drone pose *at the frame's capture time*. A goal
expressed in the world stays valid while the drone keeps moving during the ~1-1.5 s Molmo2 takes.

Backend: the Molmo2-ER vLLM server (an external prerequisite, see README; OpenAI-compatible, port 8092),
through that project's VLLMBackend client (lossless BMP frames, streamed, stop at the coordinates)."""
from __future__ import annotations

import math
import queue
import re
import sys
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import PKG_ROOT
from .geometry import CameraModel, depth_at

MOLMO_CLIENT_DIR = PKG_ROOT / "agentic_nav" / "molmo"      # the server's HTTP client, copied into this project


def make_molmo_backend(url: str):
    if str(MOLMO_CLIENT_DIR) not in sys.path:
        sys.path.insert(0, str(MOLMO_CLIENT_DIR))
    from backends import VLLMBackend  # noqa: E402  (agentic_nav/molmo/backends.py)
    return VLLMBackend(url)


def make_backend(vcfg):
    """The model server client the config names (vlm.backend): Qwen on llama.cpp, or Molmo2 on vLLM."""
    if vcfg.backend == "qwen":
        from .qwen import QwenBackend
        return QwenBackend(vcfg.url)
    return make_molmo_backend(vcfg.url)


def make_policy(backend, vcfg=None):
    """The agent's model side (agent/policy.py) for a backend; None for one that cannot choose tools."""
    if backend is None or not hasattr(backend, "session"):
        return None                                # the simulator's stand-in points but cannot choose tools
    if getattr(backend, "name", "") == "qwen":
        from .qwen import QwenPolicy
        return QwenPolicy(backend) if vcfg is None else QwenPolicy(
            backend, decide_width_px=vcfg.decide_width_px, thought_chars=vcfg.thought_chars)
    from .agent.policy import MolmoPolicy
    return MolmoPolicy(backend)


@dataclass
class Sighting:
    """One Molmo2 'point to X' answer, lifted to the world."""
    target: str
    seq: int                       # frame sequence number the model looked at
    stamp: float                   # capture time of that frame
    ok: bool                       # at least one point with valid depth in range
    reason: str
    points_px: list = field(default_factory=list)       # [(u, v)]
    depths: list = field(default_factory=list)          # [m or None]
    world: list = field(default_factory=list)           # [np.ndarray(3) or None]
    chosen: int | None = None
    text: str = ""
    model_ms: float = 0.0
    pose_gap_s: float = 0.0
    camera_xyz: np.ndarray | None = None                # camera centre (world) at capture
    done_t: float = 0.0
    crops: int = 0
    error: bool = False                                  # the request failed (server down/timeout), not "not seen"
    rays_w: list = field(default_factory=list)          # unit viewing ray (world) of each point
    far_idx: int | None = None                           # no point has depth: the one used as a bearing
    extent_xy: np.ndarray | None = None                  # (N, 2) world xy of the object's visible surface (chosen point)

    @property
    def point_w(self):
        return None if self.chosen is None else self.world[self.chosen]

    @property
    def bearing_w(self):
        """Unit world direction toward a target seen beyond depth range (None otherwise)."""
        return None if self.far_idx is None else self.rays_w[self.far_idx]

    def as_dict(self):
        return {"target": self.target, "seq": self.seq, "stamp": round(self.stamp, 3), "ok": self.ok,
                "reason": self.reason, "points_px": [[round(u, 1), round(v, 1)] for u, v in self.points_px],
                "depths": [None if d is None else round(d, 3) for d in self.depths],
                "world": [None if w is None else [round(float(c), 3) for c in w] for w in self.world],
                "chosen": self.chosen, "text": self.text, "model_ms": round(self.model_ms, 1),
                "pose_gap_s": round(self.pose_gap_s, 3), "crops": self.crops, "error": self.error,
                "far_idx": self.far_idx,
                "extent_points": 0 if self.extent_xy is None else int(len(self.extent_xy)),
                "bearing_w": None if self.bearing_w is None else [round(float(c), 4) for c in self.bearing_w],
                "latency_s": round(self.done_t - self.stamp, 3) if self.done_t else None}


def trim_repetition(text: str, max_repeats: int = 2) -> str:
    """Greedy decoding can loop ("A computer tower power supply case" x 7). Drop repeated lines, and stop at the
    max_repeats-th repeat. (vLLM's repetition_penalty crashes the engine with Molmo2, so this is done here.)"""
    out, seen, repeats = [], set(), 0
    for line in text.splitlines():
        key = " ".join(line.lower().split()).strip(" .,;-")
        if key and key in seen:
            repeats += 1
            if repeats >= max_repeats:
                out.append("...")
                break
            continue
        seen.add(key)
        out.append(line)
    return "\n".join(out).strip()


_MARKUP = re.compile(r'<(points|tracks)\b[^>]*>(.*?)</\1>', re.S)
_MARKUP_OPEN = re.compile(r'<(?:points|tracks)\b[^>]*(?:>|$)')


def strip_point_markup(text: str) -> str:
    """Molmo2 answers some questions with its pointing markup inline ('Counting the <points coords="1 1 036 667
    2 099 606">chairs</points> shows a total of 4.'): keep the label, drop the coordinates (they are parsed into
    points separately). A tag cut off by max_tokens is dropped."""
    out = _MARKUP.sub(lambda m: m.group(2).strip(), text or "")
    out = _MARKUP_OPEN.sub("", out).replace("</points>", "").replace("</tracks>", "")
    return re.sub(r"[ \t]{2,}", " ", out).strip()


def lift_points(points_px, depth, cam: CameraModel, pose, min_d, max_d):
    """Pixel points -> (depths, world points); None where the depth is missing/out of range."""
    R, t = cam.cam_to_world(pose)
    depths, world = [], []
    for u, v in points_px:
        z = depth_at(depth, u, v, win=7, min_d=min_d, max_d=max_d)
        depths.append(z)
        world.append(None if z is None else R @ cam.deproject(u, v, z) + t)
    return depths, world


def view_rays(points_px, cam: CameraModel, pose):
    """Unit world-frame viewing ray through each pixel."""
    R, _ = cam.cam_to_world(pose)
    out = []
    for u, v in points_px:
        r = R @ cam.deproject(u, v, 1.0)
        out.append(r / np.linalg.norm(r))
    return out


def object_extent(depth, cam: CameraModel, pose, u, v, ground_z=0.0, min_height=0.3, win=400, step_m=0.06,
                  max_radius_m=2.5, max_points=600):
    """The visible surface of the object at pixel (u, v): pixels connected to it with continuous depth (each
    neighbour within step_m), not ground (world z above ground_z + min_height), and within max_radius_m
    (horizontally) of the pointed spot, in a win x win window. A depth jump separates the object from what stands
    in front of or behind it (a table before a chair).

    Errors are biased to the safe side: missing part of the object would put its "edge" inside it and the drone
    closer than the stand-off (a depth band around the pointed spot did that to a 2 m box seen from 2-5 m), while
    a leak through smeared depth only makes the drone stop farther away; the radius (half a car's length) bounds
    that. Returns (N, 2) world xy, subsampled, or None."""
    h, w = depth.shape
    u, v = int(round(u)), int(round(v))
    x0, x1 = max(u - win // 2, 0), min(u + win // 2, w)
    y0, y1 = max(v - win // 2, 0), min(v + win // 2, h)
    if not (x0 <= u < x1 and y0 <= v < y1):
        return None
    sub = np.ascontiguousarray(depth[y0:y1, x0:x1], dtype=np.float32)
    vs, us = np.mgrid[y0:y1, x0:x1]
    R, t = cam.cam_to_world(pose)
    pw = cam.deproject(us, vs, sub) @ R.T + t
    blocked = (sub <= 0) | (pw[..., 2] < ground_z + min_height)
    su, sv = u - x0, v - y0
    if blocked[sv, su]:                                     # the point itself may sit on a hole: nearest good pixel
        cand = np.argwhere(~blocked[max(sv - 4, 0):sv + 5, max(su - 4, 0):su + 5])
        if not len(cand):
            return None
        k = cand[np.argmin(((cand - [min(sv, 4), min(su, 4)]) ** 2).sum(1))]
        sv, su = int(k[0] + max(sv - 4, 0)), int(k[1] + max(su - 4, 0))
    seed_xy = pw[sv, su, :2]
    blocked = blocked | (np.linalg.norm(pw[..., :2] - seed_xy, axis=-1) > max_radius_m)
    blocked[sv, su] = False
    mask = np.zeros((sub.shape[0] + 2, sub.shape[1] + 2), np.uint8)
    mask[1:-1, 1:-1] = blocked
    cv2.floodFill(sub, mask, (su, sv), 0, loDiff=step_m, upDiff=step_m, flags=4 | cv2.FLOODFILL_MASK_ONLY | (2 << 8))
    region = mask[1:-1, 1:-1] == 2
    xy = pw[region][:, :2]
    if not len(xy):
        return None
    if len(xy) > max_points:
        xy = xy[np.linspace(0, len(xy) - 1, max_points).astype(int)]
    return xy.astype(np.float32)


def choose_far_point(sighting: Sighting, prefer_w=None, cam: CameraModel | None = None):
    """No point has depth: pick the bearing closest (horizontally) to the direction of prefer_w as seen from
    the camera, else the point nearest the image centre."""
    if not sighting.points_px:
        return None
    idx = range(len(sighting.points_px))
    if prefer_w is not None and sighting.camera_xyz is not None:
        d = np.asarray(prefer_w, float)[:2] - sighting.camera_xyz[:2]
        if np.linalg.norm(d) > 1e-6:
            d = d / np.linalg.norm(d)

            def cos_h(i):
                h = sighting.rays_w[i][:2]
                n = np.linalg.norm(h)
                return -1.0 if n < 1e-6 else float(h @ d) / n
            return max(idx, key=cos_h)
    cx = cam.cx if cam else 320
    cy = cam.cy if cam else 240
    return min(idx, key=lambda i: (sighting.points_px[i][0] - cx) ** 2 + (sighting.points_px[i][1] - cy) ** 2)


def choose_point(sighting: Sighting, prefer_w=None, cam: CameraModel | None = None):
    """Several matches: the one nearest the current goal if there is one, else nearest the image
    centre (least turning). Only points with depth are eligible."""
    cand = [i for i, w in enumerate(sighting.world) if w is not None]
    if not cand:
        return None
    if prefer_w is not None:
        return min(cand, key=lambda i: float(np.linalg.norm(sighting.world[i][:2] - np.asarray(prefer_w)[:2])))
    cx = cam.cx if cam else 320
    cy = cam.cy if cam else 240
    return min(cand, key=lambda i: (sighting.points_px[i][0] - cx) ** 2 + (sighting.points_px[i][1] - cy) ** 2)


@dataclass
class VlmRequest:
    kind: str                      # "locate" | "ask" | "call"
    target: str                    # object phrase (locate) or question (ask, call)
    frame: object                  # camera.Frame
    pose: object                   # geometry.Pose at capture
    pose_gap_s: float
    max_crops: int = 0
    prefer_w: object = None
    tag: str = ""
    max_tokens: int = 96
    submitted: float = field(default_factory=time.time)
    fn: object = None              # kind "call": fn(worker, req) -> result, run on the worker thread (several
                                   # Molmo2 calls in a row, e.g. an operator question: point, then yes/no)
    ask_id: int | None = None      # operator questions: the answer's id (agentic_nav/ask.py)


class VlmWorker:
    """One request in flight at a time (the vLLM server runs one sequence at a time anyway).

    The mission submits when Molmo2 is free. An operator question (priority) is never refused: it runs now, or
    right after the request in flight, before the mission's next one (a newer question replaces a waiting one)."""

    def __init__(self, backend, cam_getter, vcfg, ccfg, on_result=None, ground_z=0.0, min_height=0.3):
        self.backend, self.cam_getter, self.vcfg, self.ccfg = backend, cam_getter, vcfg, ccfg
        self.ground_z, self.min_height = float(ground_z), float(min_height)
        self.on_result = on_result
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._sub_lock = threading.Lock()
        self._pending: VlmRequest | None = None        # a priority request waiting for the one in flight
        self.busy = False
        self.current: VlmRequest | None = None         # the request Molmo2 is answering now
        self.last: Sighting | dict | None = None
        self.history: list = []
        self.n_calls, self.n_errors = 0, 0
        self.last_error = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="vlm")
        self._thread.start()

    def submit(self, req: VlmRequest, priority: bool = False):
        """True: running now. "queued": a priority request that runs right after the one in flight. False: refused
        (a normal request while Molmo2 is busy or an operator question waits)."""
        with self._sub_lock:
            if not self.busy:
                self.busy = True
                self._q.put_nowait(req)
                return True
            if not priority:
                return False
            self._pending = req
            return "queued"

    def pending(self) -> VlmRequest | None:
        return self._pending

    def ready(self) -> bool:
        info = self.backend.info()
        return bool(info.get("ready"))

    def _loop(self):
        while not self._stop.is_set():
            try:
                req = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            self.current = req
            try:
                res = self._run(req)
            except Exception as exc:
                self.n_errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                if req.kind == "locate":
                    res = Sighting(req.target, req.frame.seq, req.frame.stamp, False, f"VLM error: {self.last_error}",
                                   done_t=time.time(), error=True)
                else:
                    res = {"kind": req.kind, "question": req.target, "ok": False, "error": self.last_error,
                           "tag": req.tag, "done_t": time.time()}
            self.n_calls += 1
            self.last = res
            self.history.append(res)
            del self.history[:-50]
            self.current = None
            with self._sub_lock:
                nxt, self._pending = self._pending, None
                if nxt is not None:
                    self._q.put_nowait(nxt)          # stays busy: the waiting operator question goes next
                else:
                    self.busy = False
            if self.on_result:
                try:
                    self.on_result(req, res)
                except Exception as exc:  # never kill the worker
                    self.last_error = f"on_result: {exc!r}"

    def _run(self, req: VlmRequest):
        f = req.frame
        crops = req.max_crops or None
        if req.kind == "call":
            return req.fn(self, req)
        if req.kind == "ask":
            r = self.backend.ask(f.color, req.target, max_crops=crops, max_tokens=req.max_tokens)
            return {"kind": "ask", "question": req.target, "answer": strip_point_markup(trim_repetition(r["text"])),
                    "raw_answer": r["text"],
                    "ok": True, "seq": f.seq,
                    "model_ms": r["timing"].get("model_ms"), "tag": req.tag, "done_t": time.time()}
        return self.locate(f, req.pose, req.target, req.max_crops, req.prefer_w, req.pose_gap_s)

    def locate(self, f, pose, target: str, max_crops: int = 0, prefer_w=None, pose_gap_s: float = 0.0) -> Sighting:
        """'Point to the <target>' on frame f; points lifted to the world with the depth and the pose at capture.
        Without a pose (the drone's pose has not arrived) the points stay in the image: no depth, no 3D."""
        crops = max_crops or None
        if getattr(self.backend, "wants_pose", False):
            if pose is None:                          # the simulator's stand-in needs the pose to point at all
                return Sighting(target, f.seq, f.stamp, False, "no drone pose for the frame", done_t=time.time())
            r = self.backend.point_at_pose(f, pose, target)
        else:
            r = self.backend.point(f.color, target, mode=self.vcfg.point_mode, max_crops=crops)
        cam = self.cam_getter()
        pts = [(p["x"], p["y"]) for p in r.get("points", [])]
        model_ms = float(r.get("timing", {}).get("model_ms") or 0.0)
        if pose is None or cam is None:
            s = Sighting(target, f.seq, f.stamp, False, "no drone pose for the frame (points in the image only)",
                         pts, [None] * len(pts), [None] * len(pts), text=r.get("text", ""), model_ms=model_ms,
                         pose_gap_s=pose_gap_s, crops=crops or 8)
            if not pts:
                s.reason = "not visible (Molmo2 returned no point)"
            s.done_t = time.time()
            return s
        depths, world = lift_points(pts, f.depth, cam, pose, self.ccfg.min_depth_m,
                                    min(self.ccfg.max_depth_m, self.vcfg.max_target_range_m))
        s = Sighting(target, f.seq, f.stamp, False, "", pts, depths, world, text=r.get("text", ""),
                     model_ms=model_ms, pose_gap_s=pose_gap_s,
                     camera_xyz=cam.cam_to_world(pose)[1], crops=crops or 8,
                     rays_w=view_rays(pts, cam, pose))
        if not pts:
            s.reason = "not visible (Molmo2 returned no point)"
        else:
            s.chosen = choose_point(s, prefer_w, cam)
            if s.chosen is None:
                s.far_idx = choose_far_point(s, prefer_w, cam)
                s.reason = (f"{len(pts)} point(s) but no valid depth within {self.vcfg.max_target_range_m} m "
                            "(bearing only)")
            else:
                s.ok, s.reason = True, "ok"
                try:
                    u, v = pts[s.chosen]
                    s.extent_xy = object_extent(f.depth, cam, pose, u, v, self.ground_z, self.min_height)
                except Exception:                     # the extent only refines the stand-off; never fail on it
                    s.extent_xy = None
        s.done_t = time.time()
        return s

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)

    def info(self) -> dict:
        def plain(r):
            if isinstance(r, Sighting):
                return r.as_dict()
            if isinstance(r, dict):
                return {k: (v.as_dict() if isinstance(v, Sighting) else v) for k, v in r.items()}
            return r
        cur, pend = self.current, self._pending
        return {"model": getattr(self.backend, "model", None) or getattr(self.backend, "name", None),
                "busy": self.busy, "calls": self.n_calls, "errors": self.n_errors, "last_error": self.last_error,
                "last": plain(self.last),
                "now": None if cur is None else {"kind": cur.kind, "tag": cur.tag, "target": cur.target,
                                                 "for_s": round(time.time() - cur.submitted, 1)},
                "waiting": None if pend is None else {"kind": pend.kind, "tag": pend.tag, "target": pend.target}}
