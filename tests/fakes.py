"""Test doubles: inputs for testing the stack's logic without hardware and without a simulator.

The Python simulator (rendered worlds, the kinematic vehicle, the geometry stand-in for the model) was removed on
30 November 2026: Gazebo with the real launch file is this project's only simulator (scripts/run_gazebo.sh). What
is here only feeds the stack: a link that takes setpoints, a camera that shows a fixed scene, a model that sees
nothing. None of it plans or flies a route.
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np

from agentic_nav.camera import Frame, FrameSource
from agentic_nav.fc_link import BaseLink
from agentic_nav.geometry import Pose, rot_z, wrap_pi

D435I_K = dict(fx=603.79, fy=603.17, cx=330.25, cy=253.60, width=640, height=480)


class PointMassLink(BaseLink):
    """Point-mass multicopter: first-order position response (tau) with speed/climb/yaw-rate limits. A test double
    of a link (it was agentic_nav.fc_link.KinematicLink, the Python simulator's vehicle, removed on 30 November
    2026): nothing in the project runs on it, the tests use it as a link that takes setpoints."""
    kind = "kinematic"
    may_command = True

    def __init__(self, xyz=(0, 0, 0), yaw_deg=90.0, rate_hz=50.0, max_speed=2.0, max_climb=1.0,
                 max_yaw_rate_deg=90.0, tau=0.35):
        super().__init__("sitl")
        self.p = np.array(xyz, float)
        self.yaw = math.radians(yaw_deg)
        self.target = self.p.copy()
        self.target_yaw = self.yaw
        self.armed, self.flight_mode = False, "GUIDED"
        self.rate_hz, self.max_speed, self.max_climb = rate_hz, max_speed, max_climb
        self.max_yaw_rate, self.tau = math.radians(max_yaw_rate_deg), tau
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.trace = []                          # (t, x, y, z, yaw) at 10 Hz for plots

    def start(self):
        self._push()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="kinematic")
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def _push(self):
        self.poses.add(Pose(time.time(), self.p.copy(), rot_z(self.yaw)))
        self.counts["pose"] += 1

    def _loop(self):
        dt = 1.0 / self.rate_hz
        last_trace = 0.0
        while not self._stop.wait(dt):
            with self._lock:
                if self.armed:
                    e = self.target - self.p
                    v = e / max(self.tau, dt)
                    vh = np.linalg.norm(v[:2])
                    if vh > self.max_speed:
                        v[:2] *= self.max_speed / vh
                    v[2] = float(np.clip(v[2], -self.max_climb, self.max_climb))
                    self.p = self.p + v * dt
                    if self.p[2] < 0:
                        self.p[2] = 0.0
                    dy = wrap_pi(self.target_yaw - self.yaw)
                    self.yaw = wrap_pi(self.yaw + float(np.clip(dy, -self.max_yaw_rate * dt, self.max_yaw_rate * dt)))
                    if self.flight_mode == "LAND" and self.p[2] < 0.05:
                        self.armed = False
            self._push()
            now = time.time()
            if now - last_trace >= 0.1:
                self.trace.append((now, *self.p.tolist(), self.yaw))
                last_trace = now

    def state(self):
        return {"connected": True, "armed": self.armed, "mode": self.flight_mode,
                "landed": bool(self.p[2] < 0.1), "battery": None}

    def command_gate(self):
        if not self.armed:
            return False, "not armed"
        if self.flight_mode != "GUIDED":
            return False, f"mode {self.flight_mode} != GUIDED"
        return True, "ok"

    def _send(self, xyz, yaw):
        with self._lock:
            self.target, self.target_yaw = xyz.copy(), yaw

    def can_takeoff(self):
        return True

    def takeoff(self, alt):
        with self._lock:
            self.armed, self.flight_mode = True, "GUIDED"
            self.target = np.array([self.p[0], self.p[1], alt])
            self.target_yaw = self.yaw
        return True, "kinematic takeoff"

    def land(self):
        with self._lock:
            self.flight_mode = "LAND"
            self.target = np.array([self.p[0], self.p[1], 0.0])
        return True, "kinematic land"


class StillCamera(FrameSource):
    """A fixed scene at fps: grey image, depth of a flat floor ground_z below a level camera at the link's height
    (no obstacles), stamped now. Enough for the map, the gate's freshness checks and the console."""
    name = "still"

    def __init__(self, link, K=None, fps=15.0, max_depth_m=8.0):
        super().__init__()
        self.link, self.K, self.fps, self.max_depth = link, dict(K or D435I_K), fps, max_depth_m
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self.state = "streaming"
        self._thread = threading.Thread(target=self._loop, daemon=True, name="still-camera")
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def _loop(self):
        K = self.K
        h, w = K["height"], K["width"]
        v = (np.arange(h, dtype=np.float32)[:, None] - K["cy"]) / K["fy"]          # down per unit depth
        seq = 0
        while not self._stop.wait(1.0 / self.fps):
            p = self.link.latest_pose()
            z = float(p.t[2]) if p is not None else 1.5
            with np.errstate(divide="ignore"):
                d = np.where(v > 1e-3, z / np.maximum(v, 1e-3), 0.0)
            depth = np.repeat(np.where(d < self.max_depth, d, 0.0).astype(np.float32), w, axis=1)
            color = np.full((h, w, 3), 128, np.uint8)
            self._publish(Frame(color, depth, time.time(), seq, dict(K), p))
            seq += 1


class BlindModel:
    """A model server that answers at once and sees nothing (where a mission needs a model to start)."""
    name = "blind"

    def __init__(self, latency_s=0.05):
        self.latency_s = latency_s

    def ready(self):
        return True

    def info(self):
        return {"backend": "blind", "ready": True, "model": "blind"}

    def point_at_pose(self, frame, pose, target):
        time.sleep(self.latency_s)
        return {"points": [], "text": "There are none.", "timing": {"model_ms": self.latency_s * 1000}}

    def ask(self, image, question, max_crops=None, max_tokens=96):
        time.sleep(self.latency_s)
        return {"text": "No.", "timing": {"model_ms": self.latency_s * 1000}}


class Box:
    """An axis-aligned box on the ground (a cylinder is given as its bounding box)."""

    def __init__(self, label, center, size, color=(150, 150, 150)):
        self.label = label
        self.center = np.asarray(center, float)
        self.size = np.asarray(size, float)
        self.color = np.asarray(color, np.uint8)

    @property
    def lo(self):
        return self.center - self.size / 2

    @property
    def hi(self):
        return self.center + self.size / 2

    def surface_distance(self, xy) -> float:
        """Horizontal distance from a point to the footprint (negative inside)."""
        d = np.abs(np.asarray(xy, float)[:2] - self.center[:2]) - self.size[:2] / 2
        return float(np.linalg.norm(np.maximum(d, 0)) + min(max(d[0], d[1]), 0))


class BoxScene:
    """Boxes on flat ground at z = 0, ray cast into colour and depth (exact, no noise). A few lines instead of the
    removed Python simulator's renderer, for tests that need an image whose geometry is known."""

    def __init__(self, boxes, ground_color=(118, 122, 128), sky_color=(200, 200, 205)):
        self.boxes = list(boxes)
        self.ground_color, self.sky_color = np.asarray(ground_color, np.uint8), np.asarray(sky_color, np.uint8)

    def find(self, label):
        return [b for b in self.boxes if b.label == label]

    def _rays(self, K, step=1):
        key = (tuple(sorted(K.items())), step)
        if getattr(self, "_key", None) != key:
            vs, us = np.mgrid[0:K["height"]:step, 0:K["width"]:step].astype(np.float32)
            self._ray = np.stack([(us + 0.5 - K["cx"]) / K["fx"], (vs + 0.5 - K["cy"]) / K["fy"], np.ones_like(us)],
                                 axis=-1).reshape(-1, 3)
            self._key = key
        return self._ray

    def render(self, R, t, K=None, max_depth=10.0, step=1):
        """Colour and depth; step > 1 casts every step-th pixel and repeats it (faster, for live test cameras)."""
        K = dict(K or D435I_K)
        D = self._rays(K, step) @ np.asarray(R, np.float32).T          # world direction per unit optical depth, (N, 3)
        D = np.where(np.abs(D) < 1e-9, 1e-9, D)
        inv = 1.0 / D
        t = np.asarray(t, np.float32)
        best = np.where(D[:, 2] < -1e-6, -t[2] * inv[:, 2], np.inf).astype(np.float32)
        color = np.where(np.isfinite(best)[:, None], self.ground_color, self.sky_color).astype(np.uint8)
        for b in self.boxes:
            t1, t2 = (b.lo.astype(np.float32) - t) * inv, (b.hi.astype(np.float32) - t) * inv
            near = np.minimum(t1, t2).max(axis=1)
            far = np.maximum(t1, t2).min(axis=1)
            hit = (near <= far) & (near > 1e-6) & (near < best)
            best[hit] = near[hit]
            color[hit] = b.color
        h, w = -(-K["height"] // step), -(-K["width"] // step)
        depth = np.where(np.isfinite(best) & (best < max_depth), best, 0.0).astype(np.float32)
        color, depth = color.reshape(h, w, 3), depth.reshape(h, w)
        if step > 1:
            color = np.repeat(np.repeat(color, step, 0), step, 1)[:K["height"], :K["width"]]
            depth = np.repeat(np.repeat(depth, step, 0), step, 1)[:K["height"], :K["width"]]
        return np.ascontiguousarray(color), np.ascontiguousarray(depth)


def box(label, center, size, color=(150, 150, 150)):
    return Box(label, center, size, color)


def cylinder(label, center, radius, height, color=(150, 150, 150)):
    return Box(label, center, (2 * radius, 2 * radius, height), color)


# The two indoor scenes the agent's tool tests use (they were config/worlds/lab_room.yaml and two_rooms.yaml).
SCENES = {
    "lab_room": [
        box("north wall", (0.0, 7.0, 1.4), (10.0, 0.2, 2.8), (215, 215, 210)),
        box("south wall", (0.0, -1.0, 1.4), (10.0, 0.2, 2.8), (215, 215, 210)),
        box("west wall", (-5.0, 3.0, 1.4), (0.2, 8.0, 2.8), (205, 210, 215)),
        box("east wall", (5.0, 3.0, 1.4), (0.2, 8.0, 2.8), (205, 210, 215)),
        box("table", (0.0, 3.0, 0.75), (3.0, 1.0, 1.5), (190, 150, 100)),
        box("tall cabinet", (-3.5, 5.5, 1.0), (1.0, 0.6, 2.0), (90, 90, 100)),
        box("orange box", (3.8, 5.5, 0.3), (0.6, 0.6, 0.6), (240, 140, 30)),
        cylinder("blue trash can", (-3.8, 0.5, 0.4), 0.25, 0.8, (40, 80, 200)),
    ],
    "two_rooms": [
        box("south wall", (0.0, -1.5, 1.4), (10.0, 0.2, 2.8), (215, 215, 210)),
        box("west wall", (-5.0, 6.25, 1.4), (0.2, 15.5, 2.8), (205, 210, 215)),
        box("east wall", (5.0, 6.25, 1.4), (0.2, 15.5, 2.8), (205, 210, 215)),
        box("north wall", (0.0, 14.0, 1.4), (10.0, 0.2, 2.8), (215, 215, 210)),
        box("dividing wall west", (-2.3, 7.0, 1.4), (5.4, 0.2, 2.8), (225, 222, 205)),
        box("dividing wall east", (3.8, 7.0, 1.4), (2.4, 0.2, 2.8), (225, 222, 205)),
        box("door frame left", (0.34, 7.0, 1.25), (0.12, 0.3, 2.5), (110, 70, 40)),
        box("door frame right", (2.66, 7.0, 1.25), (0.12, 0.3, 2.5), (110, 70, 40)),
        box("door frame top", (1.5, 7.0, 2.56), (2.44, 0.3, 0.12), (110, 70, 40)),
        box("wall above the doorway", (1.5, 7.0, 2.71), (2.2, 0.2, 0.18), (225, 222, 205)),
        box("table", (-2.6, 3.2, 0.75), (1.6, 1.0, 1.5), (190, 150, 100)),
        box("red box", (3.6, 2.4, 0.5), (0.8, 0.8, 1.0), (215, 40, 40)),
        cylinder("blue barrel", (-3.6, 0.0, 0.5), 0.35, 1.0, (40, 80, 200)),
        cylinder("green pillar", (-2.8, 11.5, 1.2), 0.3, 2.4, (40, 160, 70)),
        box("yellow box", (3.4, 11.8, 0.5), (0.9, 0.9, 1.0), (235, 205, 40)),
        box("orange cabinet", (0.2, 13.4, 0.9), (1.4, 0.6, 1.8), (240, 140, 30)),
    ],
}


class SceneCamera(FrameSource):
    """A BoxScene seen from the pose the link reports, at fps (colour + depth, stamped with that pose)."""
    name = "scene"

    def __init__(self, scene, link, cam_model_factory, fps=15.0, K=None):
        super().__init__()
        self.scene, self.link, self.fps = scene, link, fps
        self.K = dict(K or D435I_K)
        self.cam = cam_model_factory(self.K)
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self.state = "streaming"
        self._thread = threading.Thread(target=self._loop, daemon=True, name="scene-camera")
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def _loop(self):
        while not self._stop.wait(1.0 / self.fps):
            pose = self.link.latest_pose()
            if pose is None:
                continue
            rgb, depth = self.scene.render(*self.cam.cam_to_world(pose), self.K, step=4)
            self._publish(Frame(rgb, depth, pose.stamp, self.n_frames, dict(self.K), pose))


class PointingModel:
    """The model's pointing, for tests: the pixel of the centre of every box whose label is the target phrase (or
    is contained in it), when in front of the camera and not hidden. Answers yes/no by the labels. Not a model."""
    wants_pose = True
    name = "pointing-stand-in"

    def __init__(self, scene, cam_model, latency_s=0.05):
        self.scene, self.cam, self.latency_s = scene, cam_model, latency_s

    def ready(self):
        return True

    def info(self):
        return {"backend": self.name, "ready": True, "model": self.name}

    def _match(self, target):
        t = " ".join(str(target).lower().split())
        return [b for b in self.scene.boxes if b.label == t or b.label in t]

    def point_at_pose(self, frame, pose, target):
        time.sleep(self.latency_s)
        pts = []
        R, t = self.cam.cam_to_world(pose)
        for b in self._match(target):
            u, v, front = self.cam.world_to_pixel(pose, b.center)
            u, v = float(u[0]), float(v[0])
            if not front[0] or not (0 <= u < self.cam.width and 0 <= v < self.cam.height):
                continue
            z_obj = float(((b.center - t) @ R)[2])
            z_img = float(frame.depth[int(v), int(u)])
            if z_img > 0 and z_img < z_obj - float(np.max(b.size)) - 0.3:
                continue                              # something nearer in front of it
            pts.append({"x": u, "y": v})
        text = " ".join(f'<points coords="1 {i + 1} {p["x"]:.0f} {p["y"]:.0f}">{target}</points>' for i, p in enumerate(pts))
        return {"points": pts, "text": text or "There are none.", "timing": {"model_ms": self.latency_s * 1000}}

    def ask(self, image, question, max_crops=None, max_tokens=96):
        import re
        time.sleep(self.latency_s)
        m = re.match(r"Is there an? (.+?) in this image", question)
        if m:
            return {"text": "Yes." if self._match(m.group(1)) else "No.", "timing": {"model_ms": self.latency_s * 1000}}
        return {"text": "I see: " + ", ".join(b.label for b in self.scene.boxes),
                "timing": {"model_ms": self.latency_s * 1000}}
