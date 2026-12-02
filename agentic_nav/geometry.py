"""Frames, rotations, poses and pose interpolation.

world  ENU (x east, y north, z up), origin = flight-controller home (MAVROS local_position frame)
body   FLU (x forward, y left, z up)      -- MAVROS base_link
camera optical (x right, y down, z forward) -- RealSense convention
NED/FRD are only used at the MAVLink boundary (fc_link.py)."""
from __future__ import annotations

import bisect
import math
import threading
import time
from dataclasses import dataclass

import numpy as np

# optical -> FLU-aligned camera body:  x_flu = z_opt, y_flu = -x_opt, z_flu = -y_opt
R_FLU_OPT = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
# NED <-> ENU (both directions are the same matrix)
R_ENU_NED = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
# FRD <-> FLU
R_FLU_FRD = np.diag([1.0, -1.0, -1.0])


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def rpy_to_R(roll, pitch, yaw):
    """Z-Y-X (yaw, pitch, roll) intrinsic rotation, angles in rad."""
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def R_to_quat(R) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z)."""
    R = np.asarray(R, float)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def quat_to_R(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def slerp(q0, q1, t: float) -> np.ndarray:
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - t) * th) * q0 + math.sin(t * th) * q1) / math.sin(th)


def yaw_of_R(R) -> float:
    """Heading of the body x axis in the world (ENU: 0 = east, +pi/2 = north)."""
    return math.atan2(R[1, 0], R[0, 0])


@dataclass
class Pose:
    """Body pose in the world: p_world = R @ p_body + t."""
    stamp: float               # epoch seconds (host clock)
    t: np.ndarray              # (3,) position, ENU
    R: np.ndarray              # (3, 3) body FLU -> world ENU

    @property
    def yaw(self) -> float:
        return yaw_of_R(self.R)

    @staticmethod
    def from_xyz_yaw(stamp, xyz, yaw) -> "Pose":
        return Pose(stamp, np.asarray(xyz, float).copy(), rot_z(yaw))

    def as_dict(self) -> dict:
        return {"stamp": round(self.stamp, 4), "xyz": [round(float(v), 3) for v in self.t],
                "yaw_deg": round(math.degrees(self.yaw), 2)}


class PoseBuffer:
    """Time-ordered pose history; interpolates the pose at a camera frame's capture time.

    Interpolation: linear position, slerp attitude. Queries outside the buffered span clamp to
    the nearest end, but report how far outside they were so callers can reject stale data."""

    def __init__(self, span_s: float = 10.0):
        self.span_s = span_s
        self._t: list[float] = []
        self._p: list[np.ndarray] = []
        self._q: list[np.ndarray] = []
        self._lock = threading.Lock()

    def add(self, pose: Pose):
        q = R_to_quat(pose.R)
        with self._lock:
            if self._t and pose.stamp <= self._t[-1]:
                if pose.stamp == self._t[-1]:
                    self._p[-1], self._q[-1] = pose.t.copy(), q
                return
            self._t.append(pose.stamp)
            self._p.append(pose.t.copy())
            self._q.append(q)
            cut = bisect.bisect_left(self._t, pose.stamp - self.span_s)
            if cut > 0:
                del self._t[:cut], self._p[:cut], self._q[:cut]

    def rate_hz(self, window_s: float = 2.0, now: float | None = None) -> float:
        """Poses per second over the last window_s (receive time)."""
        now = time.time() if now is None else now
        with self._lock:
            return (len(self._t) - bisect.bisect_left(self._t, now - window_s)) / window_s

    def latest(self) -> Pose | None:
        with self._lock:
            if not self._t:
                return None
            return Pose(self._t[-1], self._p[-1].copy(), quat_to_R(self._q[-1]))

    def at(self, stamp: float) -> tuple[Pose | None, float]:
        """(pose at `stamp`, gap_s) where gap_s is how far `stamp` lies outside the buffer (0 inside)."""
        with self._lock:
            n = len(self._t)
            if n == 0:
                return None, math.inf
            i = bisect.bisect_left(self._t, stamp)
            if i == 0:
                return Pose(stamp, self._p[0].copy(), quat_to_R(self._q[0])), self._t[0] - stamp
            if i >= n:
                return Pose(stamp, self._p[-1].copy(), quat_to_R(self._q[-1])), stamp - self._t[-1]
            t0, t1 = self._t[i - 1], self._t[i]
            a = (stamp - t0) / (t1 - t0) if t1 > t0 else 0.0
            p = (1 - a) * self._p[i - 1] + a * self._p[i]
            q = slerp(self._q[i - 1], self._q[i], a)
            return Pose(stamp, p, quat_to_R(q)), 0.0


class CameraModel:
    """Pinhole intrinsics + the camera's mounting on the body."""

    def __init__(self, fx, fy, cx, cy, width, height, mount_xyz=(0, 0, 0), roll_deg=0.0,
                 pitch_down_deg=0.0, yaw_deg=0.0):
        self.fx, self.fy, self.cx, self.cy = float(fx), float(fy), float(cx), float(cy)
        self.width, self.height = int(width), int(height)
        # camera-body (FLU-aligned) orientation on the drone; positive pitch about +y (left) tilts x down
        R_b_cb = rpy_to_R(math.radians(roll_deg), math.radians(pitch_down_deg), math.radians(yaw_deg))
        self.R_body_cam = R_b_cb @ R_FLU_OPT            # optical -> body
        self.t_body_cam = np.asarray(mount_xyz, float)

    @staticmethod
    def from_cfg(K: dict, cam_cfg) -> "CameraModel":
        return CameraModel(K["fx"], K["fy"], K["cx"], K["cy"], K["width"], K["height"], cam_cfg.mount_xyz,
                           cam_cfg.mount_roll_deg, cam_cfg.mount_pitch_down_deg, cam_cfg.mount_yaw_deg)

    def K_dict(self) -> dict:
        return {"fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy, "width": self.width,
                "height": self.height}

    def deproject(self, u, v, z) -> np.ndarray:
        """Pixel + depth along the optical axis -> optical-frame point(s). Works on arrays."""
        u, v, z = np.asarray(u, float), np.asarray(v, float), np.asarray(z, float)
        return np.stack([(u - self.cx) / self.fx * z, (v - self.cy) / self.fy * z, z], axis=-1)

    def project(self, p_opt) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Optical-frame point(s) -> (u, v, in_front)."""
        p = np.atleast_2d(np.asarray(p_opt, float))
        z = p[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.fx * p[:, 0] / z + self.cx
            v = self.fy * p[:, 1] / z + self.cy
        return u, v, z > 1e-6

    def cam_to_world(self, pose: Pose):
        """(R, t) taking optical-frame points to the world: p_w = R @ p_c + t."""
        R = pose.R @ self.R_body_cam
        t = pose.R @ self.t_body_cam + pose.t
        return R, t

    def world_to_pixel(self, pose: Pose, p_world):
        R, t = self.cam_to_world(pose)
        p_c = (np.atleast_2d(np.asarray(p_world, float)) - t) @ R      # R^T (p - t), row-vector form
        return self.project(p_c)


def depth_at(depth_m: np.ndarray, u: float, v: float, win: int = 7, min_d=0.1, max_d=20.0) -> float | None:
    """Robust depth around a pixel: median of the valid values in a win x win patch, or None
    when fewer than a fifth of the patch is valid (edges, holes)."""
    h, w = depth_m.shape
    x, y = int(round(u)), int(round(v))
    if not (0 <= x < w and 0 <= y < h):
        return None
    r = win // 2
    patch = depth_m[max(0, y - r):min(h, y + r + 1), max(0, x - r):min(w, x + r + 1)]
    valid = patch[(patch > min_d) & (patch < max_d)]
    return float(np.median(valid)) if valid.size >= max(3, patch.size // 5) else None


def depth_in_box(depth_m: np.ndarray, box_xyxy, shrink=0.5, min_d=0.1, max_d=20.0) -> float | None:
    """Depth of a detected object: 30th percentile of valid depth in the central part of its box
    (the low percentile favours the object over the background seen around it)."""
    x0, y0, x1, y1 = box_xyxy
    cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * shrink / 2, (y1 - y0) * shrink / 2
    h, w = depth_m.shape
    xa, xb = int(max(0, cx - hw)), int(min(w, cx + hw + 1))
    ya, yb = int(max(0, cy - hh)), int(min(h, cy + hh + 1))
    if xb <= xa or yb <= ya:
        return None
    patch = depth_m[ya:yb, xa:xb]
    valid = patch[(patch > min_d) & (patch < max_d)]
    return float(np.percentile(valid, 30)) if valid.size >= max(5, patch.size // 10) else None
