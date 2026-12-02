"""The parked drone on the bench (link none): its pose, measured from the floor.

On the bench nothing reports the drone's attitude: NullLink holds the configured pose (link.bench_pose_xyz, level).
When the drone is put down somewhere else, or stands tilted (2026-11-12: camera 1.01 m above the floor and rolled
-6.9 deg, against 0.88 m and -1.2 deg configured), every depth pixel is placed wrong: 6 deg of roll lifts the floor
3 m to the side by 0.3 m, into the obstacle band, and the map fills with obstacles that are floor. Routes then fail
or detour through space the camera has not seen.

BenchLeveler fits the floor plane in the depth image every few seconds (fit_floor, RANSAC, as
scripts/calibrate_floor.py) and, once a few fits agree, sets the bench pose's roll, pitch and height so that the floor
lies level at map.ground_z_m. The heading stays the configured one (nothing on the bench measures it). A changed pose
invalidates the map, which is cleared and rebuilt. Fits that keep disagreeing mean the camera is moving (someone
carries the drone): the pose is left alone and the Preflight card says so."""
from __future__ import annotations

import math
import threading
import time

import numpy as np

from .geometry import Pose, rot_x, rot_y, rot_z


def fit_floor(depth, K, rng, iters=400, tol=0.02, tol_per_m=0.01, max_tilt_deg=30.0, stride=4):
    """RANSAC plane over the lower 45% of the image (optical frame). Returns (normal, d, inlier_frac) with the normal
    pointing down toward the floor (+y when the camera is level) and n.p + d = 0 on the floor (d = -camera height).

    Stereo depth error grows with distance and a level camera ~0.9 m up sees the floor only beyond ~2.3 m, so a
    point counts as an inlier within tol + tol_per_m * depth. Only planes within max_tilt_deg of level and points
    below the camera are considered (a table top or a tilted object must not win)."""
    h, w = depth.shape
    vs, us = np.mgrid[int(h * 0.55):h:stride, 0:w:stride]
    z = depth[vs, us]
    ok = (z > 0.3) & (z < 6.0)
    if ok.sum() < 200:
        return None
    u, v, z = us[ok], vs[ok], z[ok]
    P = np.stack([(u - K["cx"]) / K["fx"] * z, (v - K["cy"]) / K["fy"] * z, z], 1)
    P = P[P[:, 1] > 0.1]                    # below the camera (optical y points down)
    if len(P) < 200:
        return None
    tolz = tol + tol_per_m * P[:, 2]
    min_ny = math.cos(math.radians(max_tilt_deg))
    best, best_n = None, 0
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if n[1] < 0:                       # make it point down (+y optical), toward the floor
            n = -n
        if n[1] < min_ny:                  # not near level: a wall, a slope, a tilted object
            continue
        d = -n @ a
        inl = np.abs(P @ n + d) < tolz
        if inl.sum() > best_n:
            best_n, best = inl.sum(), inl
    if best is None:
        return None
    Q = P[best]
    c = Q.mean(0)
    _, _, vt = np.linalg.svd(Q - c)
    n = vt[2] if vt[2][1] >= 0 else -vt[2]
    d = -n @ c
    return n, d, best_n / len(P)


def camera_tilt(n_c) -> tuple[float, float]:
    """(pitch down, roll) of the camera relative to the floor, deg, from fit_floor's normal (positive roll = right side
    down, the sense of camera.mount_roll_deg)."""
    n = np.asarray(n_c, float)
    return math.degrees(math.atan2(n[2], n[1])), math.degrees(math.atan2(n[0], n[1]))


def level_pose(n_c, height: float, cam, pose0: Pose, ground_z: float = 0.0) -> Pose:
    """The body pose that puts the fitted floor (normal n_c in the optical frame, the camera `height` m above it) level
    at ground_z: pose0's heading and horizontal position, roll/pitch/height from the floor. cam: geometry.CameraModel."""
    R_bc = cam.R_body_cam
    down_b = R_bc @ (np.asarray(n_c, float) / np.linalg.norm(n_c))      # the floor's 'down' in the body frame
    # R = Rz(yaw) Ry(pitch) Rx(roll) must map down_b to world down (0, 0, -1); Rz keeps the vertical, so solve
    # Ry(pitch) Rx(roll) down_b = (0, 0, -1)  <=>  down_b = Rx(-roll) Ry(-pitch) (0, 0, -1)
    #                                                      = (sin p, -sin r cos p, -cos r cos p)
    pitch = math.asin(float(np.clip(down_b[0], -1.0, 1.0)))
    roll = math.atan2(-float(down_b[1]), -float(down_b[2]))
    R = rot_z(pose0.yaw) @ rot_y(pitch) @ rot_x(roll)
    t = pose0.t.copy()
    t[2] = ground_z + float(height) - float((R @ cam.t_body_cam)[2])
    return Pose(time.time(), t, R)


class BenchLeveler:
    """Keeps a NullLink's pose level with the floor the camera sees (see the module docstring). Thread-safe;
    update() is called with camera frames by a background loop; on_change(pose, text) runs when the pose is replaced."""
    PERIOD_S = 2.0          # one fit per this many seconds (~30-60 ms of CPU each)
    N_FITS = 5              # fits kept; a pose change needs MIN_AGREE of them to agree
    MIN_AGREE = 3
    MIN_INLIERS = 0.25      # fraction of the lower image that must lie on the plane
    MAX_TILT_DEG = 20.0     # a drone standing on a bench is never tilted more than this
    HEIGHT_RANGE = (0.05, 2.5)   # camera above the floor: from a drone standing on the floor (0.15 m) to a high shelf
    AGREE_DEG, AGREE_M = 1.5, 0.04
    CHANGE_DEG, CHANGE_M = 1.0, 0.03

    def __init__(self, link, cam, ground_z: float = 0.0, on_change=None):
        self.link, self.cam, self.ground_z = link, cam, float(ground_z)
        self.on_change = on_change
        self._fits: list = []                  # (stamp, n_c, height, inliers)
        self._rng = np.random.default_rng(0)
        self._lock = threading.Lock()
        self.state = "waiting"                 # waiting | no_floor | moving | level | levelled
        self.text = "no fit yet"
        self.applied: dict | None = None       # the last pose change: camera height, pitch, roll, time
        self.n_changes = 0
        self._last_t = 0.0

    def due(self, now: float | None = None) -> bool:
        return (now or time.time()) - self._last_t >= self.PERIOD_S

    def update(self, depth, K, now: float | None = None) -> bool:
        """One fit on this depth image. True if the bench pose was changed."""
        now = now or time.time()
        self._last_t = now
        r = fit_floor(depth, K, self._rng, max_tilt_deg=self.MAX_TILT_DEG)
        with self._lock:
            if r is None or r[2] < self.MIN_INLIERS or not (self.HEIGHT_RANGE[0] <= -r[1] <= self.HEIGHT_RANGE[1]):
                self._fits = [f for f in self._fits if now - f[0] < self.PERIOD_S * self.N_FITS * 2]
                if not self._fits:
                    self.state = "no_floor"
                    self.text = "no floor in the lower half of the view: the configured bench pose is used"
                return False
            self._fits.append((now, np.asarray(r[0], float), float(-r[1]), float(r[2])))
            self._fits = self._fits[-self.N_FITS:]
            fits = list(self._fits)
        if len(fits) < self.MIN_AGREE:
            return False
        last = fits[-self.MIN_AGREE:]
        ns = np.array([f[1] for f in last])
        hs = np.array([f[2] for f in last])
        n_mean = ns.mean(0)
        n_mean /= np.linalg.norm(n_mean)
        spread = max(math.degrees(math.acos(float(np.clip(n @ n_mean, -1, 1)))) for n in ns)
        if spread > self.AGREE_DEG or hs.max() - hs.min() > self.AGREE_M:
            with self._lock:
                self.state = "moving"
                self.text = (f"the floor moves between fits ({spread:.1f} deg, {hs.max() - hs.min():.2f} m): the camera is "
                             "being moved, the bench pose is not updated")
            return False
        h = float(np.median(hs))
        pose0 = self.link.latest_pose()
        R_wc = pose0.R @ self.cam.R_body_cam
        down_w = R_wc @ n_mean
        err_deg = math.degrees(math.acos(float(np.clip(-down_w[2], -1, 1))))
        cam_z = float((pose0.R @ self.cam.t_body_cam + pose0.t)[2]) - self.ground_z
        pitch, roll = camera_tilt(n_mean)
        desc = f"camera {h:.2f} m above the floor, pitched down {pitch:.1f} deg, roll {roll:.1f} deg"
        if err_deg <= self.CHANGE_DEG and abs(cam_z - h) <= self.CHANGE_M:
            with self._lock:
                self.state = "levelled" if self.applied else "level"
                self.text = (f"levelled from the floor: {desc}" if self.applied else
                             f"the configured bench pose matches the floor ({desc})")
            return False
        new = level_pose(n_mean, h, self.cam, pose0, self.ground_z)
        self.link.set_pose(new.t, new.R)
        with self._lock:
            self.applied = {"camera_height_m": round(h, 3), "pitch_down_deg": round(pitch, 1), "roll_deg": round(roll, 1),
                            "t": round(now, 1), "was_off_deg": round(err_deg, 1), "was_off_m": round(cam_z - h, 3)}
            self.n_changes += 1
            self.state = "levelled"
            self.text = f"levelled from the floor: {desc}"
            self._fits = []
        if self.on_change is not None:
            self.on_change(new, f"bench pose levelled from the floor ({desc}; it was {err_deg:.1f} deg and "
                                f"{cam_z - h:+.2f} m off): map cleared")
        return True

    def info(self) -> dict:
        with self._lock:
            return {"state": self.state, "text": self.text, "applied": self.applied, "changes": self.n_changes}
