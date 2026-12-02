"""The drone console's Livox MID-360 (/mavros/livox/lidar) as a second sensor for the 3D map. Opt-in: --lidar.

Why: the RealSense sees ~87 deg ahead out to the 8 m `camera.max_depth_m`; the MID-360 sees 360 deg out to
~40 m and catches thin poles the stereo depth misses. Its rays go into the same log-odds voxel map
(mapping.VoxelMap.integrate), so the flight-band projection, costmap and the safety filter are unchanged:
ground returns stay below `map.ground_z_m + obstacle_min_height_m` and never become obstacles, and the
"seen free" space the far-target approach needs reaches as far as the LiDAR rays do.

Frames: the LiDAR frame is FLU-like (x forward, y left, z up, as the MID-360 publishes `livox_frame`); its
mount is p_body = Rz(yaw) Ry(pitch) Rx(roll) p_lidar + mount_xyz (the camera's convention without the optical
rotation). A MID-360 hung upside down under the drone has roll 180 deg.

Mount guard: a wrong mount would put the ground above the drone or tilt every obstacle. LiDAR rays are not
integrated until the mount is verified (lidar.require_level_ground), and a clearly wrong mount turns integration
off again, with the reason shown in the preflight card. The MID-360's own IMU decides when it is available (it says
which way is up with nothing in view; a cloud alone cannot: on real clouds a horizontal slice through the walls
looks like level ground). Without an IMU (a recording that has none) the ground plane decides, and the ground is
the lowest surface with nothing below it. Yaw cannot be checked by either: scripts/calibrate_lidar_camera.py
measures it against the depth camera. Track: the cloud's header stamp is used when it is on the host clock (the
console's driver stamps it so); otherwise its arrival time minus one scan.

Real MID-360 clouds carry a point for every laser shot: shots with no return are exactly (0, 0, 0), about half of
a scan indoors. They are dropped by the min_range filters here."""
from __future__ import annotations

import collections
import math
import threading
import time
from dataclasses import dataclass

import numpy as np

from .geometry import rpy_to_R

FLOAT32 = 7


@dataclass
class Cloud:
    xyz: np.ndarray          # (N, 3) float32, LiDAR frame
    stamp: float             # start of the scan, host epoch seconds
    seq: int
    frame: str
    clock: str               # header | arrival


def parse_cloud(fields, height, width, point_step, row_step, data, is_bigendian=False) -> np.ndarray:
    """PointCloud2 bytes -> finite xyz (N, 3) float32. fields: [(name, offset, datatype, count)]."""
    offs = {n: o for n, o, dt, c in fields if n in ("x", "y", "z") and dt == FLOAT32 and c == 1}
    if len(offs) != 3:
        raise ValueError("point cloud has no float32 x, y, z")
    n = int(width) * int(height)
    if n == 0:
        return np.empty((0, 3), np.float32)
    if int(height) == 1 and len(data) == n * int(point_step):
        row_step = n * int(point_step)                          # dense clouds that keep a stale row_step
    if not 12 <= int(point_step) <= 256 or len(data) < int(row_step) * int(height) or int(row_step) < int(width) * int(point_step):
        raise ValueError("inconsistent point cloud layout")
    kind = ">f4" if is_bigendian else "<f4"
    cols = [np.ndarray((int(height), int(width)), dtype=kind, buffer=data, offset=offs[a],
                       strides=(int(row_step), int(point_step))).reshape(-1) for a in "xyz"]
    xyz = np.stack(cols, axis=1).astype(np.float32)
    return xyz[np.isfinite(xyz).all(axis=1)]


@dataclass
class LidarMount:
    R: np.ndarray            # LiDAR -> body FLU
    t: np.ndarray            # LiDAR origin in the body

    @staticmethod
    def from_cfg(cfg) -> "LidarMount":
        return LidarMount(rpy_to_R(math.radians(cfg.mount_roll_deg), math.radians(cfg.mount_pitch_deg),
                                   math.radians(cfg.mount_yaw_deg)), np.asarray(cfg.mount_xyz, float))


def lidar_rays(xyz, pose, mount: LidarMount, min_range=0.6, max_range=20.0, max_points=8000):
    """LiDAR points -> (world endpoints, hit mask, LiDAR origin in the world) for VoxelMap.integrate.

    Points closer than min_range (the airframe, props, legs) are dropped. Points beyond max_range become
    free-space rays cut at max_range (no hit), as the depth camera's far pixels do."""
    xyz = np.asarray(xyz, np.float32)
    r = np.linalg.norm(xyz, axis=1)
    keep = r >= min_range
    xyz, r = xyz[keep], r[keep]
    if len(xyz) > max_points:
        idx = np.linspace(0, len(xyz) - 1, max_points).astype(np.int64)
        xyz, r = xyz[idx], r[idx]
    hit = r <= max_range
    scale = np.where(hit, 1.0, max_range / np.maximum(r, 1e-6)).astype(np.float32)
    xyz = xyz * scale[:, None]
    R_wl = pose.R @ mount.R
    origin = pose.R @ mount.t + pose.t
    return xyz.astype(np.float64) @ R_wl.T + origin, hit, origin


# ------------------------------------------------------------------------------------- ground guard
@dataclass
class Plane:
    normal: np.ndarray       # unit, sensor frame, pointing from the ground towards the sensor
    height: float            # sensor origin above the plane (m)
    inliers: int
    rms: float


def _ransac_plane(p, hint, cos_lim, inlier_m, min_inliers, iterations, rng):
    """(unit normal along hint, offset, inlier points) of the best supported near-level plane, or None."""
    if len(p) < max(3, min_inliers):
        return None
    best, best_n = None, 0
    for _ in range(iterations):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if n @ hint < 0:
            n = -n
        if n @ hint < cos_lim:
            continue
        off = -n @ a
        cnt = int(np.count_nonzero(np.abs(p @ n + off) < inlier_m))
        if cnt > best_n:
            best, best_n = (n, off), cnt
    if best is None or best_n < min_inliers:
        return None
    n, off = best
    for _ in range(3):
        inl = p[np.abs(p @ n + off) < inlier_m]
        c = inl.mean(axis=0)
        n = np.linalg.svd(inl - c, full_matrices=False)[2][-1]
        if n @ hint < 0:
            n = -n
        off = -n @ c
    return n, off, inl


def fit_ground_plane(xyz, up_hint, max_tilt_deg=25.0, inlier_m=0.05, min_range=0.5, max_range=15.0,
                     min_inliers=200, iterations=250, max_points=6000, seed=0, max_below_frac=0.10) -> Plane:
    """RANSAC + least-squares ground plane among the points below the sensor along up_hint.

    The ground is the lowest supported surface: a plane with more than max_below_frac of the points under it is
    a bench or tabletop, or a horizontal slice through walls, so the search goes on among the points below it.
    min_inliers separates real ground from what is left, on real MID-360 clouds: floors and pavement gave 254+
    inliers per cloud, wrong-side fits through wall tops 148-164."""
    hint = np.asarray(up_hint, float)
    hint = hint / np.linalg.norm(hint)
    p = np.asarray(xyz, float).reshape(-1, 3)
    d = np.linalg.norm(p, axis=1)
    p = p[(d >= min_range) & (d <= max_range) & (p @ hint < -0.05)]
    if len(p) < min_inliers:
        raise ValueError(f"only {len(p)} points below the sensor")
    rng = np.random.default_rng(seed)
    if len(p) > max_points:
        p = p[rng.choice(len(p), max_points, replace=False)]
    cos_lim = math.cos(math.radians(max_tilt_deg))
    for _ in range(6):                               # each pass keeps only points under the last plane
        found = _ransac_plane(p, hint, cos_lim, inlier_m, min_inliers, iterations, rng)
        if found is None:
            break
        n, off, inl = found
        if off <= 0:
            raise ValueError("the fitted plane is not below the sensor")
        below = p @ n + off < -3.0 * inlier_m
        if np.count_nonzero(below) <= max_below_frac * len(p):
            res = inl @ n + off
            return Plane(n, float(off), len(inl), float(np.sqrt(np.mean(res ** 2))))
        p = p[below]
    raise ValueError("no ground plane within the tilt limit")


def mount_tilt_from_up(up_sensor, up_body=(0.0, 0.0, 1.0), yaw_rad=0.0) -> tuple[float, float]:
    """(pitch, roll) in rad of a mount R = Rz(yaw) Ry(pitch) Rx(roll) that maps the up direction measured in the
    sensor frame (ground normal, or gravity from an IMU at rest) onto up in the body (0, 0, 1) for a level
    vehicle). Yaw is not observable from the ground and is given."""
    h = np.asarray(up_sensor, float) / np.linalg.norm(up_sensor)
    w = np.asarray(up_body, float) / np.linalg.norm(up_body)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    w = np.array([c * w[0] + s * w[1], -s * w[0] + c * w[1], w[2]])          # Rz(yaw)^T w
    # Ry(pitch) Rx(roll) h = w; Rx keeps x, so cos(pitch) w.x - sin(pitch) w.z = h.x
    a, b = w[0], -w[2]
    r = math.hypot(a, b)
    if r < 1e-9:
        raise ValueError("the sensor looks straight up or down: tilt undefined")
    beta = math.atan2(b, a)
    spread = math.acos(max(-1.0, min(1.0, h[0] / r)))
    wrap = lambda x: (x + math.pi) % (2 * math.pi) - math.pi                  # noqa: E731
    pitch = min((wrap(beta + spread), wrap(beta - spread)), key=abs)
    cp, sp = math.cos(pitch), math.sin(pitch)
    roll = wrap(math.atan2(sp * w[0] + cp * w[2], w[1]) - math.atan2(h[2], h[1]))
    return pitch, roll


def best_ground_plane(xyz, hints, **kw) -> Plane:
    """Ground fit for the best supported of several up hints (an upright or an upside-down mount)."""
    best, err = None, "no hints"
    for hint in hints:
        try:
            pl = fit_ground_plane(xyz, hint, **kw)
        except ValueError as exc:
            err = str(exc)
            continue
        if best is None or pl.inliers > best.inliers:
            best = pl
    if best is None:
        raise ValueError(err)
    return best


class ImuGravity:
    """Which way is up in the LiDAR frame, from the MID-360's built-in IMU (200 Hz, in g).

    At rest or in a steady hover the accelerometer reads +1 g along world up. While the vehicle accelerates or turns
    the reading is not gravity, so the state is then 'moving' and callers keep their last verdict."""
    MIN_SAMPLES = 20
    MAX_GYRO_RAD_S = 0.35
    ACCEL_G_TOL = 0.10
    G = 9.80665

    def __init__(self, window_s=0.5, max_age_s=0.5):
        self.window, self.max_age = float(window_s), float(max_age_s)
        self._buf = collections.deque()
        self._lock = threading.Lock()
        self.n = 0

    def offer(self, accel, gyro, now=None):
        now = time.time() if now is None else now
        with self._lock:
            self._buf.append((now, *accel, *gyro))
            self.n += 1
            while self._buf[0][0] < now - self.window:
                self._buf.popleft()

    def gravity(self, now=None):
        """(unit up vector in the LiDAR frame, or None; state: none | steady | moving)."""
        now = time.time() if now is None else now
        with self._lock:
            s = np.array(self._buf, float) if self._buf else None
        if s is None or len(s) < self.MIN_SAMPLES or now - s[-1, 0] > self.max_age:
            return None, "none"
        a = s[:, 1:4]
        if np.median(np.linalg.norm(a, axis=1)) > 5.0:           # a driver that reports m/s^2 instead of g
            a = a / self.G
        mean = a.mean(axis=0)
        norm = float(np.linalg.norm(mean))
        if abs(norm - 1.0) > self.ACCEL_G_TOL or float(np.linalg.norm(s[:, 4:7], axis=1).mean()) > self.MAX_GYRO_RAD_S:
            return None, "moving"
        return mean / norm, "steady"

    def info(self) -> dict:
        up, state = self.gravity()
        return {"state": state, "samples": self.n, "up": None if up is None else [round(float(v), 4) for v in up]}


class GroundCheck:
    """Is the LiDAR mount consistent with gravity (its IMU) or else the ground? (status unverified | ok | fail)"""

    def __init__(self, mount: LidarMount, tol_deg=8.0, every_s=2.0, roll_deg=0.0, gravity_tol_deg=15.0):
        self.mount, self.tol, self.every = mount, float(tol_deg), float(every_s)
        self.gravity_tol = float(gravity_tol_deg)
        self.roll_deg = float(roll_deg)
        self.status, self.reason = "unverified", "waiting for a cloud that shows the ground"
        self.tilt_deg = self.height_m = None
        self.method = None                   # gravity | ground: what the last verdict was based on
        self._t = -math.inf                  # the first cloud is always checked

    def _check_gravity(self, xyz, up_l, up_meas) -> str:
        self.method = "gravity"
        self.tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(up_l @ up_meas)))))
        try:
            self.height_m = fit_ground_plane(xyz, up_l).height   # for display only: the IMU has decided
        except ValueError:
            self.height_m = None
        if self.tilt_deg <= self.gravity_tol:
            ground = "" if self.height_m is None else f", ground {self.height_m:.2f} m below the LiDAR"
            self.status = "ok"
            self.reason = f"the LiDAR's IMU agrees with the mount within {self.tilt_deg:.1f} deg{ground}"
        elif self.tilt_deg > 90.0:
            self.status = "fail"
            self.reason = (f"the LiDAR's IMU says it is the other way up than lidar.mount_roll_deg {self.roll_deg:+.0f} "
                           f"({self.tilt_deg:.0f} deg off; scripts/calibrate_lidar.py measures the mount)")
        else:
            self.status = "fail"
            self.reason = (f"the LiDAR's IMU is {self.tilt_deg:.0f} deg off this mount: check lidar.mount_* "
                           "(scripts/calibrate_lidar.py measures them)")
        return self.status

    def update(self, xyz, pose, now=None, gravity=None) -> str:
        """gravity: ImuGravity.gravity() of the LiDAR, or None. Without a usable IMU the ground plane decides."""
        now = time.time() if now is None else now
        if now - self._t < self.every:
            return self.status
        self._t = now
        R_wl = pose.R @ self.mount.R
        up_l = R_wl.T @ np.array([0.0, 0.0, 1.0])                # world up, as the mount says the LiDAR sees it
        up_meas, state = gravity if gravity is not None else (None, "none")
        if state == "moving":
            if self.status == "unverified":
                self.reason = "waiting for the vehicle to be steady (the LiDAR's IMU shows it moving)"
            return self.status
        if state == "steady":
            return self._check_gravity(xyz, up_l, up_meas)
        self.method = "ground"
        try:
            pl = fit_ground_plane(xyz, up_l)
        except ValueError:
            try:
                fit_ground_plane(xyz, -up_l, min_inliers=400)
            except ValueError:
                if self.status == "unverified":
                    self.reason = "no ground in view yet (needs open ground within 15 m)"
                return self.status
            self.status = "fail"
            self.reason = (f"the ground appears ABOVE the LiDAR with lidar.mount_roll_deg {self.roll_deg:+.0f}: is "
                           "the MID-360 the other way up? (scripts/calibrate_lidar.py measures the mount)")
            return self.status
        n_w = R_wl @ pl.normal
        self.tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(n_w[2])))))
        self.height_m = pl.height
        if self.tilt_deg <= self.tol:
            self.status = "ok"
            self.reason = f"ground level within {self.tilt_deg:.1f} deg, {pl.height:.2f} m below the LiDAR"
        else:
            self.status = "fail"
            self.reason = (f"the ground looks tilted {self.tilt_deg:.0f} deg with this mount: check lidar.mount_* "
                           "(scripts/calibrate_lidar.py measures them)")
        return self.status

    def info(self) -> dict:
        return {"status": self.status, "reason": self.reason, "method": self.method,
                "tilt_deg": None if self.tilt_deg is None else round(self.tilt_deg, 2),
                "lidar_above_ground_m": None if self.height_m is None else round(self.height_m, 3)}


# ------------------------------------------------------------------------------------------- sources
class LidarSourceBase:
    name = "lidar"

    def __init__(self):
        self._cond = threading.Condition()
        self._latest: Cloud | None = None
        self.n = 0
        self.state, self.error = "starting", None
        self.rate_hz = 0.0
        self._rt, self._rn = time.time(), 0
        self.frame = None
        self.clock = None
        self.last_points = 0
        self.imu: ImuGravity | None = None

    def gravity(self):
        """ImuGravity.gravity() of this LiDAR, or None if the source has no IMU."""
        return None if self.imu is None else self.imu.gravity()

    def _publish(self, xyz, stamp, frame, clock):
        with self._cond:
            self._latest = Cloud(xyz, stamp, self.n, frame, clock)
            self.n += 1
            self._cond.notify_all()
        returns = int(np.count_nonzero(np.any(xyz != 0, axis=1)))     # shots with no return are (0, 0, 0)
        self.frame, self.clock, self.last_points, self.state = frame, clock, returns, "ready"
        now = time.time()
        if now - self._rt >= 2.0:
            self.rate_hz = round((self.n - self._rn) / (now - self._rt), 1)
            self._rt, self._rn = now, self.n

    def latest(self):
        with self._cond:
            return self._latest

    def wait_newer(self, seq, timeout=1.0):
        with self._cond:
            ok = self._cond.wait_for(lambda: self._latest is not None and self._latest.seq > seq, timeout)
            return self._latest if ok else None

    def info(self):
        age = None if self._latest is None else round(time.time() - self._latest.stamp, 2)
        return {"source": self.name, "state": self.state, "error": self.error, "hz": self.rate_hz, "clouds": self.n,
                "points": self.last_points, "frame": self.frame, "clock": self.clock, "age_s": age,
                "imu": None if self.imu is None else self.imu.info()}

    def start(self):
        return self

    def stop(self):
        pass


class BagLidarSource(LidarSourceBase):
    """LiDAR clouds from a console recording (fed by console_bag.ConsoleBagPlayer)."""
    name = "console_bag"

    def offer_cdr(self, data, shift):
        from .console_bag import decode_pointcloud2
        m = decode_pointcloud2(data)
        xyz = parse_cloud(m["fields"], m["height"], m["width"], m["point_step"], m["row_step"], m["data"],
                          m["is_bigendian"])
        self._publish(xyz, shift(m["stamp"]), m["frame"], "header")


class RosLidarSource(LidarSourceBase):
    """The console's MID-360 topic. Subscriber-only node; messages are taken serialized (raw) and decoded
    with console_bag's CDR reader, so a 0.5 MB cloud is not copied into Python objects."""
    name = "ros"

    def __init__(self, topic="/mavros/livox/lidar", scan_s=0.1, imu_topic=None):
        super().__init__()
        self.topic, self.scan_s, self.imu_topic = topic, float(scan_s), imu_topic
        self.node = None
        self._stop = threading.Event()
        self.counts = {"received": 0, "rejected": 0}

    def start(self):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import PointCloud2
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("agentic_nav_lidar", enable_rosout=False, start_parameter_services=False)
        self.node.create_subscription(PointCloud2, self.topic, self._on_cloud, qos_profile_sensor_data, raw=True)
        if self.imu_topic:
            from sensor_msgs.msg import Imu
            self.imu = ImuGravity()
            self.node.create_subscription(Imu, self.imu_topic, self._on_imu, qos_profile_sensor_data, raw=True)
        self._exec = SingleThreadedExecutor()
        self._exec.add_node(self.node)
        self._thread = threading.Thread(target=self._spin, daemon=True, name="ros-lidar")
        self._thread.start()
        self.state = "waiting for " + self.topic
        return self

    def _spin(self):
        while not self._stop.is_set():
            try:
                self._exec.spin_once(timeout_sec=0.1)
            except Exception as exc:
                if not self._stop.is_set():
                    self.error = repr(exc)
                    time.sleep(0.1)

    def _on_imu(self, data):
        from .console_bag import decode_imu
        try:
            m = decode_imu(data)
        except Exception as exc:
            self.error = f"IMU message rejected: {exc}"
            return
        self.imu.offer(m["accel"], m["gyro"])

    def _on_cloud(self, data):
        arrival = time.time()
        self.counts["received"] += 1
        try:
            from .console_bag import decode_pointcloud2
            m = decode_pointcloud2(data)
            xyz = parse_cloud(m["fields"], m["height"], m["width"], m["point_step"], m["row_step"], m["data"],
                              m["is_bigendian"])
        except Exception as exc:
            self.counts["rejected"] += 1
            self.error = f"cloud rejected: {exc}"
            return
        lag = arrival - m["stamp"]
        if -0.05 <= lag <= 1.0:
            stamp, clock = m["stamp"], "header"
        else:                                   # the sensor's own clock (no time sync): use the arrival time
            stamp, clock = arrival - self.scan_s, "arrival"
        self._publish(xyz, stamp, m["frame"], clock)

    def info(self):
        d = super().info()
        d.update(topic=self.topic, counts=dict(self.counts))
        return d

    def stop(self):
        self._stop.set()
        if getattr(self, "_thread", None):
            self._thread.join(timeout=2)
        if self.node is not None:
            try:
                self._exec.shutdown()
                self.node.destroy_node()
            except Exception:
                pass
            self.node = None
