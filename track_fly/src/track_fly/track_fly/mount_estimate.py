"""Sensor tilt and height from what the sensors themselves measure.

``config/vehicle_mounts.yaml`` must describe how the camera and the LiDAR sit
on the airframe. Two of its numbers can be measured by the sensors while the
vehicle stands still on flat ground, and those are the ones a tape measure gets
wrong most easily:

* **tilt** (camera pitch/roll, LiDAR roll/pitch): the direction of gravity seen
  by the sensor's IMU, or the normal of the ground plane in its depth/LiDAR
  points;
* **height above the ground**: the distance from the sensor to that plane.

Yaw about the vertical and the horizontal position on the airframe are not
observable this way; they keep the configured values.

The tilt found is relative to gravity (or the ground). It becomes the mount
angle relative to ``base_link`` by removing the vehicle's own attitude, from
the autopilot when it is available or declared as level.

Conventions are those of ``mounts.py``: ``base_link`` FLU; the camera mount is
``Rz(yaw) Ry(pitch_down) Rx(roll)`` applied to the optical frame (x right,
y down, z forward); the LiDAR mount is ``Rz(yaw) Ry(pitch) Rx(roll)`` of an FLU
LiDAR frame. An accelerometer at rest measures the reaction to gravity, which
points *up* (REP 145); both the D435i (m/s^2) and the MID-360 (g) follow it.

Pure numpy.
"""
from dataclasses import dataclass
import math

import numpy as np

from .mounts import OPTICAL_IN_FLU, quaternion_from_rpy, quaternion_multiply, rotate

G = 9.80665


class NotStill(ValueError):
    """The samples show motion: a tilt measured now would include acceleration."""


def unit(vector):
    v = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(v))
    if not math.isfinite(norm) or norm < 1e-9:
        raise ValueError('vector has no direction')
    return v/norm


def _conjugate(q):
    return (-q[0], -q[1], -q[2], q[3])


# ---------------------------------------------------------------- gravity ----

@dataclass(frozen=True)
class GravityReading:
    up: tuple                 # unit vector in the sensor frame
    samples: int
    magnitude: float          # mean specific force, in the sensor's unit
    spread_deg: float         # 95th percentile angle of single samples from the mean
    gyro_rms: float | None    # rad/s, None without gyro samples


def gravity_up(accel, gyro=None, *, max_spread_deg=3., max_gyro_rad_s=.05, min_samples=20):
    """Mean up direction from accelerometer samples (N, 3) taken at rest."""
    accel = np.asarray(accel, dtype=np.float64)
    if accel.ndim != 2 or accel.shape[1] != 3:
        raise ValueError('accelerometer samples must be (N, 3)')
    accel = accel[np.isfinite(accel).all(axis=1)]
    if len(accel) < min_samples:
        raise ValueError(f'need at least {min_samples} accelerometer samples, got {len(accel)}')
    mean = accel.mean(axis=0)
    up = unit(mean)
    directions = accel/np.maximum(np.linalg.norm(accel, axis=1, keepdims=True), 1e-9)
    angles = np.degrees(np.arccos(np.clip(directions @ up, -1., 1.)))
    spread = float(np.percentile(angles, 95))
    gyro_rms = None
    if gyro is not None:
        gyro = np.asarray(gyro, dtype=np.float64).reshape(-1, 3)
        gyro = gyro[np.isfinite(gyro).all(axis=1)]
        if len(gyro):
            gyro_rms = float(np.sqrt(np.mean(np.sum((gyro-gyro.mean(axis=0))**2, axis=1))))
            gyro_rms = max(gyro_rms, float(np.linalg.norm(gyro.mean(axis=0))))
    if spread > max_spread_deg or (gyro_rms is not None and gyro_rms > max_gyro_rad_s):
        raise NotStill(f'the sensor moved while sampling (spread {spread:.1f} deg'
                       + (f', rotation {gyro_rms:.3f} rad/s)' if gyro_rms is not None else ')'))
    return GravityReading(tuple(float(v) for v in up), len(accel), float(np.linalg.norm(mean)),
                          spread, gyro_rms)


def up_in_base(vehicle_quaternion=None, *, roll_rad=0., pitch_rad=0.):
    """World up expressed in ``base_link`` for a vehicle attitude.

    ``vehicle_quaternion`` is ``world(ENU) <- base_link(FLU)`` as x, y, z, w,
    such as MAVROS ``imu/data``; otherwise the given roll/pitch (level by default).
    """
    q = vehicle_quaternion if vehicle_quaternion is not None else quaternion_from_rpy(roll_rad, pitch_rad, 0.)
    return unit(rotate(_conjugate(tuple(float(v) for v in q)), (0., 0., 1.)))


# ----------------------------------------------------------- tilt solving ----

def _wrap(angle):
    return (angle + math.pi) % (2*math.pi) - math.pi


def tilt_from_up(up_sensor, up_base=(0., 0., 1.), yaw_rad=0.):
    """``(pitch, roll)`` in radians of an FLU sensor mount ``Rz(yaw) Ry(pitch) Rx(roll)``.

    ``up_sensor`` is the up direction measured in the sensor frame, ``up_base``
    the same direction in ``base_link`` (``(0, 0, 1)`` for a level vehicle).
    The mount maps one onto the other; yaw is not observable and is given.
    """
    h = unit(up_sensor)
    w = unit(up_base)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    w = np.array([c*w[0] + s*w[1], -s*w[0] + c*w[1], w[2]])          # Rz(yaw)^T w
    # Ry(pitch) Rx(roll) h = w. Rx keeps x, so (Ry(pitch)^T w).x = h.x:
    #   cos(pitch) w.x - sin(pitch) w.z = h.x
    a, b = w[0], -w[2]
    r = math.hypot(a, b)
    if r < 1e-9:
        raise ValueError('the sensor is looking straight up or down; tilt is undefined')
    beta = math.atan2(b, a)
    spread = math.acos(max(-1., min(1., h[0]/r)))
    candidates = [_wrap(beta + spread), _wrap(beta - spread)]
    pitch = min(candidates, key=abs)
    cp, sp = math.cos(pitch), math.sin(pitch)
    g = (w[1], sp*w[0] + cp*w[2])                                       # (Ry^T w).y, .z
    roll = _wrap(math.atan2(g[1], g[0]) - math.atan2(h[2], h[1]))
    return pitch, roll


def camera_tilt_from_up(up_optical, up_base=(0., 0., 1.), yaw_rad=0.):
    """``(pitch_down, roll)`` in radians for ``mounts.camera_mount`` from up in the optical frame."""
    housing = rotate(OPTICAL_IN_FLU, tuple(unit(up_optical)))
    return tilt_from_up(housing, up_base, yaw_rad)


def up_in_sensor_for_mount(roll, pitch, yaw, up_base=(0., 0., 1.), optical=False):
    """Inverse of the solvers, for checks: the up vector a mount would measure."""
    q = quaternion_from_rpy(roll, pitch, yaw)
    if optical:
        q = quaternion_multiply(q, OPTICAL_IN_FLU)
    return unit(rotate(_conjugate(q), tuple(unit(up_base))))


# ---------------------------------------------------------- ground planes ----

@dataclass(frozen=True)
class GroundPlane:
    normal: tuple             # unit, pointing up (towards the sensor side), sensor frame
    height_m: float           # distance from the sensor origin to the plane
    inliers: int
    candidates: int
    rms_m: float


def fit_ground_plane(points, *, up_hint, max_tilt_deg=25., inlier_m=.03, iterations=400,
                     min_range_m=.3, max_range_m=12., min_inliers=200, max_points=30_000, seed=0):
    """RANSAC + least squares fit of the ground in a sensor's points (N, 3).

    Only points below the sensor along ``up_hint`` (a rough up direction in the
    sensor frame) are candidates, and only planes within ``max_tilt_deg`` of it
    are accepted, so walls and the sky are never taken for the ground.
    """
    hint = unit(up_hint)
    xyz = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    distance = np.linalg.norm(xyz, axis=1)
    xyz = xyz[(distance >= min_range_m) & (distance <= max_range_m) & (xyz @ hint < -.05)]
    if len(xyz) < min_inliers:
        raise ValueError(f'only {len(xyz)} points below the sensor; is the ground in view?')
    rng = np.random.default_rng(seed)
    if len(xyz) > max_points:
        xyz = xyz[rng.choice(len(xyz), max_points, replace=False)]
    cos_limit = math.cos(math.radians(max_tilt_deg))
    best, best_count = None, 0
    for _ in range(iterations):
        a, b, c = xyz[rng.choice(len(xyz), 3, replace=False)]
        normal = np.cross(b-a, c-a)
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal /= norm
        if normal @ hint < 0:
            normal = -normal
        if normal @ hint < cos_limit:
            continue
        offset = -normal @ a
        count = int(np.count_nonzero(np.abs(xyz @ normal + offset) < inlier_m))
        if count > best_count:
            best, best_count = (normal, offset), count
    if best is None or best_count < min_inliers:
        raise ValueError('no ground plane found within the tilt limit')
    normal, offset = best
    for _ in range(3):                                           # refine on the inliers
        inliers = xyz[np.abs(xyz @ normal + offset) < inlier_m]
        centroid = inliers.mean(axis=0)
        normal = np.linalg.svd(inliers - centroid, full_matrices=False)[2][-1]
        if normal @ hint < 0:
            normal = -normal
        offset = -normal @ centroid
    residual = inliers @ normal + offset
    if offset <= 0:
        raise ValueError('the fitted plane is not below the sensor')
    return GroundPlane(tuple(float(v) for v in normal), float(offset), int(len(inliers)), int(len(xyz)),
                       float(np.sqrt(np.mean(residual**2))))


def combine_planes(planes):
    """Median normal and height of per-frame fits, with their spread."""
    if not planes:
        raise ValueError('no ground plane fits to combine')
    normals = np.array([p.normal for p in planes])
    normal = unit(np.median(normals, axis=0))
    heights = np.array([p.height_m for p in planes])
    angles = np.degrees(np.arccos(np.clip(normals @ normal, -1., 1.)))
    return {'normal': tuple(float(v) for v in normal), 'height_m': float(np.median(heights)),
            'height_spread_m': float(np.percentile(np.abs(heights-np.median(heights)), 95)),
            'tilt_spread_deg': float(np.percentile(angles, 95)), 'frames': len(planes),
            'rms_m': float(np.median([p.rms_m for p in planes]))}


# ---------------------------------------------------------- static TF tree ----

class StaticTree:
    """Static transforms ``parent <- child`` (translation, x y z w) and lookups between frames."""

    def __init__(self, transforms=()):
        self.parent = {}
        for parent, child, translation, rotation in transforms:
            self.add(parent, child, translation, rotation)

    def add(self, parent, child, translation, rotation):
        self.parent[child] = (parent, tuple(float(v) for v in translation),
                              tuple(float(v) for v in unit_quaternion(rotation)))

    def _to_root(self, frame):
        """``root <- frame`` as (root, translation, rotation)."""
        translation, rotation = (0., 0., 0.), (0., 0., 0., 1.)
        seen = set()
        while frame in self.parent:
            if frame in seen:
                raise ValueError('static TF tree has a loop')
            seen.add(frame)
            parent, t, q = self.parent[frame]
            moved = rotate(q, translation)
            translation = (moved[0]+t[0], moved[1]+t[1], moved[2]+t[2])
            rotation = quaternion_multiply(q, rotation)
            frame = parent
        return frame, translation, rotation

    def lookup(self, target, source):
        """``target <- source`` as (translation, rotation)."""
        root_t, t_t, q_t = self._to_root(target)
        root_s, t_s, q_s = self._to_root(source)
        if root_t != root_s:
            raise LookupError(f'{target} and {source} are not connected in the static TF tree')
        inverse = _conjugate(q_t)
        delta = tuple(a-b for a, b in zip(t_s, t_t))
        return rotate(inverse, delta), quaternion_multiply(inverse, q_s)

    def frames(self):
        return set(self.parent) | {parent for parent, _, _ in self.parent.values()}


def unit_quaternion(q):
    q = tuple(float(v) for v in q)
    norm = math.sqrt(sum(v*v for v in q))
    if not math.isfinite(norm) or norm < 1e-9:
        raise ValueError('invalid quaternion')
    return tuple(v/norm for v in q)


def rotation_angle_deg(q):
    """Angle of a rotation quaternion in degrees."""
    w = min(1., abs(unit_quaternion(q)[3]))
    return math.degrees(2*math.acos(w))
