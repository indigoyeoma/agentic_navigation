"""Keep the followed person out of the trajectory planner's 3-D obstacle map.

A person who is followed walks where the vehicle will be a few seconds later.
Their LiDAR returns become OCCUPIED voxels in ROG-Map, and ROG-Map only clears
voxels by raycasting from 0.5 m beyond the sensor, inside its field of view.
So once the vehicle reaches the person's earlier path, the voxels of the
person's head and shoulders just below it can never be cleared, and SUPER
cannot build a corridor from the vehicle's own position (recorded: "the min dis
to obstacle is only 0.537 m", repeated until the person was lost).

Removing the followed person's returns from the planner's cloud prevents that
trail. The person stays protected by the command gate (keep-out disc, and the
person remains an obstacle in the gate's own 2-D map used for the step and
look-ahead checks) and by the viewpoint planner's person clearance.

The mask is deliberately narrow and fails safe: with no fresh, confident
estimate nothing is removed. Pure numpy; no ROS.
"""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class PersonMaskConfig:
    base_radius_m: float = .45          # body and swinging arms around the estimate
    max_extra_radius_m: float = .25     # cap on the 2-sigma uncertainty allowance
    max_sigma_m: float = .5             # no mask when the estimate is less certain than this
    max_height_m: float = 2.1           # world height above which nothing is a person
    max_age_ns: int = 500_000_000       # estimate stamp age relative to the cloud

    def __post_init__(self):
        values = (self.base_radius_m, self.max_extra_radius_m, self.max_sigma_m, self.max_height_m)
        if (any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values) or
                type(self.max_age_ns) is not int or not 0 < self.max_age_ns <= 2_000_000_000):
            raise ValueError('invalid person mask configuration')

    @property
    def max_radius_m(self):
        return self.base_radius_m + self.max_extra_radius_m


def person_mask(points_xyz, target, *, cloud_stamp_ns, config=PersonMaskConfig()):
    """``(mask, radius_m or None)``: True for points that belong to the person.

    ``target`` is a ``TargetEstimate`` in the same frame as the points (or
    None). Only ``tracking`` and ``predicted`` estimates whose stamp is within
    ``max_age_ns`` of the cloud and whose horizontal sigma is at most
    ``max_sigma_m`` are used.
    """
    points = np.asarray(points_xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('points must be an (N, 3) array')
    none = np.zeros(len(points), dtype=bool)
    if target is None or target.status not in ('tracking', 'predicted'):
        return none, None
    if type(cloud_stamp_ns) is not int or abs(cloud_stamp_ns-target.stamp_ns) > config.max_age_ns:
        return none, None
    variance = target.position_variance
    sigma = math.sqrt(max(float(variance[0]), float(variance[1])))
    x, y = float(target.position[0]), float(target.position[1])
    if not (math.isfinite(sigma) and math.isfinite(x) and math.isfinite(y)) or sigma > config.max_sigma_m:
        return none, None
    radius = config.base_radius_m + min(2.*sigma, config.max_extra_radius_m)
    finite = np.isfinite(points).all(axis=1)
    safe = np.where(finite[:, None], points, np.inf)
    dx, dy = safe[:, 0]-x, safe[:, 1]-y
    mask = finite & (dx*dx + dy*dy <= radius*radius) & (safe[:, 2] <= config.max_height_m)
    return mask, radius


def filter_xyz_cloud_bytes(data, point_step, mask):
    """Keep the points of a packed little-endian cloud (float32 x, y, z at 0, 4, 8) where ``mask`` is False."""
    raw = np.frombuffer(bytes(data), dtype=np.uint8)
    if point_step < 12 or len(raw) % point_step or len(raw)//point_step != len(mask):
        raise ValueError('cloud buffer does not match the mask')
    keep = ~np.asarray(mask, dtype=bool)
    return raw.reshape(-1, point_step)[keep].tobytes(), int(keep.sum())


def xyz_from_cloud_bytes(data, point_step):
    """(N, 3) float64 positions of a packed little-endian cloud with float32 x, y, z at 0, 4, 8."""
    raw = np.frombuffer(bytes(data), dtype=np.uint8)
    if point_step < 12 or len(raw) % point_step:
        raise ValueError('cloud buffer is not a whole number of points')
    count = len(raw)//point_step
    return np.ndarray((count, 3), dtype='<f4', buffer=raw, strides=(point_step, 4)).astype(np.float64)
