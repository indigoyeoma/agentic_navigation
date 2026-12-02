"""Person-sized shapes in a world-frame LiDAR cloud, near where a person should be.

The MID-360 sees all around the vehicle, the camera only ahead. When the
followed person leaves the camera's view (or walks behind something the
camera cannot see past), the LiDAR can often still see a person-sized clump
of points near the predicted position. ``find_person_shapes`` returns those
clumps; the tracker uses exactly one of them as a position-only reading (see
``BeliefTracker.update_lidar``) and never as evidence of who the person is.

A shape is accepted when, above the local floor,

* it has enough points, a horizontal extent of a body (0.2-1.1 m) and a
  vertical extent of a standing person (at least 0.7 m),
* its top is no higher than a tall person (2.2 m), AND the LiDAR could have
  seen something higher there: at that range the sensor's upper field-of-view
  limit must clear the top by a margin. Otherwise a pillar, a wall or a tree
  trunk whose top is simply out of view would look person-sized.

The local floor is the lowest return within a metre of the shape (falling
back to the configured floor), so gentle slopes do not break the height
tests. Pure numpy and SciPy; no ROS.
"""
from dataclasses import dataclass
import math

import numpy as np

try:
    from scipy import ndimage as _ndimage
except Exception:                                  # pragma: no cover - SciPy is a dependency on the Jetson
    _ndimage = None


@dataclass(frozen=True)
class LidarPersonConfig:
    cell_m: float = .15
    min_points: int = 8
    min_width_m: float = .2
    max_width_m: float = 1.1
    min_height_m: float = .7
    max_top_m: float = 2.2
    floor_clearance_m: float = .2
    headroom_m: float = .25
    # Upper limit of the LiDAR's vertical field of view, relative to the
    # horizon, in the world frame. 7 degrees: a MID-360 mounted upside down
    # (its -7..52 degree field inverted); about 52 when mounted upright.
    max_elevation_rad: float = math.radians(7.)
    max_search_radius_m: float = 12.

    def __post_init__(self):
        values = (self.cell_m, self.min_width_m, self.max_width_m, self.min_height_m, self.max_top_m,
                  self.floor_clearance_m, self.headroom_m, self.max_elevation_rad, self.max_search_radius_m)
        if (any(type(v) not in (int, float) or not math.isfinite(v) for v in values) or
                type(self.min_points) is not int or not 3 <= self.min_points <= 1000 or
                not .05 <= self.cell_m <= .5 or not 0 < self.min_width_m < self.max_width_m <= 3 or
                not 0 < self.min_height_m < self.max_top_m <= 3 or not 0 <= self.floor_clearance_m <= 1 or
                not 0 <= self.headroom_m <= 1 or not -.5 <= self.max_elevation_rad <= 1.5 or
                not 1 <= self.max_search_radius_m <= 40):
            raise ValueError('invalid LiDAR person-shape configuration')


@dataclass(frozen=True)
class PersonShape:
    x: float
    y: float
    top_m: float              # above the local floor
    width_m: float
    height_m: float
    points: int

    def as_dict(self):
        return {'x': self.x, 'y': self.y, 'top_m': self.top_m, 'width_m': self.width_m,
                'height_m': self.height_m, 'points': self.points}


def _label(occupied):
    if _ndimage is not None:
        labels, count = _ndimage.label(occupied, structure=np.ones((3, 3), dtype=bool))
        return labels, count
    # Small fallback: flood fill on the occupied cells (8-connected).
    labels = np.zeros(occupied.shape, dtype=np.int32)
    count = 0
    for start in zip(*np.nonzero(occupied)):
        if labels[start]:
            continue
        count += 1
        stack = [start]
        labels[start] = count
        while stack:
            r, c = stack.pop()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r+dr, c+dc
                    if (0 <= rr < occupied.shape[0] and 0 <= cc < occupied.shape[1] and
                            occupied[rr, cc] and not labels[rr, cc]):
                        labels[rr, cc] = count
                        stack.append((rr, cc))
    return labels, count


def find_person_shapes(points_world, *, center_xy, radius_m, sensor_origin, floor_z_m=0.,
                       config=LidarPersonConfig()):
    """Person-sized shapes within ``radius_m`` of ``center_xy``, nearest to the centre first."""
    if not isinstance(config, LidarPersonConfig):
        raise ValueError('invalid LiDAR person-shape configuration')
    center = np.asarray(center_xy, dtype=np.float64)
    origin = np.asarray(sensor_origin, dtype=np.float64)
    if (center.shape != (2,) or origin.shape != (3,) or not np.isfinite(center).all() or
            not np.isfinite(origin).all() or type(radius_m) not in (int, float) or
            not math.isfinite(radius_m) or radius_m <= 0 or type(floor_z_m) not in (int, float) or
            not math.isfinite(floor_z_m)):
        raise ValueError('invalid person-shape search')
    radius = min(float(radius_m), config.max_search_radius_m)
    points = np.asarray(points_world, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('points must be an (N, 3) array')
    points = points[np.isfinite(points).all(axis=1)]
    near = np.hypot(points[:, 0]-center[0], points[:, 1]-center[1]) <= radius+1.
    points = points[near]
    if len(points) < config.min_points:
        return []
    # Everything within a metre of the search area, for the local floor.
    surroundings = points
    body = points[(np.hypot(points[:, 0]-center[0], points[:, 1]-center[1]) <= radius) &
                  (points[:, 2] > floor_z_m+config.floor_clearance_m)]
    if len(body) < config.min_points:
        return []
    cell = config.cell_m
    low = body[:, :2].min(axis=0)
    index = np.floor((body[:, :2]-low)/cell).astype(np.int64)
    shape = index.max(axis=0)+1
    if shape[0]*shape[1] > 4_000_000:
        return []
    occupied = np.zeros((shape[1], shape[0]), dtype=bool)
    occupied[index[:, 1], index[:, 0]] = True
    labels, count = _label(occupied)
    member = labels[index[:, 1], index[:, 0]]
    shapes = []
    for label in range(1, count+1):
        part = body[member == label]
        if len(part) < config.min_points:
            continue
        xy = part[:, :2]
        centroid = np.median(xy, axis=0)
        bottom, top = float(part[:, 2].min()), float(part[:, 2].max())
        nearby = surroundings[np.hypot(surroundings[:, 0]-centroid[0], surroundings[:, 1]-centroid[1]) <= 1.]
        below = nearby[nearby[:, 2] < bottom-.05, 2]
        floor = float(floor_z_m)
        if len(below):
            # Ground returns around the shape; a pit or a stray return moves it at most 0.5 m.
            floor = float(min(floor_z_m+.5, max(floor_z_m-.5, below.min())))
        height = top-bottom
        top_above = top-floor
        centred = xy-xy.mean(axis=0)
        if len(part) >= 2:
            _, vectors = np.linalg.eigh(centred.T @ centred)
            projected = centred @ vectors
            width = float((projected.max(axis=0)-projected.min(axis=0)).max())
        else:
            width = 0.
        if not config.min_width_m <= width <= config.max_width_m:
            continue
        if height < config.min_height_m or top_above > config.max_top_m:
            continue
        distance = float(np.hypot(*(centroid-origin[:2])))
        ceiling = float(origin[2]) + distance*math.tan(config.max_elevation_rad)
        if top+config.headroom_m > ceiling:
            continue                                      # the sensor could not see above it
        shapes.append(PersonShape(float(centroid[0]), float(centroid[1]), top_above, width, height, int(len(part))))
    shapes.sort(key=lambda s: math.hypot(s.x-center[0], s.y-center[1]))
    return shapes
