"""Range to a detected person from the LiDAR points inside their image box.

The RGB detector says *where* a person is in the image; the LiDAR says how far
away the surfaces in that direction are. Projecting recent world-frame LiDAR
points into the camera (with the camera pose at the image time) and keeping
those inside the box gives a range that does not depend on the feet being
visible, on flat ground or on the camera pitch calibration. That is what makes
partial views (legs out of the image, people on slopes or stairs) rangeable.

Inside a box there are usually several surfaces: the person, background seen
past their sides, the ground near the feet and sometimes something in front of
them. The points are split into depth layers; the chosen layer is the nearest
one that

* holds enough points (an absolute and a relative minimum),
* covers enough of the box area (a 6 x 3 grid of cells) and, when the LiDAR
  returned anything from the upper half of the box, at least one cell there (a
  car bonnet in front of the legs does not; a LiDAR that only sees low, near
  the ground, still ranges the legs),
* makes the box person-sized at that range (height and width in metres).

Nothing here decides who the person is; it only measures a distance for a box
the detector already reported. Pure numpy, no ROS.
"""
from dataclasses import dataclass
import math

import numpy as np

from .monocular import LidarRange, _rotation
from .types import Camera, RigidTransform, finite_vector

GRID_ROWS, GRID_COLS = 6, 3


@dataclass(frozen=True)
class LidarRangingConfig:
    min_points: int = 6
    # A surface needs this share of the in-box points; small foreground clutter
    # is rejected by the coverage rules below, so this is only a floor (a dense
    # background behind a near person can hold most of the points).
    min_layer_fraction: float = .1
    min_cell_coverage: float = .4
    core_width_fraction: float = .6          # central part of the box width that is used
    bottom_exclude_fraction: float = .12     # an unclipped box bottom holds the ground at the feet
    ground_clearance_m: float = .15          # points this close above the floor are ground
    layer_gap_m: float = .35
    body_offset_m: float = .12               # from the front surface to the body axis
    min_std_m: float = .1
    motion_std_m_s: float = 1.               # person motion between cloud and image time
    min_height_m: float = .8                 # metric size of an unclipped box at that range
    max_height_m: float = 2.4
    min_width_m: float = .15
    max_width_m: float = 1.6
    max_range_m: float = 15.

    def __post_init__(self):
        values = (self.min_layer_fraction, self.min_cell_coverage, self.core_width_fraction,
                  self.bottom_exclude_fraction, self.ground_clearance_m, self.layer_gap_m,
                  self.body_offset_m, self.min_std_m, self.motion_std_m_s, self.min_height_m,
                  self.max_height_m, self.min_width_m, self.max_width_m, self.max_range_m)
        if (type(self.min_points) is not int or not 3 <= self.min_points <= 1000 or
                any(type(v) not in (int, float) or not math.isfinite(v) for v in values) or
                not 0 < self.min_layer_fraction <= 1 or not 0 < self.min_cell_coverage <= 1 or
                not .1 <= self.core_width_fraction <= 1 or not 0 <= self.bottom_exclude_fraction < .5 or
                not 0 <= self.ground_clearance_m <= 1 or not .05 <= self.layer_gap_m <= 2 or
                not 0 <= self.body_offset_m <= .5 or not 0 < self.min_std_m <= 1 or
                not 0 <= self.motion_std_m_s <= 5 or not 0 < self.min_height_m < self.max_height_m <= 4 or
                not 0 < self.min_width_m < self.max_width_m <= 4 or not 1 < self.max_range_m <= 60):
            raise ValueError('invalid LiDAR ranging configuration')


@dataclass(frozen=True)
class ProjectedCloud:
    """World points in front of the camera with their image coordinates."""
    u: np.ndarray
    v: np.ndarray
    horizontal_m: np.ndarray       # horizontal distance from the camera
    world_z: np.ndarray

    def __len__(self):
        return len(self.u)


def project_cloud(points_world, camera, world_from_camera, *, max_range_m=15.):
    """Project world-frame points into the image; keep those in front, in frame and in range."""
    if not isinstance(camera, Camera) or not isinstance(world_from_camera, RigidTransform):
        raise ValueError('project_cloud needs a Camera and a world_from_camera transform')
    points = np.asarray(points_world, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('points must be an (N, 3) array')
    empty = np.zeros(0)
    if not len(points):
        return ProjectedCloud(empty, empty, empty, empty)
    origin = np.asarray(world_from_camera.translation, dtype=np.float64)
    rotation = _rotation(world_from_camera.rotation)
    finite = np.isfinite(points).all(axis=1)
    points = points[finite]
    relative = points - origin
    horizontal = np.hypot(relative[:, 0], relative[:, 1])
    near = horizontal <= max_range_m
    points, relative, horizontal = points[near], relative[near], horizontal[near]
    local = relative @ rotation                        # camera frame: rotation.T @ relative
    ahead = local[:, 2] > .3
    local, points, horizontal = local[ahead], points[ahead], horizontal[ahead]
    u = camera.cx + camera.fx*local[:, 0]/local[:, 2]
    v = camera.cy + camera.fy*local[:, 1]/local[:, 2]
    inside = (u >= 0) & (u < camera.width) & (v >= 0) & (v < camera.height)
    return ProjectedCloud(u[inside], v[inside], horizontal[inside], points[inside, 2])


def left_or_right_clipped(box, camera, clip_margin_px):
    return box[0] < clip_margin_px or box[2] > camera.width-clip_margin_px


def _slope(rotation, camera, u, v):
    ray = rotation @ np.array(((u-camera.cx)/camera.fx, (v-camera.cy)/camera.fy, 1.))
    horizontal = math.hypot(ray[0], ray[1])
    return None if horizontal < 1e-9 else float(ray[2]/horizontal)


def box_range(projected, box, camera, world_from_camera, *, ground_z_m=None, clip_margin_px=3.,
              time_offset_s=0., config=LidarRangingConfig()):
    """``(LidarRange or None, status)`` for one detection box.

    ``time_offset_s`` is the time between the LiDAR points and the image; the
    person may have moved by about ``motion_std_m_s`` times that.
    """
    if not isinstance(projected, ProjectedCloud) or not isinstance(config, LidarRangingConfig):
        raise ValueError('box_range needs a ProjectedCloud and a LidarRangingConfig')
    if not finite_vector(box, 4) or not box[0] < box[2] or not box[1] < box[3]:
        raise ValueError('invalid image box')
    if type(time_offset_s) not in (int, float) or not math.isfinite(time_offset_s):
        raise ValueError('invalid LiDAR-to-image time offset')
    x0, y0, x1, y1 = (float(v) for v in box)
    width, height = x1-x0, y1-y0
    top_clipped = y0 < clip_margin_px
    bottom_clipped = y1 > camera.height-clip_margin_px
    side = (1.-config.core_width_fraction)/2*width
    left, right = x0+side, x1-side
    bottom = y1 if bottom_clipped else y1-config.bottom_exclude_fraction*height
    if not len(projected):
        return None, 'no_lidar_points'
    keep = ((projected.u >= left) & (projected.u <= right) &
            (projected.v >= y0) & (projected.v <= bottom))
    if ground_z_m is not None:
        keep &= projected.world_z > ground_z_m+config.ground_clearance_m
    count = int(keep.sum())
    if count < config.min_points:
        return None, 'too_few_lidar_points_in_box'
    u, v, ranges = projected.u[keep], projected.v[keep], projected.horizontal_m[keep]
    order = np.argsort(ranges)
    u, v, ranges = u[order], v[order], ranges[order]
    cut = np.flatnonzero(np.diff(ranges) > config.layer_gap_m)+1
    rows = np.minimum(GRID_ROWS-1, np.maximum(0, ((v-y0)/max(bottom-y0, 1e-9)*GRID_ROWS).astype(int)))
    cols = np.minimum(GRID_COLS-1, np.maximum(0, ((u-left)/max(right-left, 1e-9)*GRID_COLS).astype(int)))
    cells = rows*GRID_COLS+cols
    occupied = np.unique(cells)
    upper = (GRID_ROWS//2)*GRID_COLS
    # The upper-body test needs the LiDAR to have seen that part of the box at all.
    upper_seen = not top_clipped and bool(np.any(occupied < upper))
    rotation = _rotation(world_from_camera.rotation)
    top_slope = _slope(rotation, camera, (x0+x1)/2, y0)
    bottom_slope = _slope(rotation, camera, (x0+x1)/2, y1)
    centre_row = (y0+y1)/2
    rays = [np.array(((x-camera.cx)/camera.fx, (centre_row-camera.cy)/camera.fy, 1.)) for x in (x0, x1)]
    cosine = float(rays[0] @ rays[1]/(np.linalg.norm(rays[0])*np.linalg.norm(rays[1])))
    angle = math.acos(max(-1., min(1., cosine)))           # angular width of the whole box
    centre = rotation @ np.array((((x0+x1)/2-camera.cx)/camera.fx, (centre_row-camera.cy)/camera.fy, 1.))
    slant_per_horizontal = float(np.linalg.norm(centre))/max(math.hypot(centre[0], centre[1]), 1e-9)
    reason = 'no_person_sized_lidar_surface'
    for start, stop in zip(np.r_[0, cut], np.r_[cut, len(ranges)]):
        size = stop-start
        if size < max(config.min_points, config.min_layer_fraction*count):
            continue
        layer = np.unique(cells[start:stop])
        if len(layer) < config.min_cell_coverage*len(occupied):
            reason = 'lidar_surface_covers_too_little_of_the_box'
            continue
        if upper_seen and not np.any(layer < upper):
            reason = 'lidar_surface_misses_the_upper_body'
            continue
        distance = float(np.median(ranges[start:stop]))+config.body_offset_m
        metric_width = 2.*distance*slant_per_horizontal*math.tan(angle/2)
        if (not left_or_right_clipped(box, camera, clip_margin_px) and
                not config.min_width_m <= metric_width <= config.max_width_m) or metric_width > config.max_width_m:
            reason = 'lidar_surface_makes_the_box_the_wrong_width'
            continue
        if top_slope is not None and bottom_slope is not None:
            metric_height = distance*(top_slope-bottom_slope)
            if metric_height > config.max_height_m or (
                    not top_clipped and not bottom_clipped and metric_height < config.min_height_m):
                reason = 'lidar_surface_makes_the_box_the_wrong_height'
                continue
        spread = float(np.subtract(*np.percentile(ranges[start:stop], (75, 25))))/1.35
        std = math.sqrt(config.min_std_m**2 + spread*spread/max(1, size) +
                        (config.motion_std_m_s*abs(time_offset_s))**2)
        if distance > config.max_range_m:
            return None, 'lidar_range_too_far'
        return LidarRange(distance, std, int(size)), 'lidar_range'
    return None, reason
