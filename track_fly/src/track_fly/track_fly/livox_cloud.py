"""Livox MID-360 point clouds -> world-frame points. Pure numpy, no ROS.

``livox_ros_driver2`` publishes ``sensor_msgs/PointCloud2`` (``xfer_format: 0``)
in the sensor frame with float32 ``x, y, z, intensity``, uint8 ``tag`` and
``line`` and a float64 per-point ``timestamp``. Only ``x, y, z`` are required
here; ``tag`` is used when present. The functions below

* read the points out of the raw buffer without a Python loop,
* drop non-finite points, points closer than the sensor's blind zone, points
  beyond the useful range and returns from the airframe itself,
* decide which clock the cloud's stamp is in (see ``resolve_stamp``), and
* move the points into ``track_fly_world`` with the vehicle pose interpolated
  at the cloud's time.

Measured on a real MID-360 through the lab's driver (10 November 2026): about
20,000 points per scan, of which about 58 % are shots with no return, sent as
exactly (0, 0, 0); those carry no direction and are dropped here. The header
stamp is the time of the scan's first point (on the host clock) and a scan lasts
100 ms, so ``scan_midpoint_ns`` gives the time that best represents the points.

A frame is integrated over about 100 ms. When the cloud carries the driver's
per-point ``timestamp`` (the lab driver does: absolute nanoseconds in the
header's clock, the first point equal to the header stamp, spanning about
99 ms), ``deskew_transform`` moves every point with the vehicle pose at its
own time (in 5 ms segments), so a turning or accelerating vehicle does not
smear the scan: at 0.8 rad/s of yaw, one pose for the whole scan put pillar
returns up to 0.5 m from the pillar (p95) in the SITL flight test. Without
per-point times the scan is transformed with the pose at its middle.

A "no return" shot has no direction, so only space between the sensor and a
return is ever observed as free.
"""
from bisect import bisect_left
from dataclasses import dataclass
import math

import numpy as np

from .types import RigidTransform, valid_ns

FLOAT32, UINT8, FLOAT64 = 7, 2, 8          # sensor_msgs/PointField datatype constants


@dataclass(frozen=True)
class CloudLayout:
    width: int
    height: int
    point_step: int
    row_step: int
    is_bigendian: bool
    fields: tuple                 # (name, offset, datatype, count)


def parse_points(data, layout, *, max_points=200_000):
    """Return ``(xyz float32 (N,3), tag uint8 (N,) or None)`` from a raw PointCloud2 buffer."""
    w, h, step, row = layout.width, layout.height, layout.point_step, layout.row_step
    if (type(w) is not int or type(h) is not int or w < 0 or h < 0 or w*h > max_points or
            not 12 <= step <= 256 or row < w*step or len(data) != row*h):
        raise ValueError('invalid or oversized point cloud layout')
    offsets = {}
    for name, offset, datatype, count in layout.fields:
        if name in ('x', 'y', 'z'):
            if name in offsets or datatype != FLOAT32 or count != 1 or not 0 <= offset <= step-4:
                raise ValueError('expected unique float32 x, y, z fields')
            offsets[name] = offset
        elif name == 'tag' and datatype == UINT8 and count == 1 and 0 <= offset < step:
            offsets['tag'] = offset
    if not all(name in offsets for name in ('x', 'y', 'z')):
        raise ValueError('point cloud has no x, y, z fields')
    xyz_offsets = [offsets[name] for name in ('x', 'y', 'z')]
    if any(abs(a-b) < 4 for i, a in enumerate(xyz_offsets) for b in xyz_offsets[i+1:]):
        raise ValueError('overlapping x, y, z fields')
    if w*h == 0:
        return np.empty((0, 3), np.float32), (np.empty(0, np.uint8) if 'tag' in offsets else None)
    kind = '>f4' if layout.is_bigendian else '<f4'
    try:
        columns = [np.ndarray((h, w), dtype=kind, buffer=data, offset=offset,
                              strides=(row, step)).reshape(-1) for offset in xyz_offsets]
        tag = None
        if 'tag' in offsets:
            tag = np.ndarray((h, w), dtype=np.uint8, buffer=data, offset=offsets['tag'],
                             strides=(row, step)).reshape(-1).copy()
    except (ValueError, TypeError, BufferError) as exc:
        raise ValueError('malformed point cloud buffer') from exc
    return np.stack(columns, axis=1).astype(np.float32, copy=True), tag


def parse_point_times(data, layout, *, max_points=200_000):
    """Per-point ``timestamp`` (float64, nanoseconds) as an array, or None when the cloud has none.

    Only a single float64 field named ``timestamp`` is used (``livox_ros_driver2``,
    ``xfer_format 0``). Call ``parse_points`` first: it validates the layout.
    """
    w, h, step, row = layout.width, layout.height, layout.point_step, layout.row_step
    if (type(w) is not int or type(h) is not int or w < 0 or h < 0 or w*h > max_points or
            not 12 <= step <= 256 or row < w*step or len(data) != row*h):
        raise ValueError('invalid or oversized point cloud layout')
    offset = None
    for name, field_offset, datatype, count in layout.fields:
        if name == 'timestamp' and datatype == FLOAT64 and count == 1 and 0 <= field_offset <= step-8:
            offset = field_offset
    if offset is None:
        return None
    if w*h == 0:
        return np.empty(0, np.float64)
    kind = '>f8' if layout.is_bigendian else '<f8'
    try:
        times = np.ndarray((h, w), dtype=kind, buffer=data, offset=offset, strides=(row, step)).reshape(-1)
    except (ValueError, TypeError, BufferError) as exc:
        raise ValueError('malformed point cloud buffer') from exc
    return times.astype(np.float64, copy=True)


def point_offsets_ns(times_ns, header_stamp_ns, *, max_span_ns=150_000_000, tolerance_ns=5_000_000):
    """Per-point times relative to the scan start (the header stamp), or None if they make no sense.

    Absolute times (the lab driver: the header's clock, first point = header stamp)
    are made relative to the header; times that already look relative (all within
    one scan) are used as they are. Anything else (non-finite values, a span longer
    than ``max_span_ns``, times far from the header) gives None and the caller
    falls back to one pose for the whole scan.
    """
    times = np.asarray(times_ns, dtype=np.float64)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or not valid_ns(header_stamp_ns):
        return None
    for candidate in (times - float(header_stamp_ns), times):
        if candidate.min() >= -tolerance_ns and candidate.max() <= max_span_ns + tolerance_ns:
            return candidate
    return None


def deskew_transform(xyz, offsets_ns, scan_start_ns, pose_at, base_from_sensor, *, segment_ns=5_000_000):
    """World points, each moved with the vehicle pose at its own time: ``(points float64 (N, 3), segments)``.

    ``offsets_ns`` are per-point times after ``scan_start_ns`` (``point_offsets_ns``),
    ``pose_at(stamp_ns)`` the ``world <- body`` RigidTransform at a time
    (``PoseBuffer.at``; its LookupError / ValueError propagate, the newest
    segment is asked first) and ``base_from_sensor`` the sensor mount. Points are
    grouped in time segments of ``segment_ns``; each uses the pose at its middle.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    offsets = np.asarray(offsets_ns, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or offsets.shape != (len(xyz),) or not valid_ns(scan_start_ns):
        raise ValueError('points (N, 3) and one time offset per point are required')
    if type(segment_ns) is not int or segment_ns <= 0:
        raise ValueError('segment length must be a positive number of nanoseconds')
    if not len(xyz):
        return np.empty((0, 3)), 0
    lo, hi = float(offsets.min()), float(offsets.max())
    count = max(1, math.ceil((hi-lo)/segment_ns))
    edges = np.linspace(lo, hi, count+1)
    which = np.clip(np.searchsorted(edges, offsets, side='right')-1, 0, count-1)
    middles = [int(scan_start_ns + round((edges[k]+edges[k+1])/2)) for k in range(count)]
    poses = [None]*count
    for k in reversed(range(count)):          # newest first: the one most likely not to be there yet
        poses[k] = pose_at(middles[k])
    out = np.empty_like(xyz)
    for k in range(count):
        chosen = which == k
        if chosen.any():
            out[chosen] = transform_points(xyz[chosen], compose(poses[k], base_from_sensor))
    return out, count


def keep_mask(xyz, *, min_range_m, max_range_m, self_box_m=None, tag=None, max_tag_level=None):
    """Boolean mask of points worth keeping, in the SENSOR frame.

    ``self_box_m`` is ``(x_min, x_max, y_min, y_max, z_min, z_max)`` around the
    sensor enclosing the airframe: returns inside it are the vehicle's own
    arms, legs and propellers. ``max_tag_level`` (0, 1 or 2) drops returns the
    LiDAR itself marked with a lower confidence than that in any of its three
    2-bit tag fields; ``None`` keeps everything, which is the conservative
    choice for obstacle avoidance (a noise point is a false obstacle, not a
    missed one).
    """
    if (not all(type(v) in (int, float) and math.isfinite(v) for v in (min_range_m, max_range_m)) or
            not 0 <= min_range_m < max_range_m):
        raise ValueError('range limits must satisfy 0 <= min < max')
    xyz = np.asarray(xyz)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError('points must be an (N, 3) array')
    finite = np.isfinite(xyz).all(axis=1)
    safe = np.where(finite[:, None], xyz, 0.)
    squared = np.einsum('ij,ij->i', safe, safe)
    # (0, 0, 0) is the driver's "no return" shot, whatever the minimum range is.
    mask = finite & (squared > 0.) & (squared >= min_range_m*min_range_m) & (squared <= max_range_m*max_range_m)
    if self_box_m is not None:
        box = tuple(float(v) for v in self_box_m)
        if len(box) != 6 or not all(math.isfinite(v) for v in box) or \
                not (box[0] < box[1] and box[2] < box[3] and box[4] < box[5]):
            raise ValueError('self box must be (x_min, x_max, y_min, y_max, z_min, z_max)')
        inside = ((safe[:, 0] >= box[0]) & (safe[:, 0] <= box[1]) &
                  (safe[:, 1] >= box[2]) & (safe[:, 1] <= box[3]) &
                  (safe[:, 2] >= box[4]) & (safe[:, 2] <= box[5]))
        mask &= ~inside
    if max_tag_level is not None:
        if tag is None or type(max_tag_level) is not int or not 0 <= max_tag_level <= 2:
            raise ValueError('tag filtering needs a tag field and a level of 0, 1 or 2')
        tag = np.asarray(tag, dtype=np.uint8)
        worst = np.maximum(np.maximum(tag & 3, (tag >> 2) & 3), (tag >> 4) & 3)
        mask &= worst <= max_tag_level
    return mask


def resolve_stamp(header_stamp_ns, arrival_ns, *, policy='auto', max_offset_ns=500_000_000,
                  frame_period_ns=100_000_000):
    """Pick the cloud's time in the host clock: ``(stamp_ns, source)``.

    A MID-360 stamps points with its own clock. That equals the host clock only
    when the two are synchronised (PTP / gPTP); otherwise the header holds
    seconds since the sensor booted. ``policy``:

    * ``'sensor'``: always trust the header (raises if it is not plausible),
    * ``'arrival'``: ignore it and use the arrival time minus one frame period,
      which is about the scan's start (a real MID-360 scan arrives 103-108 ms
      after its first point),
    * ``'auto'``: use the header when it is within ``max_offset_ns`` of the
      arrival time and not in the future, otherwise fall back to arrival.
    """
    if not valid_ns(arrival_ns) or policy not in ('auto', 'sensor', 'arrival'):
        raise ValueError('invalid arrival time or stamp policy')
    plausible = (valid_ns(header_stamp_ns) and
                 -20_000_000 <= arrival_ns-header_stamp_ns <= max_offset_ns)
    if policy == 'sensor':
        if not plausible:
            raise ValueError('LiDAR stamp is not in the host clock (is PTP time sync running?)')
        return header_stamp_ns, 'sensor'
    if policy == 'auto' and plausible:
        return min(header_stamp_ns, arrival_ns), 'sensor'
    return arrival_ns-frame_period_ns, 'arrival'


def scan_midpoint_ns(scan_start_ns, arrival_ns, *, frame_period_ns=100_000_000):
    """The middle of a scan that began at ``scan_start_ns``, never later than its arrival."""
    return min(scan_start_ns + frame_period_ns//2, arrival_ns)


class PoseBuffer:
    """Short history of ``world <- body`` poses with interpolation at a query time."""
    def __init__(self, *, capacity=200, max_gap_ns=300_000_000):
        if type(capacity) is not int or capacity < 2 or not valid_ns(max_gap_ns):
            raise ValueError('invalid pose buffer configuration')
        self._capacity, self._max_gap_ns = capacity, max_gap_ns
        self._stamps, self._poses = [], []

    def __len__(self):
        return len(self._stamps)

    @property
    def newest_ns(self):
        return self._stamps[-1] if self._stamps else None

    def clear(self):
        self._stamps, self._poses = [], []

    def add(self, stamp_ns, transform):
        if not valid_ns(stamp_ns) or not isinstance(transform, RigidTransform):
            raise ValueError('invalid pose sample')
        if self._stamps and stamp_ns <= self._stamps[-1]:
            raise ValueError('pose stamp did not advance')
        self._stamps.append(stamp_ns)
        self._poses.append(transform)
        if len(self._stamps) > self._capacity:
            del self._stamps[0], self._poses[0]

    def at(self, stamp_ns, *, max_extrapolation_ns=0):
        """Pose at ``stamp_ns``.

        Raises ``LookupError`` when the time is newer than the newest sample by
        more than ``max_extrapolation_ns`` (the caller may retry after the next
        pose arrives) and ``ValueError`` when it is too old or falls into a gap
        longer than ``max_gap_ns``. Extrapolation holds the newest pose.
        """
        if not self._stamps:
            raise LookupError('no pose received yet')
        if stamp_ns > self._stamps[-1]:
            if stamp_ns-self._stamps[-1] > max_extrapolation_ns:
                raise LookupError('pose for this time has not arrived yet')
            return self._poses[-1]
        if stamp_ns < self._stamps[0]:
            raise ValueError('time is older than the pose history')
        i = bisect_left(self._stamps, stamp_ns)
        if self._stamps[i] == stamp_ns:
            return self._poses[i]
        t0, t1 = self._stamps[i-1], self._stamps[i]
        if t1-t0 > self._max_gap_ns:
            raise ValueError('pose history has a gap at this time')
        w = (stamp_ns-t0)/(t1-t0)
        a, b = self._poses[i-1], self._poses[i]
        translation = tuple(x + w*(y-x) for x, y in zip(a.translation, b.translation))
        qa, qb = a.rotation, b.rotation
        if sum(x*y for x, y in zip(qa, qb)) < 0:           # shortest arc
            qb = tuple(-v for v in qb)
        mixed = tuple(x + w*(y-x) for x, y in zip(qa, qb))  # nlerp: samples are milliseconds apart
        norm = math.sqrt(sum(v*v for v in mixed))
        return RigidTransform(translation, tuple(v/norm for v in mixed))


def compose(a, b):
    """``a`` then ``b`` as one transform: result maps like ``a(b(point))``."""
    ax, ay, az, aw = a.rotation
    bx, by, bz, bw = b.rotation
    rotation = (aw*bx + ax*bw + ay*bz - az*by, aw*by - ax*bz + ay*bw + az*bx,
                aw*bz + ax*by - ay*bx + az*bw, aw*bw - ax*bx - ay*by - az*bz)
    norm = math.sqrt(sum(v*v for v in rotation))
    moved = transform_points(np.asarray([b.translation], dtype=np.float64), a)[0]
    return RigidTransform(tuple(float(v) for v in moved), tuple(v/norm for v in rotation))


def transform_points(xyz, transform):
    """Apply ``destination <- source`` to an (N, 3) array; returns float64."""
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not isinstance(transform, RigidTransform):
        raise ValueError('points must be (N, 3) and the transform a RigidTransform')
    q = np.asarray(transform.rotation[:3], dtype=np.float64)
    cross = 2.*np.cross(q, xyz)
    return xyz + transform.rotation[3]*cross + np.cross(q, cross) + np.asarray(transform.translation)
