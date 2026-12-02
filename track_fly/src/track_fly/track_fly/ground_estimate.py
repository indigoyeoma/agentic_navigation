"""Height of the ground around the vehicle, measured by the LiDAR. Pure numpy, no ROS.

Camera-only ranging intersects the feet ray with a flat floor at ``ground_z_m``
in the world frame, and the tracker's person shapes start above that floor. In
the autopilot's EKF frame the ground is not at z = 0: the origin is where the
autopilot sat when the EKF set its origin (base_link stands some 0.1-0.3 m above
the ground on its legs), the barometer drifts during a flight (tens of
centimetres), and the take-off spot need not be level with where the person
walks. With the camera 1.7 m above the ground, every 0.1 m of floor error moves
a feet-ray range at 5 m by about 6 %.

In flight the MID-360 sees plenty of ground (upside down its view is -52..+7
degrees). ``estimate_ground`` takes one world-frame scan and its sensor origin,
keeps returns at least ``min_depth_below_sensor_m`` below the sensor within an
annulus around it, and finds the LOWEST height at which a substantial share of
them lies (a histogram mode): the ground, not a car roof or a table that also
fills a bin, and not the occasional stray return below it. ``GroundTracker``
keeps the median of the recent estimates and says how old it is; callers fall
back to their configured ``ground_z_m`` when there is no fresh estimate.

Nothing here detects obstacles or people; it only measures one height.
"""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from .types import valid_ns

SCHEMA = 'track_fly.ground.v1'


@dataclass(frozen=True)
class GroundConfig:
    min_radius_m: float = 1.
    max_radius_m: float = 15.
    min_depth_below_sensor_m: float = .3
    bin_m: float = .05
    min_points: int = 150
    # The lowest bin holding this share of the fullest bin is where the ground is.
    peak_fraction: float = .3
    inlier_band_m: float = .1
    min_inlier_fraction: float = .25
    max_spread_m: float = .12

    def __post_init__(self):
        values = (self.min_radius_m, self.max_radius_m, self.min_depth_below_sensor_m, self.bin_m,
                  self.peak_fraction, self.inlier_band_m, self.min_inlier_fraction, self.max_spread_m)
        if (any(type(v) not in (int, float) or not math.isfinite(v) for v in values) or
                not 0 <= self.min_radius_m < self.max_radius_m <= 100 or
                not 0 <= self.min_depth_below_sensor_m <= 5 or not .01 <= self.bin_m <= .5 or
                type(self.min_points) is not int or not 10 <= self.min_points <= 100_000 or
                not 0 < self.peak_fraction <= 1 or not 0 < self.inlier_band_m <= 1 or
                not 0 < self.min_inlier_fraction <= 1 or not 0 < self.max_spread_m <= 1):
            raise ValueError('invalid ground estimate configuration')


@dataclass(frozen=True)
class GroundEstimate:
    z_m: float                 # world height of the ground
    spread_m: float            # robust spread of the ground returns (1.4826 * MAD)
    points: int                # returns within inlier_band_m of the ground
    inlier_fraction: float     # their share of the returns that were considered

    def as_dict(self):
        return {'z_m': self.z_m, 'spread_m': self.spread_m, 'points': self.points,
                'inlier_fraction': self.inlier_fraction}


def estimate_ground(points_world, sensor_origin, config=GroundConfig()):
    """The ground height under and around the sensor from one world-frame scan, or None."""
    if not isinstance(config, GroundConfig):
        raise ValueError('invalid ground estimate configuration type')
    points = np.asarray(points_world, dtype=np.float64)
    origin = np.asarray(sensor_origin, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('points must be (N, 3) and the sensor origin a finite 3-vector')
    if not len(points):
        return None
    points = points[np.isfinite(points).all(axis=1)]
    radius = np.hypot(points[:, 0]-origin[0], points[:, 1]-origin[1])
    z = points[(radius >= config.min_radius_m) & (radius <= config.max_radius_m) &
               (points[:, 2] <= origin[2]-config.min_depth_below_sensor_m), 2]
    if len(z) < config.min_points:
        return None
    low, high = float(z.min()), float(z.max())
    bins = max(1, int(math.ceil((high-low)/config.bin_m)) + 1)
    counts, edges = np.histogram(z, bins=bins, range=(low, low + bins*config.bin_m))
    threshold = max(config.peak_fraction*counts.max(), .05*config.min_points)
    first = int(np.flatnonzero(counts >= threshold)[0])
    # The top of that mode (within three bins), so the lower flank of a noisy ground is not taken.
    first += int(np.argmax(counts[first:first+4]))
    centre = .5*(edges[first] + edges[first+1])
    inliers = z[np.abs(z-centre) <= config.inlier_band_m]
    if len(inliers) < .5*config.min_points:
        return None
    ground = float(np.median(inliers))
    spread = float(1.4826*np.median(np.abs(inliers-ground)))
    fraction = len(inliers)/len(z)
    if fraction < config.min_inlier_fraction or spread > config.max_spread_m:
        return None
    return GroundEstimate(ground, spread, int(len(inliers)), float(fraction))


class GroundTracker:
    """Median of the recent per-scan estimates, with their age."""
    def __init__(self, *, window_ns=1_000_000_000, max_age_ns=3_000_000_000, max_samples=30):
        if not valid_ns(window_ns) or not valid_ns(max_age_ns) or type(max_samples) is not int or max_samples < 1:
            raise ValueError('invalid ground tracker configuration')
        self.window_ns, self.max_age_ns = window_ns, max_age_ns
        self._samples = deque(maxlen=max_samples)          # (stamp_ns, GroundEstimate)

    def clear(self):
        self._samples.clear()

    def add(self, stamp_ns, estimate):
        if not valid_ns(stamp_ns) or not isinstance(estimate, GroundEstimate):
            raise ValueError('invalid ground sample')
        if self._samples and stamp_ns <= self._samples[-1][0]:
            raise ValueError('ground sample stamp did not advance')
        self._samples.append((stamp_ns, estimate))

    def current(self, now_ns):
        """``{'z_m', 'spread_m', 'scans', 'age_s', 'stamp_ns'}`` from the scans in the window, or None if stale."""
        if not self._samples or not valid_ns(now_ns):
            return None
        newest = self._samples[-1][0]
        age = (now_ns-newest)*1e-9
        if not -.05 <= age <= self.max_age_ns*1e-9:
            return None
        recent = [estimate for stamp, estimate in self._samples if newest-stamp <= self.window_ns]
        heights = np.array([estimate.z_m for estimate in recent])
        return {'z_m': float(np.median(heights)), 'spread_m': float(np.median([e.spread_m for e in recent])),
                'scans': len(recent), 'age_s': age, 'stamp_ns': newest}


def parse_ground_message(text, now_ns, *, max_age_ns=2_000_000_000):
    """The ground height from a ``track_fly.ground.v1`` JSON message if it is fresh, else None."""
    import json
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict) or data.get('schema') != SCHEMA:
        return None
    z, stamp = data.get('z_m'), data.get('stamp_ns')
    if (not isinstance(z, (int, float)) or isinstance(z, bool) or not math.isfinite(z) or
            not valid_ns(stamp) or not valid_ns(now_ns) or not -50_000_000 <= now_ns-stamp <= max_age_ns):
        return None
    return float(z)
