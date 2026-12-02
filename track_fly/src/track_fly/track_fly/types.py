"""Immutable data contracts for calibrated observations and target belief.

Positions and velocities use one caller-selected inertial frame, metres and
seconds. Timestamps are positive integer source-clock nanoseconds. A missing
3-D position is a bearing-only observation, never a position at the origin.
"""
from dataclasses import dataclass
import math


Vec3 = tuple[float, float, float]


def valid_ns(value):
    return type(value) is int and 0 < value <= 2**63 - 1


def finite_vector(value, size=3):
    return (isinstance(value, (tuple, list)) and len(value) == size and
            all(type(v) in (int, float) and math.isfinite(v) for v in value))


def valid_frame(value):
    return isinstance(value, str) and 0 < len(value) <= 128 and not any(c.isspace() for c in value)


def valid_appearance(value):
    return (isinstance(value, (tuple, list)) and len(value) <= 96 and
            all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in value) and
            (not value or abs(sum(value) - 1.) <= 1e-6))


# Labels for how a measurement's range was obtained ('' = not stated, as in
# older producers). They describe the evidence; they grant nothing.
RANGE_SOURCES = ('', 'feet', 'lidar', 'lidar+feet', 'head', 'height', 'size', 'head+size',
                 'height+size', 'depth')


def valid_covariance(value, variance):
    """A symmetric positive semi-definite 3x3 covariance (row-major, 9 numbers).

    Its diagonal must not exceed the per-axis ``variance``, which therefore
    stays a conservative bound for code that reads only the diagonal.
    Pure Python: principal minors are checked with a small relative tolerance.
    """
    if not finite_vector(value, 9):
        return False
    c = [[float(value[3*i+j]) for j in range(3)] for i in range(3)]
    scale = max(1e-12, max(abs(v) for row in c for v in row))
    tolerance = 1e-9*scale
    if any(abs(c[i][j]-c[j][i]) > tolerance for i in range(3) for j in range(i+1, 3)):
        return False
    if any(c[i][i] < -tolerance or c[i][i] > variance[i]*(1.+1e-9)+1e-15 for i in range(3)):
        return False
    minors = (c[0][0]*c[1][1]-c[0][1]*c[1][0], c[0][0]*c[2][2]-c[0][2]*c[2][0],
              c[1][1]*c[2][2]-c[1][2]*c[2][1])
    determinant = (c[0][0]*(c[1][1]*c[2][2]-c[1][2]*c[2][1]) -
                   c[0][1]*(c[1][0]*c[2][2]-c[1][2]*c[2][0]) +
                   c[0][2]*(c[1][0]*c[2][1]-c[1][1]*c[2][0]))
    return all(m >= -tolerance*scale for m in minors) and determinant >= -tolerance*scale*scale


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self):
        if (type(self.width) is not int or type(self.height) is not int or
                not 0 < self.width <= 8192 or not 0 < self.height <= 8192 or
                not finite_vector((self.fx, self.fy, self.cx, self.cy), 4) or
                self.fx <= 0 or self.fy <= 0 or not 0 <= self.cx <= self.width or
                not 0 <= self.cy <= self.height):
            raise ValueError('invalid rectified pinhole camera')


@dataclass(frozen=True)
class RigidTransform:
    # Source/destination direction is explicit at each API boundary.
    # Translation in destination coordinates; quaternion x,y,z,w.
    translation: Vec3
    rotation: tuple[float, float, float, float]

    def __post_init__(self):
        if (not finite_vector(self.translation) or not finite_vector(self.rotation, 4) or
                abs(sum(v*v for v in self.rotation) - 1.) > 1e-6):
            raise ValueError('invalid calibrated rigid transform')
        object.__setattr__(self, 'translation', tuple(self.translation))
        object.__setattr__(self, 'rotation', tuple(self.rotation))


@dataclass(frozen=True)
class PersonMeasurement:
    stamp_ns: int
    frame: str
    position: Vec3 | None
    position_variance: Vec3
    appearance: tuple[float, ...]
    confidence: float
    box: tuple[float, float, float, float]
    detector_id: str = ''
    # Optional ray in the measurement frame at stamp_ns, directed through the
    # box centre. It is a bearing, not a depth or a person position.
    bearing_origin: Vec3 | None = None
    bearing_direction: Vec3 | None = None
    # Optional full position covariance (row-major 3x3). Its diagonal never
    # exceeds position_variance, which remains the conservative per-axis
    # bound. A range estimate from image cues is far less certain along the
    # viewing ray than across it; only a full covariance can say so.
    position_covariance: tuple | None = None
    # How the range was obtained; see RANGE_SOURCES. Informational.
    range_source: str = ''

    def __post_init__(self):
        if (not valid_ns(self.stamp_ns) or not valid_frame(self.frame) or
                (self.position is not None and not finite_vector(self.position)) or
                not finite_vector(self.position_variance) or any(v <= 0 for v in self.position_variance) or
                not valid_appearance(self.appearance) or
                type(self.confidence) not in (int, float) or not math.isfinite(self.confidence) or
                not 0 <= self.confidence <= 1 or not finite_vector(self.box, 4) or
                not self.box[0] < self.box[2] or not self.box[1] < self.box[3] or
                not isinstance(self.detector_id, str) or len(self.detector_id) > 128 or
                (self.bearing_origin is None) != (self.bearing_direction is None) or
                (self.bearing_origin is not None and
                 (not finite_vector(self.bearing_origin) or not finite_vector(self.bearing_direction) or
                  abs(sum(v*v for v in self.bearing_direction) - 1.) > 1e-6)) or
                (self.position_covariance is not None and
                 (self.position is None or
                  not valid_covariance(self.position_covariance, self.position_variance))) or
                self.range_source not in RANGE_SOURCES):
            raise ValueError('invalid person measurement')
        if self.position is not None:
            object.__setattr__(self, 'position', tuple(self.position))
        object.__setattr__(self, 'position_variance', tuple(self.position_variance))
        object.__setattr__(self, 'appearance', tuple(self.appearance))
        object.__setattr__(self, 'box', tuple(self.box))
        if self.bearing_origin is not None:
            object.__setattr__(self, 'bearing_origin', tuple(self.bearing_origin))
            object.__setattr__(self, 'bearing_direction', tuple(self.bearing_direction))
        if self.position_covariance is not None:
            object.__setattr__(self, 'position_covariance', tuple(float(v) for v in self.position_covariance))


@dataclass(frozen=True)
class TargetEstimate:
    stamp_ns: int
    last_observed_ns: int
    frame: str
    position: Vec3
    velocity: Vec3
    position_variance: Vec3
    appearance: tuple[float, ...]
    track_id: int
    status: str

    def __post_init__(self):
        if (not valid_ns(self.stamp_ns) or not valid_ns(self.last_observed_ns) or
                self.last_observed_ns > self.stamp_ns or not valid_frame(self.frame) or
                not finite_vector(self.position) or not finite_vector(self.velocity) or
                not finite_vector(self.position_variance) or any(v <= 0 for v in self.position_variance) or
                not valid_appearance(self.appearance) or type(self.track_id) is not int or self.track_id <= 0 or
                self.status not in ('acquiring', 'tracking', 'predicted', 'lost')):
            raise ValueError('invalid target estimate')
        for name in ('position', 'velocity', 'position_variance', 'appearance'):
            object.__setattr__(self, name, tuple(getattr(self, name)))
