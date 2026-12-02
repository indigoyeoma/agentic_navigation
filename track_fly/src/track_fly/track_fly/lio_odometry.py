"""LiDAR-inertial odometry (FAST-LIO2) as a vehicle pose for Track Fly. Pure numpy: no ROS, no I/O.

FAST-LIO2 fuses the MID-360's points with the MID-360's own IMU and reports
where that IMU is, in a frame it fixes when it starts. Three things separate
that from the pose the rest of the stack uses (``track_fly_world -> base_link``):

* **The frame.** FAST-LIO's world is the IMU's frame at start-up. With the
  MID-360 hung upside down that frame is upside down too, and it knows
  nothing of north. ``LioFrame`` levels it with the filter's own gravity
  estimate and places it once, at an *anchor*: the autopilot's pose at that
  moment, or a configured position and heading. The position and heading of
  the anchor are never changed afterwards, so the pose stays continuous
  (which is the point of odometry). The levelling follows the filter: at
  rest an accelerometer bias cannot be told from a tilt, so "up" starts out
  about half a degree wrong and becomes right (0.02-0.1 degree in the
  simulated flights) once the vehicle has moved. ``relevel`` applies that
  slowly, turning the frame about the anchor point.
* **The body.** The pose is the IMU's, inside the sensor housing; the mount in
  ``vehicle_mounts.yaml`` carries it to ``base_link``.
* **The rate and the delay.** FAST-LIO answers once per scan (10 Hz), some
  tens of milliseconds after the scan ended. ``LioPropagator`` carries the last
  answer forward with the gyro and the estimated velocity to the newest IMU
  sample, so consumers get a pose at the IMU's rate with a few milliseconds
  of delay, as SUPER and other MID-360 flight stacks do.

``LioHealth`` says whether the result can be trusted (rate, age, matched
points, gravity drift, speed), and ``ReferenceComparison`` measures it against
the autopilot's estimate when both run.

Conventions: rotations are 3x3 matrices ``destination <- source``; quaternions
at the API boundary are x, y, z, w; world frames are z-up; ``base_link`` is
FLU. FAST-LIO's ``gravity`` is the acceleration of gravity in its world frame
(it points down, about 9.81 m/s^2), so "up" is its negative.
"""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from .types import RigidTransform, valid_ns

# Where the MID-360's IMU sits in the LiDAR frame (Livox MID-360 user manual; FAST-LIO's mid360.yaml
# carries the inverse: the LiDAR origin in the IMU frame, [-0.011, -0.02329, 0.04412]). Axes are parallel.
MID360_IMU_IN_LIDAR = (0.011, 0.02329, -0.04412)
STATUS_SCHEMA = 'track_fly.lio_status.v1'


# ---- rotations ---------------------------------------------------------------------------------
def quat_to_matrix(q):
    x, y, z, w = (float(v) for v in q)
    n = x*x + y*y + z*z + w*w
    if not math.isfinite(n) or abs(n-1.) > 1e-3:
        raise ValueError('quaternion is not a unit quaternion')
    s = 2./n
    return np.array(((1-s*(y*y+z*z), s*(x*y-z*w), s*(x*z+y*w)),
                     (s*(x*y+z*w), 1-s*(x*x+z*z), s*(y*z-x*w)),
                     (s*(x*z-y*w), s*(y*z+x*w), 1-s*(x*x+y*y))))


def matrix_to_quat(m):
    """x, y, z, w of a rotation matrix (Shepperd's method; w >= 0)."""
    m = np.asarray(m, dtype=float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = math.sqrt(trace+1.)*2
        q = ((m[2, 1]-m[1, 2])/s, (m[0, 2]-m[2, 0])/s, (m[1, 0]-m[0, 1])/s, .25*s)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.+m[0, 0]-m[1, 1]-m[2, 2])*2
        q = (.25*s, (m[0, 1]+m[1, 0])/s, (m[0, 2]+m[2, 0])/s, (m[2, 1]-m[1, 2])/s)
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.+m[1, 1]-m[0, 0]-m[2, 2])*2
        q = ((m[0, 1]+m[1, 0])/s, .25*s, (m[1, 2]+m[2, 1])/s, (m[0, 2]-m[2, 0])/s)
    else:
        s = math.sqrt(1.+m[2, 2]-m[0, 0]-m[1, 1])*2
        q = ((m[0, 2]+m[2, 0])/s, (m[1, 2]+m[2, 1])/s, .25*s, (m[1, 0]-m[0, 1])/s)
    norm = math.sqrt(sum(v*v for v in q))
    q = tuple(v/norm for v in q)
    return q if q[3] >= 0 else tuple(-v for v in q)


def rotation_from_rpy(roll, pitch, yaw):
    """Rz(yaw) Ry(pitch) Rx(roll): the body-fixed Z-Y-X convention of ``mounts.quaternion_from_rpy``."""
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch),
                              math.cos(yaw), math.sin(yaw))
    return np.array(((cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr),
                     (sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr),
                     (-sp, cp*sr, cp*cr)))


def exp_so3(rotation_vector):
    """Rotation matrix of a rotation vector (Rodrigues)."""
    v = np.asarray(rotation_vector, dtype=float)
    angle = float(np.linalg.norm(v))
    k = np.array(((0., -v[2], v[1]), (v[2], 0., -v[0]), (-v[1], v[0], 0.)))
    if angle < 1e-9:
        return np.eye(3) + k
    return np.eye(3) + math.sin(angle)/angle*k + (1-math.cos(angle))/(angle*angle)*(k @ k)


def yaw_of(rotation):
    """Heading of the body x axis in a z-up world, for any attitude."""
    return math.atan2(rotation[1, 0], rotation[0, 0])


def wrap(angle):
    return (angle + math.pi) % (2*math.pi) - math.pi


def tilt_of(rotation):
    """Angle between the body z axis and the world z axis."""
    return math.acos(max(-1., min(1., float(rotation[2, 2]))))


def _vector(value, name):
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError(f'{name} must be three finite numbers')
    return v


def _rotation(value, name):
    m = np.asarray(value, dtype=float)
    if m.shape != (3, 3) or not np.isfinite(m).all() or not np.allclose(m @ m.T, np.eye(3), atol=1e-4):
        raise ValueError(f'{name} must be a rotation matrix')
    return m


# ---- the mount ------------------------------------------------------------------------------------
def base_from_imu(base_from_lidar, imu_in_lidar=MID360_IMU_IN_LIDAR):
    """``base_link <- MID-360 IMU`` as ``(rotation 3x3, translation 3)`` from the LiDAR mount.

    The IMU's axes are parallel to the LiDAR's; its origin is ``imu_in_lidar`` in the LiDAR frame.
    """
    if not isinstance(base_from_lidar, RigidTransform):
        raise ValueError('the LiDAR mount must be a RigidTransform (base_link <- LiDAR)')
    rotation = quat_to_matrix(base_from_lidar.rotation)
    return rotation, np.asarray(base_from_lidar.translation, dtype=float) + rotation @ _vector(imu_in_lidar, 'IMU offset')


# ---- the frame ------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Anchor:
    """How the LIO frame was placed in the world, and what it implied."""
    stamp_ns: int
    source: str                     # 'reference' (the autopilot's pose) or 'fixed' (configured)
    position: tuple                 # base_link in the world at the anchor
    yaw_rad: float
    roll_rad: float                 # base_link's roll and pitch at the anchor, from the LIO gravity estimate
    pitch_rad: float
    gravity_m_s2: float


class LioFrame:
    """``track_fly_world <- FAST-LIO world`` and ``IMU -> base_link``, fixed at one anchor.

    ``anchor`` takes one FAST-LIO pose (``lio_from_imu``), the filter's gravity
    vector in the LIO frame, and where ``base_link`` is to be at that moment:
    a position and a heading. Roll and pitch are never taken from the caller;
    they follow from gravity, so the world's z axis is exactly "up" as the
    LIO measures it. Afterwards ``base_pose`` converts every LIO pose.
    """
    def __init__(self, base_from_imu_transform):
        rotation, translation = base_from_imu_transform
        self._r_bi = _rotation(rotation, 'base_from_imu rotation')
        self._p_bi = _vector(translation, 'base_from_imu translation')
        # IMU <- base_link
        self._r_ib = self._r_bi.T
        self._p_ib = -self._r_ib @ self._p_bi
        self._r_wl = None
        self._t_wl = None
        self.anchor_info = None
        self._up_l = None                 # "up" in the LIO frame as the frame is levelled now
        self._up_anchor = None            # ... and as it was at the anchor
        self._placed = None               # (base_link in the LIO frame at the anchor, position, yaw)

    @property
    def anchored(self):
        return self._r_wl is not None

    @property
    def imu_from_base_translation(self):
        """The ``base_link`` origin in the IMU frame (the lever arm between the two)."""
        return self._p_ib.copy()

    @property
    def base_from_imu_rotation(self):
        return self._r_bi.copy()

    def _base_in_lio(self, lio_from_imu):
        r_li, p_li = lio_from_imu
        r_li, p_li = _rotation(r_li, 'LIO rotation'), _vector(p_li, 'LIO position')
        return r_li @ self._r_ib, p_li + r_li @ self._p_ib

    def _place(self, up_l):
        """Level the LIO frame with ``up_l`` ("up" in it), keeping the anchor's position and heading."""
        (r_lb, p_lb), position, yaw = self._placed
        up_b = r_lb.T @ up_l                                   # which way is up, seen from base_link
        # R = Rz(yaw) Ry(pitch) Rx(roll) maps base_link to a z-up world when R^T z = up_b,
        # i.e. up_b = (-sin(pitch), sin(roll) cos(pitch), cos(roll) cos(pitch)).
        pitch = -math.asin(max(-1., min(1., float(up_b[0]))))
        roll = math.atan2(float(up_b[1]), float(up_b[2]))
        r_wb = rotation_from_rpy(roll, pitch, yaw)
        self._r_wl = r_wb @ r_lb.T
        self._t_wl = position - self._r_wl @ p_lb
        self._up_l = up_l
        return roll, pitch

    def anchor(self, lio_from_imu, gravity_lio, *, position, yaw_rad, stamp_ns, source):
        g = _vector(gravity_lio, 'gravity')
        magnitude = float(np.linalg.norm(g))
        if not 5. < magnitude < 15.:
            raise ValueError(f'gravity estimate of {magnitude:.2f} m/s^2 is not plausible')
        if type(yaw_rad) not in (int, float) or not math.isfinite(yaw_rad) or source not in ('reference', 'fixed') \
                or not valid_ns(stamp_ns):
            raise ValueError('invalid anchor')
        position = _vector(position, 'anchor position')
        self._placed = (self._base_in_lio(lio_from_imu), position, float(yaw_rad))
        self._up_anchor = -g/magnitude
        roll, pitch = self._place(self._up_anchor)
        self.anchor_info = Anchor(int(stamp_ns), source, tuple(float(v) for v in position), float(yaw_rad),
                                  roll, pitch, magnitude)
        return self.anchor_info

    def relevel(self, gravity_lio, *, max_step_rad):
        """Turn the frame's "up" towards the filter's current gravity estimate by at most ``max_step_rad``.

        ``base_link`` at the anchor keeps its position and heading; everything
        else turns about that point by the (small) change. Returns the angle
        that is still to go.
        """
        if not self.anchored:
            raise LookupError('the LIO frame has not been anchored yet')
        if type(max_step_rad) not in (int, float) or not math.isfinite(max_step_rad) or max_step_rad < 0:
            raise ValueError('invalid levelling step')
        g = _vector(gravity_lio, 'gravity')
        target = -g/np.linalg.norm(g)
        angle = math.acos(max(-1., min(1., float(self._up_l @ target))))
        if angle < 1e-7 or max_step_rad == 0:
            return angle
        step = min(angle, float(max_step_rad))
        axis = np.cross(self._up_l, target)
        axis /= np.linalg.norm(axis)
        up = self._up_l*math.cos(step) + np.cross(axis, self._up_l)*math.sin(step)
        self._place(up/np.linalg.norm(up))
        return angle - step

    @property
    def levelling_correction_rad(self):
        """How far "up" has been turned since the anchor (0 until ``relevel`` acts)."""
        if not self.anchored:
            raise LookupError('the LIO frame has not been anchored yet')
        return math.acos(max(-1., min(1., float(self._up_l @ self._up_anchor))))

    def gravity_drift_rad(self, gravity_lio):
        """Angle between the filter's current "up" and the one it had at the anchor.

        A fraction of a degree is the accelerometer bias being learnt; several
        degrees mean the filter has lost its footing.
        """
        if not self.anchored:
            raise LookupError('the LIO frame has not been anchored yet')
        g = _vector(gravity_lio, 'gravity')
        return math.acos(max(-1., min(1., float((-g/np.linalg.norm(g)) @ self._up_anchor))))

    def clear(self):
        self._r_wl = self._t_wl = self._up_l = self._up_anchor = self._placed = self.anchor_info = None

    def base_pose(self, lio_from_imu):
        """``(rotation, position)`` of ``base_link`` in ``track_fly_world``."""
        if not self.anchored:
            raise LookupError('the LIO frame has not been anchored yet')
        r_lb, p_lb = self._base_in_lio(lio_from_imu)
        return self._r_wl @ r_lb, self._r_wl @ p_lb + self._t_wl

    def imu_pose(self, lio_from_imu):
        """``(rotation, position)`` of the IMU in ``track_fly_world``."""
        if not self.anchored:
            raise LookupError('the LIO frame has not been anchored yet')
        r_li, p_li = lio_from_imu
        return self._r_wl @ np.asarray(r_li, dtype=float), self._r_wl @ np.asarray(p_li, dtype=float) + self._t_wl

    def world_vector(self, vector_lio):
        """A direction or velocity of the LIO frame, in the world."""
        if not self.anchored:
            raise LookupError('the LIO frame has not been anchored yet')
        return self._r_wl @ _vector(vector_lio, 'vector')

    def gravity_tilt_rad(self, gravity_lio):
        """How far the filter's current "up" is from the world's z axis (zero right after the anchor, and
        again whenever ``relevel`` has caught up)."""
        if not self.anchored:
            raise LookupError('the LIO frame has not been anchored yet')
        g = _vector(gravity_lio, 'gravity')
        up_w = self._r_wl @ (-g/np.linalg.norm(g))
        return math.acos(max(-1., min(1., float(up_w[2]))))

    def base_twist(self, r_wi, velocity_imu_world, gyro_imu):
        """Body-frame twist of ``base_link`` as nav_msgs/Odometry wants it: ``(linear, angular)``.

        ``velocity_imu_world`` is the IMU origin's velocity in the world and
        ``gyro_imu`` the angular rate in the IMU frame. ``base_link``'s origin
        is a lever arm away from the IMU, so it moves differently while turning.
        """
        r_wi = np.asarray(r_wi, dtype=float)
        gyro = _vector(gyro_imu, 'angular rate')
        v_base_world = _vector(velocity_imu_world, 'velocity') + r_wi @ np.cross(gyro, self._p_ib)
        r_wb = r_wi @ self._r_ib
        return r_wb.T @ v_base_world, self._r_bi @ gyro


# ---- the sensor's clock -----------------------------------------------------------------------------
class SensorClock:
    """Sensor stamps -> host clock.

    A MID-360 time-synchronised to the host (PTP, or a driver that stamps
    with host time, as the lab console's does) needs nothing: the stamps are
    used as they are (``source`` ``'sensor'``). Otherwise the stamps count
    from the sensor's power-up and the offset is the smallest
    ``arrival - stamp`` seen recently, i.e. the least delayed message
    (``'arrival'``). The offset may only fall quickly and rise slowly, so the
    host times it gives never go backwards because of one late message.
    """
    def __init__(self, *, max_sync_offset_ns=500_000_000, rise_ns_per_s=1_000_000):
        self.max_sync_offset_ns = int(max_sync_offset_ns)
        self.rise_ns_per_s = int(rise_ns_per_s)
        self.source = None
        self._offset = None
        self._last_arrival = None

    @property
    def offset_ns(self):
        return 0 if self.source == 'sensor' else self._offset

    def observe(self, stamp_ns, arrival_ns):
        """Feed one message (the IMU's are best: frequent and small)."""
        if not valid_ns(stamp_ns) or not valid_ns(arrival_ns):
            raise ValueError('invalid sensor or arrival time')
        delta = arrival_ns - stamp_ns
        if -20_000_000 <= delta <= self.max_sync_offset_ns:
            self.source = 'sensor'
            return
        if self.source == 'sensor' and self._offset is None:
            # One implausible stamp on a synchronised sensor: keep trusting the clock.
            return
        self.source = 'arrival'
        if self._offset is None:
            self._offset = delta
        else:
            elapsed = max(0, arrival_ns - self._last_arrival)
            self._offset = min(delta, self._offset + self.rise_ns_per_s*elapsed//1_000_000_000)
        self._last_arrival = arrival_ns

    def to_host(self, stamp_ns):
        if self.source is None:
            raise LookupError('no sensor message seen yet')
        return int(stamp_ns) + (0 if self.source == 'sensor' else self._offset)


# ---- propagation to the IMU's time ----------------------------------------------------------------------
@dataclass(frozen=True)
class LioState:
    """One FAST-LIO answer: the IMU's pose in the LIO frame at ``stamp_ns`` (sensor clock)."""
    stamp_ns: int
    rotation: np.ndarray            # LIO world <- IMU
    position: np.ndarray            # IMU origin in the LIO world
    velocity: np.ndarray            # of the IMU origin, in the LIO world
    gyro_bias: np.ndarray           # in the IMU frame


class LioPropagator:
    """The newest FAST-LIO state carried forward to each IMU sample.

    Orientation integrates the bias-corrected gyro; position moves with the
    filter's velocity. Acceleration is not integrated: between two scans
    (100 ms) a 2 m/s^2 manoeuvre is 1 cm, well under the map's cell size, and
    using it would need the accelerometer's scale and bias here as well.
    ``propagate`` returns None while there is no state or the state is older
    than ``max_age_ns`` (a stalled filter must not be extrapolated).
    """
    def __init__(self, *, max_age_ns=500_000_000, max_samples=400):
        self.max_age_ns = int(max_age_ns)
        self._imu = deque(maxlen=int(max_samples))      # (stamp_ns, gyro)
        self._state = None
        self._tip = None                                # (stamp_ns, rotation) of the last propagated sample
        self.gaps = 0

    @property
    def state(self):
        return self._state

    def clear(self):
        self._imu.clear()
        self._state = self._tip = None

    def add_state(self, state):
        if not isinstance(state, LioState) or not valid_ns(state.stamp_ns):
            raise ValueError('invalid LIO state')
        if self._state is not None and state.stamp_ns <= self._state.stamp_ns:
            raise ValueError('LIO state did not advance')
        self._state, self._tip = state, None

    def add_imu(self, stamp_ns, gyro):
        """Store one IMU sample; returns False for a stamp that did not advance (dropped)."""
        if not valid_ns(stamp_ns):
            raise ValueError('invalid IMU stamp')
        gyro = _vector(gyro, 'angular rate')
        if self._imu and stamp_ns <= self._imu[-1][0]:
            return False
        if self._imu and stamp_ns - self._imu[-1][0] > 50_000_000:
            self.gaps += 1
        self._imu.append((stamp_ns, gyro))
        return True

    def propagate(self):
        """``(stamp_ns, rotation, position, gyro)`` at the newest IMU sample, in the LIO frame, or None."""
        state = self._state
        if state is None or not self._imu:
            return None
        newest_ns, newest_gyro = self._imu[-1]
        if newest_ns <= state.stamp_ns or newest_ns - state.stamp_ns > self.max_age_ns:
            return None
        if self._tip is not None and self._tip[0] < newest_ns and self._tip[0] >= state.stamp_ns:
            start_ns, rotation = self._tip
        else:
            start_ns, rotation = state.stamp_ns, state.rotation
        previous_ns = start_ns
        for stamp_ns, gyro in self._imu:
            if stamp_ns <= start_ns:
                continue
            dt = (stamp_ns - previous_ns)*1e-9
            rotation = rotation @ exp_so3((gyro - state.gyro_bias)*dt)
            previous_ns = stamp_ns
        self._tip = (newest_ns, rotation)
        position = state.position + state.velocity*((newest_ns - state.stamp_ns)*1e-9)
        return newest_ns, rotation, position, newest_gyro - state.gyro_bias


# ---- health ------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class HealthConfig:
    max_age_s: float = 0.5            # newest FAST-LIO answer older than this: stale
    min_rate_hz: float = 5.           # FAST-LIO answers per second (the MID-360 scans at 10 Hz)
    min_effective_points: int = 50    # points matched to the map in the last scan
    max_residual_m: float = 0.3       # mean point-to-plane residual
    max_speed_m_s: float = 25.
    max_gravity_tilt_rad: float = math.radians(8.)
    min_imu_samples: int = 10         # per scan (200 Hz gives 20)
    # FAST-LIO (patched) reports how many matched points fix the position along its weakest direction
    # (the smallest eigenvalue of the sum of n n^T over the matched plane normals). Over flat ground with
    # nothing standing on it the level directions get none, and the estimate slides away while every other
    # figure looks fine. Fewer than ``min_constraint_points`` for ``unconstrained_scans`` scans in a row: not
    # usable. Simulated flights (docs/lio.md): open ground 0-1 (hundreds of metres of error), twelve thin
    # pillars 2-11 (0.1-0.4 m), a field with buildings and cars 26 or more (under 0.1 m), a room 80 or more.
    min_constraint_points: float = 3.
    weak_constraint_points: float = 20.      # below this the pose is used, with a note
    unconstrained_scans: int = 5
    # Once unconstrained, a few points flickering past the threshold are not a recovery: the pose is
    # trusted again only after this many scans in a row at ``weak_constraint_points`` or more.
    recovery_scans: int = 10

    def __post_init__(self):
        values = (self.max_age_s, self.min_rate_hz, self.max_residual_m, self.max_speed_m_s,
                  self.max_gravity_tilt_rad, self.min_constraint_points, self.weak_constraint_points)
        if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values) or \
                type(self.min_effective_points) is not int or self.min_effective_points < 0 or \
                type(self.min_imu_samples) is not int or self.min_imu_samples < 0 or \
                type(self.unconstrained_scans) is not int or self.unconstrained_scans < 1 or \
                type(self.recovery_scans) is not int or self.recovery_scans < 1 or \
                self.weak_constraint_points < self.min_constraint_points:
            raise ValueError('invalid LIO health configuration')


class LioHealth:
    """Is the FAST-LIO output usable right now? ``reasons`` lists what is wrong; ``notes`` what to know."""
    def __init__(self, config=HealthConfig()):
        if not isinstance(config, HealthConfig):
            raise ValueError('invalid LIO health configuration type')
        self.config = config
        self._arrival_ns = None
        self._rate_hz = None
        self._diag = None
        self._speed = None
        self._gravity_tilt = None
        self._low_points = 0
        self._unconstrained = 0           # consecutive scans with a direction nothing constrains
        self._recovering = 0              # consecutive well-constrained scans while unconstrained
        self._is_unconstrained = False
        self._constraint = None
        self.unconstrained_total = 0      # scans, since the start: the position may have slid during them
        self.scans = 0

    def clear(self):
        self.__init__(self.config)

    @property
    def unconstrained(self):
        """True while the LiDAR has had nothing to hold its position along some direction."""
        return self._is_unconstrained

    def on_state(self, arrival_ns, *, speed_m_s, gravity_tilt_rad=None, diagnostics=None):
        if not valid_ns(arrival_ns):
            raise ValueError('invalid arrival time')
        if self._arrival_ns is not None and arrival_ns > self._arrival_ns:
            rate = 1e9/(arrival_ns - self._arrival_ns)
            self._rate_hz = rate if self._rate_hz is None else .8*self._rate_hz + .2*rate
        self._arrival_ns = arrival_ns
        self._speed = float(speed_m_s)
        self._gravity_tilt = None if gravity_tilt_rad is None else float(gravity_tilt_rad)
        self._diag = diagnostics if isinstance(diagnostics, dict) else None
        self.scans += 1
        points = (self._diag or {}).get('effective_points')
        if type(points) is int and points < self.config.min_effective_points:
            self._low_points += 1
        else:
            self._low_points = 0
        constraint = (self._diag or {}).get('translation_constraint')
        self._constraint = None
        if isinstance(constraint, (list, tuple)) and len(constraint) == 3 and \
                all(type(v) in (int, float) and math.isfinite(v) for v in constraint):
            self._constraint = float(min(constraint))
            cfg = self.config
            self._unconstrained = self._unconstrained + 1 if self._constraint < cfg.min_constraint_points else 0
            self._recovering = self._recovering + 1 if self._constraint >= cfg.weak_constraint_points else 0
            if self._unconstrained >= cfg.unconstrained_scans:
                self._is_unconstrained = True
            elif self._is_unconstrained and self._recovering >= cfg.recovery_scans:
                self._is_unconstrained = False
            if self._is_unconstrained:
                self.unconstrained_total += 1

    def report(self, now_ns):
        cfg, reasons, notes = self.config, [], []
        age = None if self._arrival_ns is None else (now_ns - self._arrival_ns)*1e-9
        fresh = age is not None and -0.05 <= age <= cfg.max_age_s
        if self._arrival_ns is None:
            reasons.append('no LiDAR odometry received (is the LiDAR on, and was the vehicle still at start?)')
        elif not fresh:
            reasons.append(f'LiDAR odometry is {age:.2f} s old')
        else:
            if self._rate_hz is not None and self._rate_hz < cfg.min_rate_hz:
                reasons.append(f'LiDAR odometry rate {self._rate_hz:.1f} Hz is below {cfg.min_rate_hz:.0f} Hz')
            if self._speed is not None and (not math.isfinite(self._speed) or self._speed > cfg.max_speed_m_s):
                reasons.append(f'LiDAR odometry speed {self._speed:.1f} m/s is not plausible (diverged)')
            if self._gravity_tilt is not None and self._gravity_tilt > cfg.max_gravity_tilt_rad:
                reasons.append(f'LiDAR odometry gravity estimate moved {math.degrees(self._gravity_tilt):.1f} deg '
                               '(diverged)')
            diag = self._diag or {}
            points, residual = diag.get('effective_points'), diag.get('residual_mean')
            # One thin scan is normal (a turn towards open sky); several in a row is a scene the
            # LiDAR cannot localise in (open ground with nothing standing on it).
            if self._low_points >= 5:
                reasons.append(f'LiDAR odometry matched only {points} points for {self._low_points} scans '
                               '(too little structure in view)')
            if type(residual) in (int, float) and residual > cfg.max_residual_m:
                reasons.append(f'LiDAR odometry residual {residual:.2f} m is large')
            if self.unconstrained:
                reasons.append(f'LiDAR odometry has nothing to hold its position in one direction (only '
                               f'{self._constraint:.0f} matched points constrain it): open ground with nothing '
                               'standing on it?')
            else:
                if self.unconstrained_total:
                    notes.append(f'the position was unconstrained for {self.unconstrained_total/10.:.0f} s earlier '
                                 'and may have slid by an unknown amount')
                if self._constraint is not None and self._constraint < cfg.weak_constraint_points:
                    notes.append(f'only {self._constraint:.0f} matched points hold the position in its weakest '
                                 'direction: expect decimetres of drift')
            samples = diag.get('imu_samples')
            if type(samples) is int and samples < cfg.min_imu_samples:
                notes.append(f'only {samples} IMU samples in the last scan')
            if diag.get('point_times') is False:
                notes.append('the LiDAR sends no per-point times: scans are not motion-compensated')
        return {'fresh': fresh, 'healthy': fresh and not reasons, 'age_s': age, 'rate_hz': self._rate_hz,
                'reasons': reasons, 'notes': notes, 'scans': self.scans, 'constraint_points': self._constraint,
                'unconstrained_scans': self.unconstrained_total}


# ---- against the autopilot ------------------------------------------------------------------------------
class ReferenceComparison:
    """LIO pose against a reference pose of the same body (the autopilot's EKF), sample by sample.

    Both are ``base_link`` in ``track_fly_world``; the LIO frame was anchored
    on the reference, so the difference starts at zero and what grows is how
    the two estimators part: GPS wander and compass error on one side, LIO
    drift on the other. Neither is the truth.
    """
    def __init__(self, *, window=600):
        self._recent = deque(maxlen=int(window))
        self.clear()

    def clear(self):
        self._recent.clear()
        self.samples = 0
        self.max_horizontal_m = self.max_vertical_m = self.max_yaw_rad = 0.
        self.path_m = 0.
        self._last_position = None
        self.last = None

    def add(self, lio_rotation, lio_position, reference_rotation, reference_position):
        lio_p, ref_p = _vector(lio_position, 'LIO position'), _vector(reference_position, 'reference position')
        d = lio_p - ref_p
        horizontal, vertical = float(math.hypot(d[0], d[1])), float(d[2])
        yaw = wrap(yaw_of(np.asarray(lio_rotation)) - yaw_of(np.asarray(reference_rotation)))
        if self._last_position is not None:
            self.path_m += float(np.linalg.norm(lio_p - self._last_position))
        self._last_position = lio_p
        self.samples += 1
        self.max_horizontal_m = max(self.max_horizontal_m, horizontal)
        self.max_vertical_m = max(self.max_vertical_m, abs(vertical))
        self.max_yaw_rad = max(self.max_yaw_rad, abs(yaw))
        self.last = {'horizontal_m': horizontal, 'vertical_m': vertical, 'yaw_rad': yaw,
                     'east_m': float(d[0]), 'north_m': float(d[1])}
        self._recent.append((horizontal, abs(vertical), abs(yaw)))
        return self.last

    def report(self):
        if not self.samples:
            return None
        recent = np.asarray(self._recent)
        return {**self.last, 'samples': self.samples, 'path_m': self.path_m,
                'max_horizontal_m': self.max_horizontal_m, 'max_vertical_m': self.max_vertical_m,
                'max_yaw_rad': self.max_yaw_rad,
                'recent_mean_horizontal_m': float(recent[:, 0].mean()),
                'recent_mean_vertical_m': float(recent[:, 1].mean())}


# ---- parsing FAST-LIO's status line -------------------------------------------------------------------------
def parse_fast_lio_status(text):
    """The patched FAST-LIO's per-scan JSON (``fast_lio.status.v1``) as a dict, or None if unusable."""
    import json
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict) or data.get('schema') != 'fast_lio.status.v1':
        return None
    try:
        for name, size in (('position', 3), ('orientation', 4), ('gravity', 3), ('velocity', 3),
                           ('gyro_bias', 3), ('accel_bias', 3)):
            data[name] = tuple(float(v) for v in data[name])
            if len(data[name]) != size or not all(math.isfinite(v) for v in data[name]):
                return None
        data['stamp'] = float(data['stamp'])
        if abs(sum(v*v for v in data['orientation']) - 1.) > 1e-3:
            return None
    except (KeyError, TypeError, ValueError):
        return None
    return data if math.isfinite(data['stamp']) and data['stamp'] > 0 else None


def state_from_status(data):
    """``LioState`` of a parsed FAST-LIO status (``parse_fast_lio_status``)."""
    return LioState(int(round(data['stamp']*1e9)), quat_to_matrix(data['orientation']),
                    np.asarray(data['position'], dtype=float), np.asarray(data['velocity'], dtype=float),
                    np.asarray(data['gyro_bias'], dtype=float))
