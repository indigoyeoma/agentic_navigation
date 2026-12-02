"""Read-only ArduPilot telemetry validation. Pure Python: no ROS, no MAVLink.

``VehicleStateMonitor`` receives already-decoded telemetry (heartbeat state,
EKF local odometry, battery, GPS fix) and answers two questions for the rest
of the stack: "what is the vehicle pose right now, and can it be trusted?" and
"what is the vehicle doing?" (armed, flight mode, battery, link). It cannot
send anything to the autopilot; there is no output path in this module.

Conventions: the autopilot's EKF local frame, as republished by MAVROS, is ENU
and becomes ``track_fly_world``; the body frame is FLU ``base_link``; the
linear and angular twist are expressed in the body frame, as in
``nav_msgs/Odometry``.

Estimator resets. ArduPilot's EKF3 occasionally moves its solution in one
step: a GPS glitch or origin change shifts the position, and a yaw reset
(in-flight magnetometer alignment shortly after take-off, a compass or GSF
yaw reset, a lane switch) turns the heading. MAVROS does not forward the
EKF's reset counters, so both are detected here from consecutive samples: a
position step faster than ``max_speed_m_s`` or a heading change that the
measured yaw rate does not explain. Each reset bumps ``reset_count``, marks the
pose unhealthy for ``jump_hold_s`` and records ``last_reset``: the rigid
motion of the frame (``x_new = to + Rz(yaw_rad) (x_old - pivot)``) with which
consumers can carry things they built in the old frame into the new one.
"""
from dataclasses import dataclass
import math

from .types import RigidTransform, valid_ns

SCHEMA = 'track_fly.vehicle_status.v1'


@dataclass(frozen=True)
class MonitorConfig:
    max_heartbeat_age_s: float = 2.5      # ArduPilot sends HEARTBEAT at 1 Hz
    max_odometry_age_s: float = 0.5
    min_odometry_rate_hz: float = 8.
    max_speed_m_s: float = 25.            # anything faster between samples is an estimator jump
    jump_margin_m: float = 0.5
    jump_hold_s: float = 2.               # pose is reported unhealthy this long after a jump
    max_tilt_rad: float = math.radians(50.)
    # A heading change this much larger than the gyro explains is a yaw reset (8.6 deg),
    # plus this fraction of the measured yaw rate times the sample interval.
    yaw_jump_rad: float = .15
    yaw_rate_tolerance: float = .5
    max_yaw_check_gap_s: float = .5      # longer gaps: the rate may have changed, do not judge
    max_battery_age_s: float = 5.
    min_battery_fraction: float = 0.2
    min_battery_voltage_v: float = 0.     # 0 disables the voltage check

    def __post_init__(self):
        values = (self.max_heartbeat_age_s, self.max_odometry_age_s, self.min_odometry_rate_hz,
                  self.max_speed_m_s, self.jump_margin_m, self.jump_hold_s, self.max_tilt_rad,
                  self.max_battery_age_s, self.yaw_jump_rad, self.yaw_rate_tolerance,
                  self.max_yaw_check_gap_s)
        if (any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values) or
                type(self.min_battery_fraction) not in (int, float) or
                not 0 <= self.min_battery_fraction < 1 or
                type(self.min_battery_voltage_v) not in (int, float) or
                not math.isfinite(self.min_battery_voltage_v) or self.min_battery_voltage_v < 0):
            raise ValueError('invalid vehicle monitor configuration')


@dataclass(frozen=True)
class VehicleOdometry:
    stamp_ns: int
    transform: RigidTransform             # track_fly_world <- base_link
    linear_body: tuple                    # m/s, FLU
    angular_body: tuple                   # rad/s, FLU
    reset_count: int                      # increments whenever the estimate jumped

    @property
    def tilt_rad(self):
        x, y, _, _ = self.transform.rotation
        # Angle between body z and world z for a unit quaternion.
        return math.acos(max(-1., min(1., 1.-2.*(x*x+y*y))))

    @property
    def speed_m_s(self):
        return math.sqrt(sum(v*v for v in self.linear_body))

    @property
    def yaw_rad(self):
        x, y, z, w = self.transform.rotation
        return math.atan2(2.*(w*z + x*y), 1. - 2.*(y*y + z*z))

    @property
    def world_velocity(self):
        return _rotate(self.transform.rotation, self.linear_body)

    @property
    def yaw_rate_rad_s(self):
        """Rate of change of the heading: the world z part of the body angular velocity."""
        return _rotate(self.transform.rotation, self.angular_body)[2]


def _rotate(q, v):
    x, y, z, w = q
    vx, vy, vz = v
    cx, cy, cz = y*vz - z*vy, z*vx - x*vz, x*vy - y*vx
    dx, dy, dz = y*cz - z*cy, z*cx - x*cz, x*cy - y*cx
    return (vx + 2*(w*cx + dx), vy + 2*(w*cy + dy), vz + 2*(w*cz + dz))


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def _finite(values):
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
               for v in values)


def _age(now_ns, stamp_ns):
    return None if stamp_ns is None else (now_ns-stamp_ns)*1e-9


class VehicleStateMonitor:
    """Latest validated vehicle state with explicit health reasons.

    All ``on_*`` methods take the source stamp and the receive time in the
    node's clock. A rejected sample raises ``ValueError`` and leaves the last
    good state untouched; staleness is then caught by ``status``.
    """
    def __init__(self, config=MonitorConfig(), *, accepted_odometry_frames=('odom', 'map'),
                 body_frame='base_link'):
        if not isinstance(config, MonitorConfig):
            raise ValueError('invalid vehicle monitor configuration type')
        if (not accepted_odometry_frames or
                not all(isinstance(f, str) and f for f in accepted_odometry_frames) or
                not isinstance(body_frame, str) or not body_frame):
            raise ValueError('odometry frame names must be non-empty strings')
        self.config = config
        self._frames = tuple(accepted_odometry_frames)
        self._body_frame = body_frame
        self._heartbeat = None            # (received_ns, connected, armed, guided, mode, system_status)
        self._odometry = None
        self._odometry_received_ns = None
        self._rate_hz = None
        self._reset_count = 0
        self._jump_ns = None
        self._last_reset = None
        self._battery = None              # (received_ns, voltage, fraction or None)
        self._gps = None                  # (received_ns, status)
        self.rejected = 0
        self.last_rejection = None

    # ---- inputs -----------------------------------------------------------
    def on_state(self, *, connected, armed, guided, mode, system_status, received_ns):
        if (type(connected) is not bool or type(armed) is not bool or type(guided) is not bool or
                not isinstance(mode, str) or type(system_status) is not int or
                not valid_ns(received_ns)):
            raise self._reject('malformed autopilot state')
        self._heartbeat = (received_ns, connected, armed, guided, mode[:32], system_status)

    def on_odometry(self, *, stamp_ns, frame_id, child_frame_id, position, orientation_xyzw,
                    linear, angular, received_ns):
        """Validate one EKF local-position sample and return ``VehicleOdometry``."""
        if not valid_ns(stamp_ns) or not valid_ns(received_ns):
            raise self._reject('invalid odometry timestamp')
        if frame_id not in self._frames or child_frame_id != self._body_frame:
            raise self._reject(f'unexpected odometry frames {frame_id!r} -> {child_frame_id!r}')
        try:
            position = tuple(float(v) for v in position)
            orientation = tuple(float(v) for v in orientation_xyzw)
            linear = tuple(float(v) for v in linear)
            angular = tuple(float(v) for v in angular)
        except (TypeError, ValueError):
            raise self._reject('malformed odometry values') from None
        if (len(position) != 3 or len(orientation) != 4 or len(linear) != 3 or len(angular) != 3 or
                not _finite(position+orientation+linear+angular)):
            raise self._reject('non-finite odometry')
        norm = math.sqrt(sum(v*v for v in orientation))
        if not .99 <= norm <= 1.01:
            raise self._reject('odometry orientation is not a unit quaternion')
        orientation = tuple(v/norm for v in orientation)
        age = (received_ns-stamp_ns)*1e-9
        if not -.05 <= age <= self.config.max_odometry_age_s:
            # A constant offset here means the autopilot and companion clocks
            # are not synchronised (MAVROS timesync has not converged).
            raise self._reject(f'odometry stamp is {age:+.3f} s from the receive time')
        previous = self._odometry
        sample = VehicleOdometry(stamp_ns, RigidTransform(position, orientation), linear, angular,
                                 self._reset_count)
        if previous is not None:
            if stamp_ns <= previous.stamp_ns:
                raise self._reject('odometry stamp did not advance')
            dt = (stamp_ns-previous.stamp_ns)*1e-9
            step = math.dist(position, previous.transform.translation)
            # EKF origin change, lane switch or GPS glitch: the frame is no longer
            # continuous with what the map and belief were built in.
            moved = step > self.config.max_speed_m_s*dt + self.config.jump_margin_m
            turned, yaw_jump = False, 0.
            if dt <= self.config.max_yaw_check_gap_s:
                # The heading should change by what the gyro measured (trapezoid rule).
                rates = (previous.yaw_rate_rad_s, sample.yaw_rate_rad_s)
                expected = .5*(rates[0]+rates[1])*dt
                yaw_jump = _wrap(sample.yaw_rad - previous.yaw_rad - expected)
                allowed = self.config.yaw_jump_rad + self.config.yaw_rate_tolerance*max(map(abs, rates))*dt
                turned = abs(yaw_jump) > allowed
            if moved or turned:
                self._reset_count += 1
                self._jump_ns = received_ns
                # Where the vehicle would be now in the old frame, and where it is in the new one.
                pivot = tuple(p + v*dt for p, v in zip(previous.transform.translation, previous.world_velocity))
                self._last_reset = {
                    'stamp_ns': stamp_ns, 'kind': 'position and yaw' if moved and turned else
                    'position' if moved else 'yaw',
                    'pivot': list(pivot), 'to': list(position), 'yaw_rad': yaw_jump if turned else 0.,
                    'position_jump_m': math.dist(pivot, position)}
                sample = VehicleOdometry(stamp_ns, sample.transform, linear, angular, self._reset_count)
            if 0 < dt < 5.:
                rate = 1./dt
                self._rate_hz = rate if self._rate_hz is None else .9*self._rate_hz + .1*rate
        self._odometry, self._odometry_received_ns = sample, received_ns
        return sample

    def on_battery(self, *, voltage_v, fraction, received_ns):
        if (not _finite((voltage_v,)) or voltage_v < 0 or not valid_ns(received_ns) or
                (fraction is not None and (not _finite((fraction,)) or not 0 <= fraction <= 1))):
            raise self._reject('malformed battery state')
        self._battery = (received_ns, float(voltage_v), None if fraction is None else float(fraction))

    def on_gps(self, *, status, received_ns):
        if type(status) is not int or not valid_ns(received_ns):
            raise self._reject('malformed GPS fix')
        self._gps = (received_ns, status)

    def _reject(self, reason):
        self.rejected += 1
        self.last_rejection = reason
        return ValueError(reason)

    # ---- outputs ----------------------------------------------------------
    @property
    def odometry(self):
        return self._odometry

    @property
    def reset_count(self):
        return self._reset_count

    @property
    def last_reset(self):
        return None if self._last_reset is None else dict(self._last_reset)

    def status(self, now_ns):
        """JSON-serialisable health summary; ``ok`` is False if any reason is listed."""
        if not valid_ns(now_ns):
            raise ValueError('invalid clock')
        cfg, reasons = self.config, []
        hb = self._heartbeat
        hb_age = _age(now_ns, hb[0]) if hb else None
        connected = bool(hb and hb[1] and 0 <= hb_age <= cfg.max_heartbeat_age_s)
        if hb is None:
            reasons.append('no autopilot heartbeat received')
        elif not hb[1]:
            reasons.append('autopilot link reports disconnected')
        elif not 0 <= hb_age <= cfg.max_heartbeat_age_s:
            reasons.append(f'autopilot heartbeat is {hb_age:.1f} s old')

        odom = self._odometry
        odom_age = _age(now_ns, self._odometry_received_ns)
        fresh = odom is not None and 0 <= odom_age <= cfg.max_odometry_age_s
        healthy, odom_reason = fresh, None
        if odom is None:
            odom_reason = 'no local position received'
        elif not fresh:
            odom_reason = f'local position is {odom_age:.2f} s old'
        elif self._jump_ns is not None and (now_ns-self._jump_ns)*1e-9 < cfg.jump_hold_s:
            healthy, odom_reason = False, 'local position jumped (estimator reset)'
        elif odom.tilt_rad > cfg.max_tilt_rad:
            healthy, odom_reason = False, f'tilt {math.degrees(odom.tilt_rad):.0f} deg exceeds limit'
        elif self._rate_hz is not None and self._rate_hz < cfg.min_odometry_rate_hz:
            healthy, odom_reason = False, (f'local position rate {self._rate_hz:.1f} Hz is below '
                                           f'{cfg.min_odometry_rate_hz:.0f} Hz (raise SR0_POSITION / SR0_EXTRA1)')
        if odom_reason:
            reasons.append(odom_reason)

        battery = None
        if self._battery is not None:
            b_age = _age(now_ns, self._battery[0])
            battery = {'voltage_v': self._battery[1], 'fraction': self._battery[2], 'age_s': b_age}
            if 0 <= b_age <= cfg.max_battery_age_s:
                if self._battery[2] is not None and self._battery[2] < cfg.min_battery_fraction:
                    reasons.append(f'battery at {100*self._battery[2]:.0f}%')
                if cfg.min_battery_voltage_v and self._battery[1] < cfg.min_battery_voltage_v:
                    reasons.append(f'battery at {self._battery[1]:.1f} V')
        gps = None if self._gps is None else {'status': self._gps[1],
                                              'age_s': _age(now_ns, self._gps[0])}
        return {
            'schema': SCHEMA, 'stamp_ns': now_ns, 'ok': not reasons, 'reasons': reasons,
            'link': {'connected': connected, 'heartbeat_age_s': hb_age},
            'armed': bool(hb and hb[2]) if connected else None,
            'guided': bool(hb and hb[3]) if connected else None,
            'mode': hb[4] if connected else None,
            'system_status': hb[5] if connected else None,
            'battery': battery, 'gps': gps,
            'odometry': {
                'fresh': fresh, 'healthy': healthy, 'age_s': odom_age, 'rate_hz': self._rate_hz,
                'reset_count': self._reset_count,
                'last_reset': self.last_reset,
                'position': list(odom.transform.translation) if odom else None,
                'speed_m_s': odom.speed_m_s if odom else None,
                'tilt_rad': odom.tilt_rad if odom else None,
            },
            'rejected': self.rejected, 'last_rejection': self.last_rejection,
        }


# ---- carrying state across an estimator reset -----------------------------------------------------
def reset_from_status(status):
    """``last_reset`` of a ``track_fly.vehicle_status.v1`` dict as ``(yaw_rad, pivot, to)``, or None.

    None when the status has no usable reset record (older publishers, the bench
    vehicle): the caller then cannot carry anything across and must start over.
    """
    if not isinstance(status, dict):
        return None
    reset = (status.get('odometry') or {}).get('last_reset')
    if not isinstance(reset, dict):
        return None
    try:
        yaw = float(reset['yaw_rad'])
        pivot = tuple(float(v) for v in reset['pivot'])
        to = tuple(float(v) for v in reset['to'])
    except (KeyError, TypeError, ValueError):
        return None
    if len(pivot) != 3 or len(to) != 3 or not _finite((yaw,) + pivot + to) or abs(yaw) > math.pi:
        return None
    return yaw, pivot, to


def reframe_point(point, reset):
    """A world point built before the reset, in the frame after it (``to + Rz(yaw) (p - pivot)``).

    Accepts 2-D or 3-D points; the vertical shift is ``to_z - pivot_z``.
    """
    yaw, pivot, to = reset
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = point[0]-pivot[0], point[1]-pivot[1]
    moved = (to[0] + c*dx - s*dy, to[1] + s*dx + c*dy)
    if len(point) > 2:
        moved += (point[2] + to[2] - pivot[2],)
    return moved


def reframe_vector(vector, reset):
    """A world direction or velocity turned by the reset's yaw (no translation)."""
    c, s = math.cos(reset[0]), math.sin(reset[0])
    turned = (c*vector[0] - s*vector[1], s*vector[0] + c*vector[1])
    return turned + tuple(vector[2:])
