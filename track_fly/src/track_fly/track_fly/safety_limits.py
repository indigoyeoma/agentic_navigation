"""Pure geometric limits shared by every command gate.

No ROS, no clocks and no I/O: each function maps validated numbers to a bound
or a limited command, so the simulated gate and the shadow (display-only)
follower apply exactly the same rules. None of these functions can make a
command larger than the one it was given.
"""
from dataclasses import dataclass
import math


def _finite(*values):
    return all(type(v) in (int, float) and math.isfinite(v) for v in values)


def _pair(value, name):
    try:
        x, y = (float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be a finite 2-D vector') from exc
    if not _finite(x, y):
        raise ValueError(f'{name} must be a finite 2-D vector')
    return x, y


def braking_margin(speed_m_s, *, latency_s, max_decel_m_s2):
    """Distance travelled before a stop command has taken full effect.

    ``latency_s`` is the total sensing-to-actuation delay during which the
    vehicle keeps its current speed; after that it is assumed to brake at
    ``max_decel_m_s2``. The result is added to the vehicle envelope when a
    proposed step is checked against the obstacle map.
    """
    if (not _finite(speed_m_s, latency_s, max_decel_m_s2) or speed_m_s < 0 or
            latency_s < 0 or max_decel_m_s2 <= 0):
        raise ValueError('speed and latency must be non-negative and deceleration positive')
    return speed_m_s*latency_s + speed_m_s*speed_m_s/(2.*max_decel_m_s2)


@dataclass(frozen=True)
class KeepoutResult:
    velocity_xy: tuple
    limited: bool
    inside: bool
    distance_m: float
    slack_m: float


def keepout_limited_velocity(position_xy, velocity_xy, person_xy, *, keepout_m,
                             sigma_m=0., horizon_s=1.):
    """Remove the part of a horizontal velocity that closes on the person.

    The person is treated as a disc of radius ``keepout_m + 2*sigma_m`` around
    the estimated position. Outside the disc, the approach speed is capped so
    the vehicle cannot reach the boundary within ``horizon_s``. Inside it, no
    approach component is allowed at all. The tangential component is kept:
    straight-line tangential motion never reduces the distance. With the
    vehicle exactly on the estimate no direction is known to be away, so the
    result is zero.
    """
    px, py = _pair(position_xy, 'position')
    vx, vy = _pair(velocity_xy, 'velocity')
    tx, ty = _pair(person_xy, 'person position')
    if (not _finite(keepout_m, sigma_m, horizon_s) or keepout_m <= 0 or sigma_m < 0 or
            horizon_s <= 0):
        raise ValueError('keep-out radius and horizon must be positive, sigma non-negative')
    rx, ry = px-tx, py-ty
    distance = math.hypot(rx, ry)
    radius = keepout_m + 2.*sigma_m
    slack = distance-radius
    if distance < 1e-6:
        return KeepoutResult((0., 0.), bool(vx or vy), True, distance, slack)
    nx, ny = rx/distance, ry/distance           # unit vector pointing away from the person
    away = vx*nx + vy*ny                        # > 0 opens the distance
    floor = 0. if slack <= 0 else -slack/horizon_s
    if away >= floor:
        return KeepoutResult((vx, vy), False, slack <= 0, distance, slack)
    correction = floor-away
    return KeepoutResult((vx + correction*nx, vy + correction*ny), True, slack <= 0,
                         distance, slack)


def retreat_velocity(position_xy, person_xy, *, keepout_m, sigma_m=0., gain_per_s=1.,
                     max_speed_m_s):
    """Horizontal velocity that backs straight away from a person who is too close.

    Returns ``(0, 0)`` outside the keep-out disc. The caller must still check
    the proposed step against the obstacle map; this only gives the direction
    and a bounded magnitude proportional to the penetration depth.
    """
    px, py = _pair(position_xy, 'position')
    tx, ty = _pair(person_xy, 'person position')
    if (not _finite(keepout_m, sigma_m, gain_per_s, max_speed_m_s) or keepout_m <= 0 or
            sigma_m < 0 or gain_per_s <= 0 or max_speed_m_s <= 0):
        raise ValueError('invalid retreat parameters')
    rx, ry = px-tx, py-ty
    distance = math.hypot(rx, ry)
    penetration = keepout_m + 2.*sigma_m - distance
    if penetration <= 0 or distance < 1e-6:
        return 0., 0.
    speed = min(max_speed_m_s, gain_per_s*penetration)
    return speed*rx/distance, speed*ry/distance


@dataclass(frozen=True)
class Geofence:
    """Vertical cylinder in the world frame: centre, radius and altitude band."""
    center_xy: tuple
    radius_m: float
    min_z_m: float
    max_z_m: float

    def __post_init__(self):
        cx, cy = _pair(self.center_xy, 'geofence centre')
        if (not _finite(self.radius_m, self.min_z_m, self.max_z_m) or self.radius_m <= 0 or
                not self.min_z_m < self.max_z_m):
            raise ValueError('geofence needs a positive radius and min_z < max_z')
        object.__setattr__(self, 'center_xy', (cx, cy))

    def violations(self, position_xyz):
        """Names of the limits the position is outside; empty when inside."""
        try:
            x, y, z = (float(v) for v in position_xyz)
        except (TypeError, ValueError) as exc:
            raise ValueError('position must be a finite 3-D vector') from exc
        if not _finite(x, y, z):
            raise ValueError('position must be a finite 3-D vector')
        found = []
        if math.hypot(x-self.center_xy[0], y-self.center_xy[1]) > self.radius_m:
            found.append('radius')
        if z < self.min_z_m:
            found.append('floor')
        if z > self.max_z_m:
            found.append('ceiling')
        return tuple(found)

    def limited_velocity(self, position_xyz, velocity_xyz, *, horizon_s=1.):
        """Cap outward velocity so the fence is not crossed within ``horizon_s``.

        Returns ``(velocity_xyz, limited)``. Inward motion is never changed, so
        a vehicle already outside can always be brought back.
        """
        x, y, z = (float(v) for v in position_xyz)
        vx, vy, vz = (float(v) for v in velocity_xyz)
        if not _finite(x, y, z, vx, vy, vz, horizon_s) or horizon_s <= 0:
            raise ValueError('position, velocity and horizon must be finite')
        limited = False
        rx, ry = x-self.center_xy[0], y-self.center_xy[1]
        distance = math.hypot(rx, ry)
        if distance > 1e-6:
            nx, ny = rx/distance, ry/distance
            outward = vx*nx + vy*ny
            ceiling = max(0., (self.radius_m-distance)/horizon_s)
            if outward > ceiling:
                vx, vy = vx-(outward-ceiling)*nx, vy-(outward-ceiling)*ny
                limited = True
        upper = max(0., (self.max_z_m-z)/horizon_s)
        lower = min(0., (self.min_z_m-z)/horizon_s)
        if vz > upper:
            vz, limited = upper, True
        if vz < lower:
            vz, limited = lower, True
        return (vx, vy, vz), limited
