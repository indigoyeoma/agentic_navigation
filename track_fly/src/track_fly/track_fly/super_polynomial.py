"""Read-only SUPER ROS 2 committed-trajectory parsing and evaluation.

Contract inspected at SUPER 2ad3419c127a617c6d7df6925e81a14175a9c096.
Coefficients use descending powers of physical *piece-local seconds*, not
normalized time. Source header time and each trajectory start time differ.
This module performs no occupancy, dynamical feasibility or flight approval.
"""
from bisect import bisect_left
from dataclasses import dataclass
import math

from .types import valid_ns


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


@dataclass(frozen=True)
class PiecewisePolynomial:
    """Immutable scalar curve with descending coefficients for each piece."""
    durations: tuple[float, ...]
    coefficients: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        durations = tuple(self.durations)
        coefficients = tuple(tuple(row) for row in self.coefficients)
        if (not 1 <= len(durations) <= 256 or len(coefficients) != len(durations) or
                any(not _finite(t) or t <= 0 for t in durations) or
                sum(durations) > 120. or
                any(len(row) != 8 or any(not _finite(c) for c in row) for row in coefficients)):
            raise ValueError('invalid bounded seventh-order polynomial')
        object.__setattr__(self, 'durations', durations)
        object.__setattr__(self, 'coefficients', coefficients)

    @property
    def duration(self):
        return sum(self.durations)

    def evaluate(self, elapsed_s, derivative=0):
        """Evaluate inside [0,total duration]; joins belong to the left piece.

        Unlike upstream's general utility this diagnostic does not extrapolate
        before the start or beyond the end of a committed trajectory.
        """
        if (not _finite(elapsed_s) or not 0 <= elapsed_s <= self.duration or
                type(derivative) is not int or not 0 <= derivative <= 3):
            raise ValueError('evaluation outside trajectory or unsupported derivative')
        ends, total = [], 0.
        for duration in self.durations:
            total += duration
            ends.append(total)
        index = min(bisect_left(ends, elapsed_s), len(ends)-1)
        local = elapsed_s - (ends[index-1] if index else 0.)
        # Eliminate a sub-ulp subtraction error at the final endpoint.
        local = min(self.durations[index], max(0., local))
        coefficients = self.coefficients[index]
        for _ in range(derivative):
            degree = len(coefficients)-1
            coefficients = tuple(c*(degree-i) for i, c in enumerate(coefficients[:-1]))
        value = 0.
        for coefficient in coefficients:
            value = value*local + coefficient
        if not math.isfinite(value):
            raise ValueError('polynomial evaluation overflow')
        return value


@dataclass(frozen=True)
class PolynomialState:
    position: tuple[float, float, float]
    velocity: tuple[float, float, float]
    acceleration: tuple[float, float, float]
    jerk: tuple[float, float, float]
    yaw: float | None
    yaw_rate: float | None


@dataclass(frozen=True)
class SuperPolynomialTrajectory:
    source_stamp_ns: int
    frame: str
    position_start_s: float
    position: tuple[PiecewisePolynomial, PiecewisePolynomial, PiecewisePolynomial]
    yaw_start_s: float | None = None
    yaw: PiecewisePolynomial | None = None

    def __post_init__(self):
        position = tuple(self.position)
        if (not valid_ns(self.source_stamp_ns) or self.frame != 'world' or
                not _finite(self.position_start_s) or self.position_start_s <= 0 or
                len(position) != 3 or any(not isinstance(c, PiecewisePolynomial) for c in position) or
                any(c.durations != position[0].durations for c in position) or
                (self.yaw is None) != (self.yaw_start_s is None) or
                (self.yaw is not None and (not isinstance(self.yaw, PiecewisePolynomial) or
                 not _finite(self.yaw_start_s) or self.yaw_start_s <= 0))):
            raise ValueError('invalid position/yaw polynomial trajectory')
        object.__setattr__(self, 'position', position)

    def evaluate_elapsed(self, position_elapsed_s, *, yaw_elapsed_s=None):
        """Evaluate position and optional yaw at their independent elapsed times.

        Explicit elapsed times avoid loss of precision subtracting epoch-second
        floats. Yaw's start/duration can differ from position's. Omit yaw_elapsed_s
        to evaluate position only; no implicit zero yaw is supplied.
        """
        states = [tuple(curve.evaluate(position_elapsed_s, order) for curve in self.position)
                  for order in range(4)]
        if yaw_elapsed_s is not None and self.yaw is None:
            raise ValueError('no yaw polynomial in this trajectory')
        yaw = None if yaw_elapsed_s is None else self.yaw.evaluate(yaw_elapsed_s)
        rate = None if yaw_elapsed_s is None else self.yaw.evaluate(yaw_elapsed_s, 1)
        return PolynomialState(*states, yaw, rate)

    def evaluate_wall_time(self, wall_time_s, *, include_yaw=True):
        """Evaluate on the producer's shared clock; epoch doubles lose precision.

        Header time is publication time, never the polynomial time origin.
        Availability of a wall-clock value does not establish clock alignment.
        """
        if not _finite(wall_time_s):
            raise ValueError('invalid evaluation wall time')
        yaw_elapsed = (wall_time_s-self.yaw_start_s
                       if include_yaw and self.yaw is not None else None)
        return self.evaluate_elapsed(wall_time_s-self.position_start_s,
                                     yaw_elapsed_s=yaw_elapsed)


def _curves(message, suffix, dimensions):
    count, order = getattr(message, f'piece_num_{suffix}'), getattr(message, f'order_{suffix}')
    if type(count) is not int or not 1 <= count <= 256 or type(order) is not int or order != 7:
        raise ValueError('expected bounded seventh-order trajectory')
    durations = tuple(getattr(message, f'time_{suffix}'))
    if len(durations) != count:
        raise ValueError('piece count and duration count differ')
    curves = []
    for dimension in dimensions:
        name = f'coef_{suffix}' + (f'_{dimension}' if dimension else '')
        values = tuple(getattr(message, name))
        if len(values) != count*8:
            raise ValueError('coefficient count differs from piece count and order')
        curves.append(PiecewisePolynomial(durations, tuple(values[i*8:(i+1)*8] for i in range(count))))
    return tuple(curves)


def parse_super_polynomial(message, *, now_ns, max_age_ns=200_000_000):
    """Snapshot a fresh pinned-SUPER position message, optionally with yaw.

    HEART_BEAT-only, emergency, yaw-command, unknown flags and other polynomial
    orders are rejected rather than interpreted as new motion. Upstream does
    not assign trajectory_id in this publisher, so it is not an identity or
    replay guard. This stateless parser does not supervise later replacement.
    """
    if not valid_ns(now_ns) or type(max_age_ns) is not int or not 0 < max_age_ns <= 1_000_000_000:
        raise ValueError('invalid parser clock or age bound')
    try:
        sec, nsec = message.header.stamp.sec, message.header.stamp.nanosec
        if type(sec) is not int or type(nsec) is not int or not 0 <= nsec < 1_000_000_000:
            raise ValueError('malformed source timestamp')
        stamp_ns = sec*1_000_000_000+nsec
        if (not valid_ns(stamp_ns) or not 0 <= now_ns-stamp_ns <= max_age_ns or
                message.header.frame_id != 'world'):
            raise ValueError('stale, future or non-world polynomial trajectory')
        if type(message.type) is not int or message.type not in (3, 7):
            raise ValueError('unsupported SUPER polynomial message flags')
        start = message.start_wt_pos
        if not _finite(start) or not 0 < start <= (2**63-1)/1e9:
            raise ValueError('invalid position trajectory start time')
        position = _curves(message, 'pos', ('x', 'y', 'z'))
        yaw, yaw_start = None, None
        if message.type & 4:
            yaw_start = message.start_wt_yaw
            if not _finite(yaw_start) or not 0 < yaw_start <= (2**63-1)/1e9:
                raise ValueError('invalid yaw trajectory start time')
            yaw = _curves(message, 'yaw', ('',))[0]
        elif (message.piece_num_yaw != 0 or len(message.coef_yaw) or len(message.time_yaw)):
            raise ValueError('yaw arrays without yaw trajectory flag')
        return SuperPolynomialTrajectory(stamp_ns, 'world', float(start), position,
                                         None if yaw_start is None else float(yaw_start), yaw)
    except (AttributeError, TypeError, OverflowError) as exc:
        raise ValueError('malformed SUPER PolynomialTrajectory message') from exc
