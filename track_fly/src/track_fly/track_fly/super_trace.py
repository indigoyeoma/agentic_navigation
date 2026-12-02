"""Read-only validation of SUPER ROS 2 PositionCommand observations.

This is a diagnostic parser, not a command bridge or a trajectory checker.
Source semantics verified against SUPER revision 2ad3419c127a617c6d7df6925e81a14175a9c096.
"""
from dataclasses import dataclass
import math

from .types import finite_vector, valid_ns


@dataclass(frozen=True)
class SuperCommandSample:
    stamp_ns: int
    frame: str
    position: tuple[float, float, float]
    velocity: tuple[float, float, float]
    acceleration: tuple[float, float, float]
    jerk: tuple[float, float, float]
    yaw: float
    yaw_rate: float
    backup: bool
    trajectory_id: int = 0


class SuperTraceValidator:
    """Reject stale, replayed, malformed, non-world or unrecognized samples.

    Samples can be inspected or logged only. Acceptance does not check the
    committed trajectory, map, localization, target, ownership, or PX4 mode.
    SUPER's current ROS 2 publisher uses flag 1 for nominal and 2 for backup,
    even though its message declares a constant named EMER with value 2.
    """
    def __init__(self, max_age_ns=200_000_000):
        if type(max_age_ns) is not int or not 0 < max_age_ns <= 1_000_000_000:
            raise ValueError('invalid maximum source age')
        self.max_age_ns = max_age_ns
        self._last_clock = 0
        self._last_stamp = 0
        self._clock_fault = False

    def observe(self, msg, *, now_ns):
        if self._clock_fault or not valid_ns(now_ns) or now_ns < self._last_clock:
            self._clock_fault = True
            raise ValueError('invalid or reversed clock; create a new trace validator after reset')
        self._last_clock = now_ns
        try:
            sec, nsec = msg.header.stamp.sec, msg.header.stamp.nanosec
            if type(sec) is not int or type(nsec) is not int or not 0 <= nsec < 1_000_000_000:
                raise ValueError('malformed source timestamp')
            stamp_ns = sec * 1_000_000_000 + nsec
            if not valid_ns(stamp_ns):
                raise ValueError('invalid SUPER source timestamp')
            if stamp_ns > now_ns:
                raise ValueError('future SUPER sample')
            if now_ns - stamp_ns > self.max_age_ns:
                raise ValueError('stale SUPER sample')
            if stamp_ns <= self._last_stamp:
                raise ValueError('replayed SUPER sample')
            if msg.header.frame_id != 'world':
                raise ValueError('non-world SUPER frame')
            if type(msg.trajectory_flag) is not int or msg.trajectory_flag not in (1, 2):
                raise ValueError('unsupported SUPER trajectory flag')
            vectors = tuple((v.x, v.y, v.z) for v in
                            (msg.position, msg.velocity, msg.acceleration, msg.jerk))
            if any(not finite_vector(v) for v in vectors) or any(
                type(v) not in (int, float) or not math.isfinite(v) for v in (msg.yaw, msg.yaw_dot)
            ):
                raise ValueError('nonfinite SUPER command sample')
            generation = getattr(msg, 'trajectory_id', 0)
            if type(generation) is not int or not 0 <= generation < 2**32:
                raise ValueError('invalid SUPER trajectory generation')
            sample = SuperCommandSample(stamp_ns, 'world', *vectors,
                                        float(msg.yaw), float(msg.yaw_dot), msg.trajectory_flag == 2, generation)
        except AttributeError as exc:
            raise ValueError('missing SUPER PositionCommand fields') from exc
        self._last_stamp = stamp_ns
        return sample
