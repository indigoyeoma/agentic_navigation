"""The gate: the last check before any setpoint leaves the Jetson, and the only way out.

It is independent of what asked for the setpoint: a goal Molmo2 pointed at, a route the agent's
move_to tool planned, the follower's next step after a person. Whatever they ask, the output

* is held at the current position when the data it relies on is stale (pose, camera, map) or the pose
  source says it cannot be trusted (an estimator reset, a LiDAR odometry with nothing to hold on to);
* never passes closer to a mapped obstacle than the clearance, counting the distance the vehicle needs to
  stop from its present speed as part of the way it goes (the step is checked as if it went on that much
  farther in the same direction: an obstacle ahead needs room to brake, one beside the path does not);
* never moves closer to a person than the keep-out distance, counted the same way, and within the person zone
  (4 m) never moves closer to a person at all: someone walking toward the vehicle closes the distance by
  themselves, and the follower must not help (simulated: 0.7 m/s toward a person walking at the vehicle);
* never steps more than a leash length from the vehicle;
* stays inside the geofence, which is anchored once (where the stack first knew its position) and moves
  only with the pose frame itself (an estimator reset) or when the operator re-anchors it.

Every setpoint that would move the vehicle is checked, whatever the mission labelled it: the check
looks at where the setpoint is, not at what it is called. (An earlier version checked only setpoints
labelled FOLLOW; a "turn first" setpoint a metre ahead passed 0.40 m from a newly mapped wall.)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .planner import Costmap, Setpoint, segment_clearance


@dataclass
class SafetyResult:
    setpoint: Setpoint | None
    held: bool
    reasons: list = field(default_factory=list)
    clearance_m: float | None = None     # of the step, lengthened by the stopping distance
    need_m: float | None = None          # the clearance that was required
    braking_m: float = 0.0               # how far the step was lengthened (stopping distance at the present speed)


def stopping_distance(speed_m_s: float, latency_s: float, max_decel_m_s2: float) -> float:
    """Distance covered before the vehicle stands still: what it flies during the reaction time, then the
    braking parabola."""
    v = max(0.0, float(speed_m_s))
    return v * latency_s + v * v / (2.0 * max_decel_m_s2)


def segment_distance(q, a, b) -> float:
    """Distance from point q to the segment a-b (horizontal)."""
    q, a, b = (np.asarray(v, float)[:2] for v in (q, a, b))
    ab = b - a
    n2 = float(ab @ ab)
    t = 0.0 if n2 < 1e-12 else float(np.clip((q - a) @ ab / n2, 0.0, 1.0))
    return float(np.linalg.norm(q - (a + t * ab)))


def coast_speed(free_m: float, coast_s: float, max_decel_m_s2: float) -> float:
    """The highest speed v from which coasting for coast_s and then braking at max_decel covers at most free_m:
    v * coast_s + v^2 / (2 a) <= free_m."""
    free = max(0.0, float(free_m))
    a, t = float(max_decel_m_s2), max(0.0, float(coast_s))
    return a * (-t + math.sqrt(t * t + 2.0 * free / a))


def coast_free_distance(cm: Costmap | None, p_xy, u_xy, need_m: float, people_xy=(), keepout_m: float = 0.0,
                        max_m: float = 10.0, tol_m: float = 0.02) -> float:
    """How far the vehicle can go from p in direction u (horizontal, unit) before the straight line would pass
    closer than need_m to a mapped obstacle (or closer than it is now, if it is already nearer) or closer than
    keepout_m to a person (or closer than it is now). Up to max_m."""
    p = np.asarray(p_xy, float)[:2]
    u = np.asarray(u_xy, float)[:2]
    n = float(np.linalg.norm(u))
    if n < 1e-9:
        return max_m
    u = u / n
    thr = None
    if cm is not None:
        thr = min(need_m, segment_clearance(cm, p, p)) - 1e-6
    people = [(np.asarray(q, float)[:2], float(np.linalg.norm(p - np.asarray(q, float)[:2]))) for q in people_xy]

    def ok(length):
        e = p + u * length
        if thr is not None and segment_clearance(cm, p, e) < thr:
            return False
        return all(segment_distance(q, p, e) >= min(keepout_m, dn) - 1e-6 for q, dn in people)

    if ok(max_m):
        return float(max_m)
    lo, hi = 0.0, float(max_m)
    while hi - lo > tol_m:
        mid = 0.5 * (lo + hi)
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return lo


class SafetyFilter:
    def __init__(self, cfg):
        self.cfg = cfg
        self.home_xy = np.zeros(2)
        self.anchored = False
        self.last_sent: Setpoint | None = None
        self.n_held = 0

    # ------------------------------------------------------------------ the geofence's anchor
    def set_home(self, xy, force: bool = False) -> bool:
        """Anchor the geofence. Only the first call does (or one with force: the operator's "home here", a
        simulator reset); a mission starting somewhere else does not hand out a fresh radius."""
        if self.anchored and not force:
            return False
        self.home_xy = np.asarray(xy, float)[:2].copy()
        self.anchored = True
        return True

    def reframe_home(self, fn):
        """The pose frame jumped (an estimator reset): carry the anchor into the new frame with fn(xy) -> xy."""
        if self.anchored:
            self.home_xy = np.asarray(fn(self.home_xy), float)[:2].copy()
        self.last_sent = None

    # ------------------------------------------------------------------ the check
    def apply(self, sp: Setpoint | None, pose, pose_age: float, frame_age: float, cm: Costmap | None,
              map_age: float, airborne: bool, pose_ok: tuple = (True, ""), speed_m_s: float = 0.0,
              people_xy=()) -> SafetyResult:
        c, s, gf = self.cfg, self.cfg.safety, self.cfg.geofence
        if sp is None:
            return SafetyResult(None, False, ["no setpoint"])
        reasons = []
        out = Setpoint(np.asarray(sp.xyz, float).copy(), float(sp.yaw), sp.mode, sp.reason, sp.remaining_m)
        if not np.isfinite(out.xyz).all() or not math.isfinite(out.yaw):
            # a non-finite setpoint is a bug upstream; it must never reach a link
            self.n_held += 1
            return SafetyResult(self.last_sent, True, ["setpoint is not finite"])
        if pose is None or pose_age > s.pose_timeout_s or not pose_ok[0]:
            # cannot know where we are: repeat the last setpoint (absolute), never a new one
            reasons.append(f"pose stale ({pose_age:.2f} s)" if (pose is None or pose_age > s.pose_timeout_s)
                           else f"pose not usable: {pose_ok[1]}")
            self.n_held += 1
            return SafetyResult(self.last_sent, True, reasons)
        p = np.asarray(pose.t, float)
        # The clamps come first, so the checks below judge the setpoint that would be sent. (They came last until
        # 20 November: from 14 m out, a hold became an unchecked 2 m step to the fence edge, past the leash.)
        clamps = []
        r_vec = out.xyz[:2] - self.home_xy                       # geofence: horizontal circle around the anchor
        r = float(np.linalg.norm(r_vec))
        if r > gf.radius_m:
            out.xyz[:2] = self.home_xy + r_vec * (gf.radius_m / r)
            clamps.append("geofence radius clamp")
        leash = c.flight.lookahead_m + 0.5                       # leash: never more than this from the drone
        d = out.xyz[:2] - p[:2]
        n = float(np.linalg.norm(d))
        if n > leash:
            out.xyz[:2] = p[:2] + d * (leash / n)
            clamps.append("leash clamp")
        if airborne:                                             # geofence: altitude band
            z = float(np.clip(out.xyz[2], gf.min_alt_m, gf.max_alt_m))
            if z != out.xyz[2]:
                clamps.append("geofence altitude clamp")
                out.xyz[2] = z
        brake = Setpoint(np.array([p[0], p[1], out.xyz[2]]), out.yaw, "HOLD", "")
        # Does this setpoint move the vehicle? Decided by where it is, not by its label. A step within
        # still_radius_m (a hold that drifted, a turn in place) does not need a fresh camera and map; on stale data it
        # holds exactly where the vehicle is, so that step after small step cannot add up to an unchecked creep.
        # Every step that remains is checked against obstacles and people, however short.
        step = float(np.linalg.norm(out.xyz[:2] - p[:2]))
        stale = []
        if frame_age > s.camera_timeout_s:
            stale.append(f"camera stale ({frame_age:.2f} s)")
        if cm is None or map_age > s.map_timeout_s:
            stale.append(f"map stale ({map_age:.2f} s)")
        if stale and step <= s.still_radius_m:
            out.xyz[:2] = p[:2]
        elif stale:
            reasons += stale
        moving = float(np.linalg.norm(out.xyz[:2] - p[:2])) > 1e-9
        clearance = need = None
        braking = 0.0
        end = out.xyz[:2]
        if moving:
            # The vehicle does not stop at the setpoint: it needs the stopping distance beyond it. The step is
            # checked lengthened by that much in its own direction. (Adding the stopping distance to the clearance
            # instead, as a first version did, also demanded it from walls beside the path, which the planner
            # passes at 0.75-0.9 m: the vehicle stopped and started again at every doorway.)
            braking = stopping_distance(speed_m_s, s.latency_s, s.max_decel_m_s2)
            step = out.xyz[:2] - p[:2]
            end = out.xyz[:2] + step / float(np.linalg.norm(step)) * braking
        if cm is not None and moving:
            clearance = segment_clearance(cm, p[:2], end)
            here = segment_clearance(cm, p[:2], p[:2])
            need = s.min_clearance_m
            # moving away from something we are already close to is allowed (escape)
            if clearance < need and clearance < here - 1e-6:
                reasons.append(f"segment clearance {clearance:.2f} m < {need:.2f} m"
                               + (f" (the step and the {braking:.2f} m to stop from {speed_m_s:.1f} m/s)"
                                  if braking > 0.01 else ""))
        if moving:
            for q in people_xy:
                # the whole step counts, not its end: a setpoint beyond a person is a path through them
                d_sp = segment_distance(q, p[:2], end)
                d_now = float(np.linalg.norm(p[:2] - np.asarray(q, float)[:2]))
                if d_sp < s.person_keepout_m and d_sp < d_now - 1e-6:
                    reasons.append(f"would come within {d_sp:.1f} m of a person (keep-out {s.person_keepout_m:.1f} m)")
                    break
                if d_now < s.person_zone_m and d_sp < d_now - 0.05:
                    reasons.append(f"would move closer to a person {d_now:.1f} m away (no approach within "
                                   f"{s.person_zone_m:.1f} m)")
                    break
        braked = bool(reasons)
        if braked:
            # Held where the vehicle is, even outside the fence: a step back in that failed its checks is not sent.
            self.n_held += 1
            brake.reason = "; ".join(reasons)
            out = brake
        reasons += clamps
        self.last_sent = out
        return SafetyResult(out, braked, reasons, clearance, need, braking)
