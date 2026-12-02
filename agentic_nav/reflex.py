"""The reflex: what the vehicle does by itself while the mission stands still.

The model takes seconds to answer, an operator longer. The control loop never waited for either, but all it did
meanwhile was hold a point: the gate refuses moves, it does not propose any. So something that drifted toward a
hovering vehicle met a vehicle that stayed where it was. This layer sits between the mission and the gate, on the
same map, at every control tick:

    IDLE    the mission's setpoint passes through untouched
    DODGE   the free space around the vehicle shrank: fly to a nearby point with more of it
    AWAY    safe where it is, the point the mission holds is still taken: wait there
    RETURN  that point is free again: fly back to it along the straight line (it dodged along straight lines of
            at most reflex.max_excursion_m), when that line keeps clear and the map has seen it free; else wait
            (AWAY) until it does. There is no route planner in this stack any more (30 November 2026).

It acts only while the mission's setpoint stands still (a hold, a turn in place: thinking, looking, waiting for
approval, the end of a mission). The moment the mission moves its setpoint, the mission flies again (through
SUPER, which plans around what its own map shows) and the gate checks every step, as before.

It never decides that a setpoint is safe: every setpoint it proposes goes through the gate (safety.py) like the
mission's. It only chooses points the gate can accept: never closer to anything than the vehicle is now, only
through space the map has seen, inside the fence, and within reflex.max_excursion_m of the held point. People are
not in the map (stack.py, _unmark_people), so they are taken from the tracker and backed away from at the gate's
keep-out distance.
"""
from __future__ import annotations

import math

import numpy as np

from .planner import Costmap, Setpoint, segment_clearance
from .safety import segment_distance

N_DIRECTIONS = 24


class Reflex:
    def __init__(self, cfg, on_event=None):
        self.cfg, self.r = cfg, cfg.reflex
        self.on_event = on_event
        # a person at the gate's keep-out distance counts like an obstacle at hard_m: both are "move now"
        self.person_offset = cfg.safety.person_keepout_m - self.r.hard_m
        self.n_dodges = 0
        self._reset()

    def _reset(self):
        self.state = "IDLE"
        self.anchor = None            # the point the mission holds (where the vehicle goes back to)
        self.target = None            # DODGE: where it is flying to
        self.target_t = 0.0
        self.wait_xy = None           # AWAY: where it waits
        self.free_since = None        # since when the anchor has been free
        self.level = None             # the free space under which it moves
        self.c_ref = None             # the most free space seen at this hold point
        self.why = ""
        self._last_sp = None
        self._still_since = None
        self.clearance = None

    @property
    def active(self) -> bool:
        return self.state != "IDLE"

    def on_held(self, pose_xy):
        """The gate held a reflex setpoint: choose again from where the vehicle is."""
        self.target = None

    # ------------------------------------------------------------------ free space
    def _free(self, cm: Costmap, xy, people) -> float:
        """Free space at a point: the distance to the nearest mapped obstacle, or to the nearest person counted
        from the keep-out (whichever is less). -inf outside the map."""
        snap = cm.snap
        ij = snap.world_to_cell(np.asarray(xy, float)[:2])
        if not snap.inside(ij):
            return -math.inf
        c = float(cm.dist_m[ij[0], ij[1]])
        for q in people:
            c = min(c, float(np.linalg.norm(np.asarray(xy, float)[:2] - q)) - self.person_offset)
        return c

    def _seen(self, cm: Costmap, a, b) -> bool:
        """Has the map observed every cell on the straight line a -> b, and found it free?"""
        snap = cm.snap
        n = max(2, int(np.linalg.norm(b - a) / (snap.resolution / 2)) + 1)
        ij = snap.world_to_cell(a + (b - a) * np.linspace(0, 1, n)[:, None])
        ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < cm.unknown.shape[0]) & (ij[:, 1] < cm.unknown.shape[1])
        if not bool(ok.all()) or bool(cm.unknown[ij[:, 0], ij[:, 1]].any()):
            return False
        # nor through cells that lean occupied without being confirmed (the trail of what moved, forgotten cells)
        return cm.suspect is None or not bool(cm.suspect[ij[:, 0], ij[:, 1]].any())

    def _line_ok(self, cm, p, q, here_map, people, d_people) -> bool:
        """Would the gate accept the straight step p -> q? Never closer to an obstacle than now along the whole
        line, never closer to a person who is within the gate's person zone."""
        if segment_clearance(cm, p, q) < here_map - 1e-6:
            return False
        zone = self.cfg.safety.person_zone_m
        return all(dn >= zone or segment_distance(pq, p, q) >= dn - 0.04 for pq, dn in zip(people, d_people))

    def _pick(self, cm, p, c_here, people, home_xy, fence_radius_m):
        """A nearby point with more free space than here, reachable by a straight line the gate accepts."""
        r = self.r
        here_map = segment_clearance(cm, p, p)
        d_people = [float(np.linalg.norm(p - q)) for q in people]
        enough = self.level + r.release_m + 0.3            # beyond this, more free space is not worth going farther
        best, best_score = None, -math.inf
        for k in range(N_DIRECTIONS):
            a = 2 * math.pi * k / N_DIRECTIONS
            u = np.array([math.cos(a), math.sin(a)])
            for dist in (r.step_m, 0.5 * r.step_m):
                q = p + u * dist
                if np.linalg.norm(q - self.anchor) > r.max_excursion_m:
                    continue
                if home_xy is not None and fence_radius_m is not None \
                        and np.linalg.norm(q - np.asarray(home_xy, float)[:2]) > fence_radius_m - 0.05:
                    continue
                c_q = self._free(cm, q, people)
                if c_q <= c_here + 0.05 or not self._seen(cm, p, q):
                    continue
                # with the stopping distance the gate adds, if that still fits; else the bare step (the gate then
                # holds it only while the vehicle is fast)
                braked = self._line_ok(cm, p, q + u * r.brake_m, here_map, people, d_people)
                if not braked and not self._line_ok(cm, p, q, here_map, people, d_people):
                    continue
                score = min(c_q, enough) + (0.1 if braked else 0.0) - 0.1 * float(np.linalg.norm(q - self.anchor))
                if score > best_score:
                    best, best_score = q, score
        return best

    # ------------------------------------------------------------------ the tick
    def _say(self, msg: str):
        self.why = msg
        if self.on_event is not None:
            try:
                self.on_event(msg)
            except Exception:
                pass

    def _to(self, state: str, msg: str):
        if state != self.state:
            self.state = state
            self._say(msg)
        else:
            self.why = msg

    def apply(self, sp: Setpoint | None, pose, cm: Costmap | None, now: float, dt: float, people_xy=(),
              home_xy=None, fence_radius_m=None) -> Setpoint | None:
        """The setpoint to hand to the gate this tick: the mission's, or the reflex's own."""
        r = self.r
        if not r.enabled or sp is None or pose is None or cm is None:
            if self.active:
                self._say("reflex off: no map or pose")
            self._reset()
            return sp
        p = np.asarray(pose.t, float)[:2]
        sp_xy = np.asarray(sp.xyz, float)[:2]
        people = [np.asarray(q, float)[:2] for q in people_xy]
        if self._last_sp is None or float(np.linalg.norm(sp_xy - self._last_sp)) > 0.02:
            # the mission moved its setpoint: it flies (also out of a dodge: its planner sees the same map)
            if self.active:
                self._say("the mission moves again: the reflex lets go")
            self._reset()
            self._last_sp, self._still_since = sp_xy.copy(), now
            return sp
        if now - self._still_since < r.still_s:
            return sp
        c_here = self._free(cm, p, people)
        self.clearance = c_here
        alt, yaw = float(sp.xyz[2]), float(sp.yaw)

        if self.state == "IDLE":
            near = float(np.linalg.norm(p - sp_xy)) < 0.5
            if near and math.isfinite(c_here):
                self.c_ref = c_here if self.c_ref is None else max(self.c_ref, c_here)
            if self.c_ref is None:
                return sp
            self.level = max(r.hard_m, min(r.clear_m, self.c_ref - r.drop_m))
            if c_here >= self.level:
                return sp
            self.anchor = sp_xy.copy()
            self.n_dodges += 1
            self._to("DODGE", f"something is {max(c_here, 0.0):.2f} m away and was {self.c_ref:.2f} m away: moving "
                              "out of its way")

        threatened = c_here < self.level + (r.release_m if self.state == "DODGE" else 0.0)
        if threatened:
            if self.state != "DODGE":
                self._to("DODGE", f"it came closer again ({max(c_here, 0.0):.2f} m): moving out of its way")
            self.free_since, self.wait_xy = None, None
            keep = (self.target is not None and now - self.target_t < r.repick_s
                    and float(np.linalg.norm(self.target - p)) > 0.15
                    and self._free(cm, self.target, people) > c_here + 0.05)
            if not keep:
                self.target, self.target_t = self._pick(cm, p, c_here, people, home_xy, fence_radius_m), now
            if self.target is None:
                self.why = (f"something is {max(c_here, 0.0):.2f} m away, and there is no free way out that the map "
                            "has seen: holding")
                return Setpoint(np.array([p[0], p[1], alt]), yaw, "HOLD", "reflex: " + self.why)
            self.why = f"dodging: {max(c_here, 0.0):.2f} m of free space here"
            return Setpoint(np.array([self.target[0], self.target[1], alt]), yaw, "FOLLOW", "reflex: " + self.why)

        # safe where it is: back to the held point once that has been free for a while
        self.target = None
        c_anchor = self._free(cm, self.anchor, people)
        if c_anchor >= self.level + r.release_m:
            self.free_since = now if self.free_since is None else self.free_since
        else:
            self.free_since = None
        if float(np.linalg.norm(p - self.anchor)) < max(self.cfg.flight.arrive_tol_m, 0.15):
            if self.free_since is not None:
                self._say("back at the point the mission holds")
                self._reset()
                self._last_sp, self._still_since = sp_xy.copy(), now
                self.c_ref = c_here
                return sp
        if self.free_since is not None and now - self.free_since >= r.return_after_s:
            back = self.anchor - p
            dist = float(np.linalg.norm(back))
            need = min(self.cfg.safety.min_clearance_m, segment_clearance(cm, p, p))
            if self._seen(cm, p, self.anchor) and segment_clearance(cm, p, self.anchor) >= need - 1e-6:
                if self.state != "RETURN":
                    self._to("RETURN", "it has gone: flying back to the point the mission holds")
                # a step of at most the flight speed's worth per tick, never farther than step_m ahead
                step = min(dist, r.step_m, self.cfg.flight.max_speed_m_s * max(dt, 0.0) + 0.5)
                q = p + back / max(dist, 1e-9) * step
                return Setpoint(np.array([q[0], q[1], alt]), yaw, "FOLLOW", "reflex: returning to the held point",
                                remaining_m=dist)
            self.why = "the held point is free, but the straight way back is not (yet) clear"
        if self.state != "AWAY" or self.wait_xy is None:
            self.wait_xy = p.copy()
            self._to("AWAY", "clear of it: waiting here until the point the mission holds is free again")
        return Setpoint(np.array([self.wait_xy[0], self.wait_xy[1], alt]), yaw, "HOLD", "reflex: " + self.why)

    def info(self) -> dict:
        r3 = lambda v: None if v is None or not math.isfinite(v) else round(float(v), 2)      # noqa: E731
        return {"enabled": bool(self.r.enabled), "state": self.state, "why": self.why, "dodges": self.n_dodges,
                "free_m": r3(self.clearance), "trigger_m": r3(self.level),
                "anchor": None if self.anchor is None else np.round(self.anchor, 2).tolist(),
                "target": None if self.target is None else np.round(self.target, 2).tolist()}
