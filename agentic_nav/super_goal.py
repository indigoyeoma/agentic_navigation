"""planner.backend super: one goal flown by Track Fly's SUPER (3-D voxel map, A*, smooth trajectory).

The agent (or the operator, goto_point) decides WHERE; SUPER decides HOW, in three dimensions; this stack's gate
still decides whether each step may be sent.

    mission goal (x, y, z) --/track_fly/goal, repeated at heartbeat_hz--> Track Fly super_follow (goal_source
    both or external) --> SUPER --> Track Fly's proposal (/track_fly/shadow/status, cmd_vel: a 3-D velocity and a
    yaw rate, every limit of Track Fly applied) --> this module: a position setpoint the proposed velocity leads
    the vehicle by (carrot_s, all three axes) --> reflex --> gate (this stack's own map) --> link

Height, end to end. The goal carries z: for now the mission altitude (the agent's move names a pixel whose 3-D
point is known, resolve_move's target_w; passing that height instead is the step left for 3-D goals). Track
Fly clamps it into its altitude band and SUPER plans the LiDAR's path anywhere inside that band (over or under
what is in the way). The proposal's vertical velocity reaches the setpoint here: its z is the vehicle's own
height plus vz * carrot_s, never the mission altitude, so the vehicle follows the height SUPER checked. The gate
clamps every setpoint's z into this stack's band (geofence.min_alt_m..max_alt_m). Both must agree, or the gate
would cut a climb SUPER relies on: the goal is held (and the move fails) when Track Fly's band is not inside
this stack's; start_agentic_nav.sh gives Track Fly this stack's band (min_altitude_m, max_altitude_m).

Nothing waits here: Track Fly holds by itself 2 s after the last repetition of the goal, so a stack that stops
or hangs cannot leave the vehicle flying toward it; a finished or abandoned goal is cancelled at once.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from .geometry import wrap_pi
from .planner import Plan, Setpoint

FLYING = ("GOTO", "AT_GOAL")


@dataclass
class SuperStep:
    setpoint: Setpoint
    outcome: str            # flying | holding | arrived | blocked | failed
    reason: str
    plan: Plan | None = None


class SuperGoalFlier:
    """One goal at a time. spine: agentic_nav.spine.Spine (send_goal, cancel_goal, follower)."""

    def __init__(self, spine, cfg, prefix: str):
        if spine is None:
            raise ValueError("planner.backend super needs Track Fly (--link spine): SUPER runs in its ROS nodes")
        self.spine, self.cfg, self.s = spine, cfg, cfg.super
        self.prefix = prefix
        self.n = 0
        self.goal_id = None
        self.xyz = None
        self.yaw = None
        self.started = self.last_sent = 0.0
        self.accepted = False
        self.hold_since = None
        self.last_state = None
        self.stats = {"goals": 0, "cancels": 0, "proposal_gaps": 0, "moving_s": 0.0, "holding_s": 0.0}

    @property
    def active(self) -> bool:
        return self.goal_id is not None

    def start(self, xyz, yaw: float | None = None):
        """Fly to xyz (world, the vehicle's position). A new goal replaces the one before (Track Fly takes the
        newest message)."""
        self.n += 1
        self.goal_id = f"{self.prefix}-{self.n}"
        self.xyz = np.asarray(xyz, float).copy()
        self.yaw = yaw
        self.started = time.time()
        self.accepted, self.hold_since, self.last_state = False, None, None
        self.stats["goals"] += 1
        self._send(self.started)

    def cancel(self):
        if self.goal_id is not None:
            self.spine.cancel_goal(self.goal_id)
            self.stats["cancels"] += 1
        self.goal_id = None

    def reframe(self, fn):
        """The pose frame jumped: Track Fly dropped the goal (it was in the old frame); send it again, moved."""
        if self.goal_id is None:
            return
        xyz = np.asarray(fn(self.xyz), float)
        self.start(xyz if xyz.shape == (3,) else np.array([xyz[0], xyz[1], self.xyz[2]]), self.yaw)

    def _send(self, now):
        self.spine.send_goal(self.goal_id, self.xyz, self.yaw)
        self.last_sent = now

    def _hold(self, p, z, reason) -> Setpoint:
        return Setpoint(np.array([p.t[0], p.t[1], z]), float(p.yaw), "HOLD", reason)

    def band_problem(self, prop) -> str | None:
        """Why Track Fly's altitude band does not fit this stack's (the gate would clamp what SUPER planned)."""
        gf, mine = prop.geofence, self.cfg.geofence
        if not isinstance(gf, dict) or gf.get("min_z_m") is None or gf.get("max_z_m") is None:
            return "Track Fly has no geofence yet (no healthy vehicle pose)"
        lo, hi = float(gf["min_z_m"]), float(gf["max_z_m"])
        if lo < mine.min_alt_m - 1e-6 or hi > mine.max_alt_m + 1e-6:
            return (f"Track Fly's altitude band {lo:.2f}..{hi:.2f} m is not inside this stack's {mine.min_alt_m:.2f}.."
                    f"{mine.max_alt_m:.2f} m: SUPER could plan heights the gate would cut. Start Track Fly with "
                    f"min_altitude_m:={mine.min_alt_m} max_altitude_m:={mine.max_alt_m} (start_agentic_nav.sh does)")
        return None

    def step(self, inp, parked: bool, alt: float, dt: float = 0.1) -> SuperStep:
        """This tick's setpoint for the goal. alt: the height a parked vehicle (bench) is taken to fly at."""
        now, p, s = time.time(), inp.pose, self.s
        if self.goal_id is None:
            raise RuntimeError("no goal: start() first")
        if now - self.last_sent >= 1.0 / s.heartbeat_hz:
            self._send(now)
        z_here = alt if parked else float(p.t[2])
        offset = self.xyz - np.asarray(p.t, float)
        horizontal = float(np.linalg.norm(offset[:2]))
        if horizontal <= s.arrive_tol_m and (parked or abs(float(offset[2])) <= s.arrive_tol_m):
            return SuperStep(self._hold(p, z_here, "arrived"), "arrived", f"arrived {horizontal:.2f} m from the goal")
        prop = self.spine.follower(p.yaw, s.proposal_timeout_s)
        why, fail = None, False
        if prop is None:
            why = "no fresh proposal from Track Fly's SUPER follower"
            self.stats["proposal_gaps"] += 1
        elif prop.goal_source != "external":
            why = (f"Track Fly's follower flies to the {prop.goal_source}'s goal, not this one: start Track Fly with "
                   "goal_source:=both (start_agentic_nav.sh with the super backend does)")
        else:
            ext = prop.external_goal or {}
            taken = (ext.get("goal") or {}).get("id")
            band = self.band_problem(prop)
            if band is not None:
                why, fail = band, "not inside" in band     # no fence yet: wait; a band that does not fit: fail
            elif taken != self.goal_id:
                why = "Track Fly has not taken the goal yet" + (f" ({ext.get('note')})" if ext.get("note") else "")
        plan = None
        if prop is not None and prop.path_xyz and why is None:
            wp = np.asarray([q[:2] for q in prop.path_xyz], float)
            plan = Plan(True, "SUPER's trajectory (Track Fly)", now, p.t[:2].copy(), self.xyz[:2].copy(), wp,
                        length_m=float(np.sum(np.linalg.norm(np.diff(wp, axis=0), axis=1))) if len(wp) > 1 else 0.0)
        if why is None:
            self.accepted = True
            if prop.state != self.last_state:
                self.last_state = prop.state
            v = np.asarray(prop.velocity_w, float)
            if prop.state in FLYING and (float(np.linalg.norm(v[:2])) > 0.02 or abs(float(v[2])) > 0.02):
                self.hold_since = None
                self.stats["moving_s"] += dt
                lead = v * s.carrot_s
                # 3-D: the height SUPER planned reaches the setpoint (on the bench nothing flies: the mission height)
                z = alt if parked else float(p.t[2] + lead[2])
                yaw = wrap_pi(p.yaw + prop.yaw_rate * s.yaw_lead_s)
                sp = Setpoint(np.array([p.t[0] + lead[0], p.t[1] + lead[1], z]), yaw, "FOLLOW",
                              f"SUPER {prop.state}: {prop.reason}", horizontal)
                return SuperStep(sp, "flying", prop.reason, plan)
            why = f"{prop.state}: {prop.reason}"
            yaw_rate = prop.yaw_rate
        else:
            yaw_rate = 0.0
        # holding: where the vehicle is (its own height: a hold must not flatten a climb SUPER began)
        self.hold_since = self.hold_since or now
        self.stats["holding_s"] += dt
        sp = self._hold(p, z_here, why)
        sp.yaw = wrap_pi(p.yaw + yaw_rate * s.yaw_lead_s)
        if fail:
            return SuperStep(sp, "failed", why, plan)
        if not self.accepted and now - self.started > s.accept_s:
            return SuperStep(sp, "failed", f"Track Fly did not take the goal within {s.accept_s:.0f} s: {why}", plan)
        if now - self.hold_since > s.blocked_s:
            return SuperStep(sp, "blocked", f"held for {now - self.hold_since:.0f} s: {why}", plan)
        return SuperStep(sp, "holding", why, plan)

    def info(self) -> dict:
        return {"goal_id": self.goal_id, "xyz": None if self.xyz is None else [round(float(v), 2) for v in self.xyz],
                "accepted": self.accepted, "holding_s": None if self.hold_since is None
                else round(time.time() - self.hold_since, 1),
                "stats": {k: (round(v, 1) if isinstance(v, float) else v) for k, v in self.stats.items()}}
