"""Mission logic: a small state machine that asks Molmo2 *what/where* and lets the classical
layers decide *how*.

goto_object  "fly to <target> and hover standoff_m in front of it"
    [TAKEOFF] -> SEARCH (turn in steps, ask Molmo2 at each heading)
              -> CONFIRM (consistent sightings in 3D before a goal is accepted)
              -> [WAIT_APPROVAL] (operator approves the goal in the console)
              -> APPROACH (SUPER, in Track Fly, flies to the hover point; Molmo2 re-checks the target every
                 verify_period_s; a YOLO track, when the target is a detectable object, refreshes the
                 goal at camera rate between re-checks; an unconfirmed goal expires after goal_ttl_s)
              -> HOLD -> [RETURN -> LAND] -> DONE
    A target seen beyond depth range (only a direction is known) is confirmed the same way by its
    bearing; APPROACH then advances along the bearing in steps (each capped by the geofence and by the
    ground-range bound), re-checking on the way, until the target has depth and becomes a 3D goal.
goto_point   fly to a point given relative to home (tests the classical stack without the VLM)
survey       turn in steps and ask Molmo2 a question at each heading (scene notes in the log)

Every way to a place (APPROACH, RETURN, the agent's moves) is planned and flown by SUPER in Track Fly (3-D voxel
map, A*, trajectory; agentic_nav/super_goal.py): the mission names the goal (x, y, the mission altitude), Track
Fly proposes the motion, and every setpoint goes through this stack's reflex, gate and link. There is no route
planner in this stack any more (30 November 2026); its map still chooses hover points and the gate's checks.
Flying missions therefore need Track Fly (--link spine, start_agentic_nav.sh); survey does not.

TAKEOFF/LAND only happen on links that may take off (simulators). With MAVROS the pilot takes off,
switches to GUIDED and can take over at any time."""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .geometry import wrap_pi
from .planner import HoldTurn, Plan, Setpoint, approach_goal, object_edge_point
from .vlm import Sighting


@dataclass
class MissionSpec:
    type: str = "goto_object"          # goto_object | goto_point | survey | follow_person | instruction | pilot
    target: str = ""                   # object phrase for goto_object; who to follow for follow_person ("" = the
                                       # operator clicks the person)
    instruction: str = ""              # instruction / pilot: what to do, in words ("fly past the table and stop at the door")
    point_xy: list | None = None       # goto_point: [x, y] metres from home, ENU (x east, y north)
    question: str = "What objects and obstacles do you see? Answer briefly."
    standoff_m: float | None = None
    altitude_m: float | None = None
    return_home: bool | None = None
    require_approval: bool | None = None
    from_ask: int | None = None        # goto_object started from an operator question (console "Fly this route"):
                                       # its sighting is the first candidate, so CONFIRM starts on that object

    def as_dict(self):
        return dict(self.__dict__)


def ground_range(s: Sighting, ground_z: float):
    """Horizontal distance at which a bearing-only sighting's viewing ray meets the ground: the target (a point on
    its surface) cannot be farther than that. None for rays at or above the horizon."""
    r, c = s.bearing_w, s.camera_xyz
    if r is None or c is None:
        return None
    h = float(c[2]) - ground_z
    if r[2] > -0.02 or h <= 0:
        return None
    return h / -float(r[2]) * float(np.linalg.norm(r[:2]))


def seen_free_line(cm, a, b, skip_m=0.6) -> bool:
    """Every map cell on the straight line a -> b (after the first skip_m, which the camera cannot see under
    the drone) has been observed and is not near an obstacle: the camera has looked through that line."""
    snap = cm.snap
    L = float(np.linalg.norm(b - a))
    if L <= skip_m:
        return False
    ts = np.arange(skip_m, L + 1e-9, snap.resolution * 0.5) / L
    ij = snap.world_to_cell(a[None, :] + ts[:, None] * (b - a)[None, :])
    n = snap.known.shape
    if (ij < 0).any() or (ij[:, 0] >= n[0]).any() or (ij[:, 1] >= n[1]).any():
        return False
    return bool(snap.known[ij[:, 0], ij[:, 1]].all() and not cm.lethal[ij[:, 0], ij[:, 1]].any())


def far_hop(cfg, standoff: float, home_xy, p_xy, d, ground_range_m, cm):
    """Next point along bearing d toward a target beyond depth range: at most far_step_m, no farther than the
    ground-range bound (minus the standoff), 1 m inside the geofence, and only where the depth camera has SEEN free
    space: the farthest point along the bearing (up to 2 m to the side, to get past a visible obstacle) whose
    straight line from the drone runs through observed cells away from obstacles. A target the depth camera cannot
    see (no depth on it: a dark/shiny object, a blocked lens) leaves unknown space behind it on the bearing, so the
    drone stops short of it instead of flying into it. Returns (point or None, step, limiting factor)."""
    step, why = cfg.mission.far_step_m, "step"
    if ground_range_m is not None and ground_range_m - standoff - 0.5 < step:
        step, why = ground_range_m - standoff - 0.5, f"the target is at most {ground_range_m:.1f} m away"
    q = np.asarray(p_xy, float) - np.asarray(home_xy, float)
    R = cfg.geofence.radius_m - 1.0
    b, c = float(q @ d), float(q @ q) - R * R
    room = -b + math.sqrt(b * b - c) if b * b - c >= 0 else 0.0
    if room < step:
        step, why = room, "geofence"
    if step < 0.75:
        return None, step, why
    if cm is None:
        return None, 0.0, "no depth map yet"
    p0, perp = np.asarray(p_xy, float), np.array([-d[1], d[0]])
    for r in np.arange(step, 0.75 - 1e-9, -0.25):
        for o in (0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0):
            q = p0 + d * r + perp * o
            if seen_free_line(cm, p0, q):
                return q, float(r), (why if r >= step - 1e-9 else "observed free space ends")
    return None, 0.0, "the depth camera has not seen free space toward the target"


@dataclass
class Goal:
    target_w: np.ndarray               # 3D world point of the target (or the point to fly to)
    confirmed_t: float
    source: str                        # vlm | track | operator | home
    n_updates: int = 1
    approach_xy: np.ndarray | None = None
    standoff: float = 0.0              # hover this far from the object's near edge (0 = fly to the point itself)
    edge_xy: np.ndarray | None = None  # the object's edge nearest the drone, when known
    extent_xy: np.ndarray | None = None  # the object's surface points (world xy) seen so far, all sightings

    def add_extent(self, xy, max_points=2000):
        """Merge one view's surface points. The object is static and each view sees only part of it (close up, a
        level camera does not see a box's near edge below it), so the union over views keeps the near edge."""
        if xy is None or not len(xy):
            return
        e = np.asarray(xy, np.float32) if self.extent_xy is None else np.vstack([self.extent_xy, xy])
        if len(e) > max_points:
            e = e[np.linspace(0, len(e) - 1, max_points).astype(int)]
        self.extent_xy = e

    def as_dict(self):
        return {"target_w": [round(float(v), 3) for v in self.target_w], "source": self.source,
                "confirmed_age_s": round(time.time() - self.confirmed_t, 2), "n_updates": self.n_updates,
                "approach_xy": None if self.approach_xy is None else [round(float(v), 3) for v in self.approach_xy],
                "edge_xy": None if self.edge_xy is None else [round(float(v), 3) for v in self.edge_xy]}


@dataclass
class TickInput:
    now: float
    dt: float
    pose: object                       # geometry.Pose | None
    pose_age: float
    frame: object                      # camera.Frame | None (newest)
    frame_age: float
    costmap: object                    # planner.Costmap | None
    link_state: dict = field(default_factory=dict)


TERMINAL = ("DONE", "ABORTED")


class Mission:
    TYPES = ("goto_object", "goto_point", "survey")

    def __init__(self, spec: MissionSpec, cfg, api, seed: Sighting | None = None):
        """api: the stack, providing request_locate(), request_ask(), planner, link, tracker_*().
        seed: a sighting of the target the operator's question already made (goto_object): the mission starts in
        CONFIRM on it instead of searching, so it flies to the object that question found. It is confirmed like
        any first sighting (consistent re-sightings, yes/no, approval)."""
        self.spec, self.cfg, self.api = spec, cfg, api
        self.seed = seed if (spec.type == "goto_object" and isinstance(seed, Sighting)) else None
        f, m = cfg.flight, cfg.mission
        self.standoff = spec.standoff_m if spec.standoff_m is not None else f.standoff_m
        self.alt = spec.altitude_m if spec.altitude_m is not None else f.altitude_m
        self.return_home = spec.return_home if spec.return_home is not None else m.return_home
        self.require_approval = (spec.require_approval if spec.require_approval is not None
                                 else m.require_goal_approval)
        if spec.type == "goto_object" and not spec.target.strip():
            raise ValueError("goto_object needs a target phrase")
        if spec.type == "goto_point" and (not spec.point_xy or len(spec.point_xy) != 2):
            raise ValueError("goto_point needs point_xy [x, y]")
        if spec.type not in self.TYPES:
            raise ValueError(f"unknown mission type {spec.type!r}")
        self.state = "INIT"
        self.state_t = time.time()
        self.t_start = self.state_t
        self.events: list[dict] = []
        self.follower = HoldTurn(f)                 # holding and turning in place; flying is SUPER's
        self.goal: Goal | None = None
        self.plan: Plan | None = None
        self.plan_t = 0.0
        self.plan_fail_since = None
        self.home_xy = None
        self.start_yaw = None
        self.search_k = 0
        self.search_yaw = None
        self.turn_done_t = None
        self.waiting_vlm = False
        self.req_after_seq = -1
        self.cands: list[Sighting] = []
        self.misses = 0
        self.confirm_rounds = 0
        self.last_verify_t = 0.0
        self.approved = None
        self.result = None
        self.survey_notes: list[dict] = []
        self._inbox: list = []
        self._lock = threading.Lock()
        self.takeoff_thread = None
        self.takeoff_msg = None
        self.hold_until = None
        self.vlm_errors = 0
        self.yesno_pending = False
        self.turn_req_t = time.time()        # when the last search turn was requested
        self.far_mode = False                # candidates / goal are bearing-only (target beyond depth range)
        self.far_dir = None                  # unit 2D world direction toward a far target
        self.far_hops = 0                    # bearing advances so far
        self.far_verified = False            # a far target passed the full confirmation once
        self.approved_dir = None             # direction of the last goal the operator approved
        self.pending_dir = None
        self.superflier = None               # SuperGoalFlier, made at the first goal (needs Track Fly's spine)

    # ------------------------------------------------------------------ external inputs
    def event(self, kind: str, msg: str, **kw):
        e = {"t": round(time.time(), 3), "state": self.state, "kind": kind, "msg": msg, **kw}
        self.events.append(e)
        if hasattr(self.api, "log_event"):
            self.api.log_event(e)
        return e

    def deliver(self, req, res):
        """VLM worker callback (other thread): queued, consumed in tick()."""
        with self._lock:
            self._inbox.append((req, res))

    def approve(self, ok: bool = True):
        if self.state != "WAIT_APPROVAL":
            return False
        self.approved = bool(ok)
        return True

    def abort(self, reason: str):
        if self.state not in TERMINAL:
            self.result = {"ok": False, "reason": reason}     # before the state: other threads read both
            self._to("ABORTED", reason)

    SUPER_STATES = ("APPROACH", "MOVE", "RETURN")      # the states that fly a goal through SUPER

    def _flier(self):
        if self.superflier is None:
            from .super_goal import SuperGoalFlier
            self.superflier = SuperGoalFlier(getattr(self.api, "spine", None), self.cfg,
                                             f"agentic-{self.spec.type}-{int(self.t_start * 1000) % 10**9}")
        return self.superflier

    def _super_cancel(self):
        """Track Fly drops the goal now (it would hold by itself 2 s after the last repetition)."""
        if self.superflier is not None and self.superflier.active:
            self.superflier.cancel()
            self.event("super", "goal cancelled")

    def _super_fly(self, inp, xyz, label: str, resend_m: float = 0.05):
        """One tick toward xyz through SUPER: (setpoint, outcome, reason); the goal is (re)sent when it moved more
        than resend_m (a goal refined by re-sightings is not re-sent for every centimetre: SUPER replans each)."""
        f = self._flier()
        if not f.active or float(np.linalg.norm(f.xyz - np.asarray(xyz, float))) > resend_m:
            f.start(xyz)
            self.event("super", f"goal {f.goal_id} to SUPER: {np.round(np.asarray(xyz, float), 2).tolist()} ({label})")
        step = f.step(inp, self._parked(), self.alt, inp.dt)
        # A hold after (or during) SUPER's flight holds where the vehicle is, not where the mission last held it
        # (the first Gazebo check, 30 November: on arrival the hold point was still the start, 7 m back, and the gate's
        # leash turned it into a 1.7 m step home at 1.5 m/s until the gate held it).
        self.follower.reset(inp.pose.t[:2], step.setpoint.yaw)
        if step.plan is not None:
            self.plan = step.plan                          # what SUPER committed to, for the console
        return step.setpoint, step.outcome, step.reason

    def on_frame_reset(self, fn):
        """The pose frame jumped (an estimator reset) and fn(point) carries a world point of the old frame into
        the new one. Home, the goal and what was seen of it move with the frame; the route is planned again on
        the map that is being rebuilt; unconfirmed sightings are dropped (they are confirmed afresh)."""
        zero = np.asarray(fn(np.zeros(2)), float)

        def turn(v):                                  # a direction: rotated, not shifted
            return np.asarray(fn(np.asarray(v, float)), float) - zero
        if self.home_xy is not None:
            self.home_xy = np.asarray(fn(self.home_xy), float)
        g = self.goal
        if g is not None:
            g.target_w = np.asarray(fn(g.target_w), float)
            if g.approach_xy is not None:
                g.approach_xy = np.asarray(fn(g.approach_xy), float)
            if g.edge_xy is not None:
                g.edge_xy = np.asarray(fn(g.edge_xy), float)
            if g.extent_xy is not None and len(g.extent_xy):
                g.extent_xy = np.array([fn(q) for q in g.extent_xy], np.float32)
        for name in ("far_dir", "approved_dir", "pending_dir"):
            d = getattr(self, name, None)
            if d is not None:
                setattr(self, name, turn(d))
        if self.search_yaw is not None:
            self.search_yaw = wrap_pi(self.search_yaw + math.atan2(*turn((1.0, 0.0))[::-1]))
        if self.state == "CONFIRM":
            self.cands, self.misses, self.yesno_pending = [], 0, False
            self.state, self.state_t = "SEARCH", time.time()
            self.turn_done_t = time.time()
        self.plan, self.plan_t, self.plan_fail_since = None, 0.0, None
        if self.superflier is not None and self.superflier.active:
            self.superflier.reframe(fn)                    # Track Fly dropped it (old frame): sent again, moved
        self.event("frame", "pose frame jumped: goal and home carried into the new frame, route planned again")

    def _to(self, state: str, why: str = ""):
        if self.state in TERMINAL:
            # an operator's stop (another thread) ended the mission while this tick was deciding: it stays ended
            # (seen in a test: "stop", then the tick that saw the arrival put it back to HOLD)
            return
        self.event("state", f"{self.state} -> {state}" + (f": {why}" if why else ""), new_state=state)
        self.state, self.state_t = state, time.time()
        if state not in self.SUPER_STATES:
            self._super_cancel()                           # done, aborted or doing something else: no goal stands

    # ------------------------------------------------------------------ helpers
    def _hold(self, inp, reason, face_xy=None):
        p = inp.pose
        if face_xy is not None and p is not None:
            d = np.asarray(face_xy[:2]) - p.t[:2]
            if np.linalg.norm(d) > 0.3:
                return self.follower.turn_to(math.atan2(d[1], d[0]), self.alt, inp.dt, p.t[:2], p.yaw)
        return self.follower.hold(self.alt, reason, p.t[:2] if p is not None else None,
                                  p.yaw if p is not None else None)

    def _submit_locate(self, inp, crops: int, prefer=None, tag="") -> bool:
        f = inp.frame
        if f is None or f.seq <= self.req_after_seq:
            return False
        if self.api.request_locate(self.spec.target, f, crops, prefer, tag):
            self.waiting_vlm = True
            return True
        return False

    def _sightings(self):
        with self._lock:
            items, self._inbox = self._inbox, []
        return items

    def _update_goal_plan(self, inp, force=False):
        """The hover point for the goal (goal.approach_xy), from this stack's map: at the stand-off from the object's
        near edge, in the free region connected to the vehicle. The way there is SUPER's (_super_fly)."""
        cm, p = inp.costmap, inp.pose
        if cm is None or p is None or self.goal is None:
            return
        now = inp.now
        if not force and self.plan is not None and self.plan.ok and now - self.plan_t < 0.5:
            return
        anchor = self.goal.target_w[:2]
        if self.goal.standoff > 0:
            # measure the stand-off from the object's edge nearest the drone, not from Molmo2's point (from above,
            # Molmo2 often points at the middle of the top face): the object's visible surface in the depth image
            # (depth-continuous region around the point), else its footprint in the 3D map
            e = None
            ext = self.goal.extent_xy
            if ext is not None and len(ext):
                e = ext[int(np.argmin(np.linalg.norm(ext - p.t[:2], axis=1)))].astype(float)
            elif hasattr(self.api, "object_grid"):
                og = self.api.object_grid()
                e = object_edge_point(og, anchor, p.t[:2], max_extent=1.5) if og is not None else None
            if e is not None and np.linalg.norm(e - p.t[:2]) < np.linalg.norm(anchor - p.t[:2]):
                anchor = e
            self.goal.edge_xy = None if e is None else e
        ap, how = approach_goal(cm, self.cfg.planner, anchor, p.t[:2], self.goal.standoff, max_extra=1.5)
        self.plan_t = now
        if ap is None:
            self.plan = Plan(False, "no reachable hover point near the target", now)
        else:
            self.goal.approach_xy = ap
            if self.plan is None or not self.plan.ok:      # until SUPER's trajectory arrives: the straight line
                self.plan = Plan(True, f"hover point ({how}); SUPER plans the way", now, p.t[:2].copy(), ap.copy(),
                                 np.array([p.t[:2], ap]), length_m=float(np.linalg.norm(ap - p.t[:2])))
        if self.plan.ok:
            self.plan_fail_since = None
        elif self.plan_fail_since is None:
            self.plan_fail_since = now
            self.event("plan", f"no hover point: {self.plan.reason}")

    def _parked(self) -> bool:
        """Nothing will fly (the bench, or a disarmed vehicle on the spine link): missions act as if flying."""
        fn = getattr(self.api, "parked", None)
        return bool(fn()) if fn is not None else self.api.link.kind == "none"

    def _airborne(self, inp) -> bool:
        if self._parked():
            return True                        # bench shadow: act as if flying (nothing moves)
        st = inp.link_state
        return bool(st.get("armed")) and (inp.pose is not None and inp.pose.t[2] > 0.3)

    # ------------------------------------------------------------------ far targets (bearing only)
    def _far_ok(self, res) -> bool:
        return (isinstance(res, Sighting) and res.far_idx is not None and self.cfg.mission.far_targets
                and self.spec.type == "goto_object")

    @staticmethod
    def _h_angle(a, b) -> float:
        """Angle between the horizontal parts of two vectors (rad)."""
        a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-9 or nb < 1e-9:
            return math.pi
        return math.acos(float(np.clip(a @ b / (na * nb), -1.0, 1.0)))

    @staticmethod
    def _unit2(v):
        v = np.asarray(v, float)[:2]
        return v / max(float(np.linalg.norm(v)), 1e-9)

    def _ground_range(self, s: Sighting):
        """See ground_range()."""
        return ground_range(s, self.cfg.map.ground_z_m)

    def _cand_anchor(self, s: Sighting):
        """Where a candidate is: its 3D point, or a point 10 m out along its bearing."""
        if s.ok or s.bearing_w is None:
            return s.point_w
        d = self._unit2(s.bearing_w)
        return np.array([s.camera_xyz[0] + 10 * d[0], s.camera_xyz[1] + 10 * d[1], self.alt])

    def _far_hop(self, p_xy, d, ground_range_m, cm):
        """See far_hop()."""
        return far_hop(self.cfg, self.standoff, self.home_xy, p_xy, d, ground_range_m, cm)

    _seen_free_line = staticmethod(seen_free_line)

    def _accept_far_goal(self, inp):
        p = inp.pose
        d = self._unit2(np.mean([self._unit2(c.bearing_w) for c in self.cands], axis=0))
        grs = [g for g in (self._ground_range(c) for c in self.cands) if g is not None]
        gr = min(grs) if grs else None
        hop, step, why = self._far_hop(p.t[:2], d, gr, inp.costmap)
        heading = math.degrees(math.atan2(d[1], d[0]))
        if hop is None:
            self.abort(f"cannot advance toward {self.spec.target!r} (bearing {heading:.0f} deg): {why}"
                       + (" and it still has no depth" if gr is not None else ""))
            return
        self.far_dir, self.far_verified = d, True
        self.far_hops += 1
        self.goal = Goal(np.array([hop[0], hop[1], self.alt]), time.time(), "bearing", len(self.cands), standoff=0.0)
        self.event("goal", f"target beyond depth range at bearing {heading:.0f} deg"
                           + (f", at most {gr:.1f} m away" if gr is not None else "")
                           + f": advance {step:.1f} m (step {self.far_hops})", goal=self.goal.as_dict())
        self._update_goal_plan(inp, force=True)
        self._after_goal_accepted(d)

    def _needs_approval(self, d) -> bool:
        if not self.require_approval:
            return False
        if (self.far_hops > 0 and self.approved_dir is not None
                and self._h_angle(d, self.approved_dir) < math.radians(self.cfg.vlm.far_reacquire_deg)):
            return False                         # same target, further along the bearing the operator approved
        return True

    def _after_goal_accepted(self, d):
        if self._needs_approval(d):
            self.approved, self.pending_dir = None, d
            self._to("WAIT_APPROVAL", "operator approval needed (console: Approve / Reject)")
        else:
            self._to("APPROACH")

    def _far_relook(self, inp, why: str):
        """Stop on the bearing and look again (SEARCH starts facing the bearing)."""
        if self.far_hops >= self.cfg.mission.far_max_hops:
            self.abort(f"{self.spec.target!r} still beyond depth range after {self.far_hops} advances")
            return self._hold(inp, "aborted")
        self.cands, self.misses, self.yesno_pending = [], 0, False
        self.search_yaw = math.atan2(self.far_dir[1], self.far_dir[0])
        self.search_k, self.turn_done_t, self.turn_req_t = 0, None, time.time()
        self._to("SEARCH", f"{why}: looking again toward {math.degrees(self.search_yaw):.0f} deg")
        return self._hold(inp, "looking again")

    def _refresh_far(self, inp, sightings) -> bool:
        """Bearing approach: re-checks steer the bearing and push the step target ahead; a re-check with
        depth turns the goal into a normal 3D goal. Returns False when the bearing went unconfirmed too long."""
        v, g, p = self.cfg.vlm, self.goal, inp.pose
        tol = math.radians(v.far_reacquire_deg)
        for req, res in sightings:
            if not isinstance(res, Sighting):
                continue
            if res.ok:
                ang = self._h_angle(res.point_w[:2] - p.t[:2], self.far_dir)
                if ang < tol:
                    self.goal = Goal(res.point_w.copy(), time.time(), "vlm", 1, standoff=self.standoff)
                    self.goal.add_extent(res.extent_xy)
                    self.far_mode, self.misses, self.plan_t = False, 0, 0.0
                    tid = self.api.tracker_lock(res.seq, *res.points_px[res.chosen])
                    self.event("goal", f"target now within depth range ({res.depths[res.chosen]:.1f} m): 3D goal at "
                                       f"{np.round(res.point_w, 2).tolist()}" + (f"; YOLO track {tid} locked" if tid is not None else ""),
                               goal=self.goal.as_dict())
                    return True
                self.misses += 1
                self.event("verify", f"Molmo2 points {math.degrees(ang):.0f} deg off the bearing: not used")
            elif self._far_ok(res):
                b = self._unit2(res.bearing_w)
                ang = self._h_angle(b, self.far_dir)
                if ang < tol:
                    self.far_dir = self._unit2(self.far_dir + b)
                    hop, _, _ = self._far_hop(p.t[:2], self.far_dir, self._ground_range(res), inp.costmap)
                    if hop is not None:
                        g.target_w = np.array([hop[0], hop[1], self.alt])
                    g.confirmed_t = time.time()
                    g.n_updates += 1
                    self.misses = 0
                else:
                    self.misses += 1
                    self.event("verify", f"bearing re-check {math.degrees(ang):.0f} deg off: not used")
            else:
                self.misses += 1
                self.event("verify", f"re-check miss: {res.reason}")
        if not self.waiting_vlm and time.time() - self.last_verify_t > v.verify_period_s:
            far = p.t[:2] + 20.0 * self.far_dir
            if self._submit_locate(inp, v.acquire_max_crops, prefer=np.array([far[0], far[1], self.alt]), tag="verify-far"):
                self.last_verify_t = time.time()
        return time.time() - g.confirmed_t < v.goal_ttl_s

    # ------------------------------------------------------------------ main tick
    def tick(self, inp: TickInput) -> Setpoint | None:
        if self.state in TERMINAL:
            if inp.pose is not None and self._airborne(inp):
                return self.follower.hold(self.alt, self.state.lower(), inp.pose.t[:2], inp.pose.yaw)
            return None
        sightings = self._sightings()
        kept = []
        for req, res in sightings:
            self.waiting_vlm = False
            failed = (isinstance(res, Sighting) and res.error) or (isinstance(res, dict) and not res.get("ok", True))
            if isinstance(res, Sighting):
                self.api.log_sighting(res, self.state)
            if failed:
                # a server error is not evidence about the target: retry, and stop after repeated failures
                self.vlm_errors += 1
                err = res.reason if isinstance(res, Sighting) else res.get("error")
                self.event("vlm", f"model request failed ({self.vlm_errors}/3): {err}")
                if self.vlm_errors >= 3 and self.state not in TERMINAL:
                    self.abort("the model server is unavailable (3 failed requests in a row)")
                continue
            self.vlm_errors = 0
            kept.append((req, res))
        sightings = kept
        if self.state in TERMINAL:
            return self._hold(inp, self.state.lower()) if (inp.pose is not None and self._airborne(inp)) else None
        p = inp.pose
        if p is None:
            return None
        if self.state == "INIT":
            self.home_xy = p.t[:2].copy()
            self.api.set_home(self.home_xy)
            self.start_yaw = p.yaw
            self.follower.reset(p.t[:2], p.yaw)
            if self.api.link.can_takeoff() and not inp.link_state.get("armed"):
                self._to("TAKEOFF", f"to {self.alt:.1f} m")
            else:
                self._begin_main(inp)
            return self._hold(inp, "init")
        handler = getattr(self, f"_tick_{self.state.lower()}")
        return handler(inp, sightings)

    def _begin_main(self, inp):
        if self.spec.type == "goto_point":
            tgt = np.array([self.home_xy[0] + self.spec.point_xy[0], self.home_xy[1] + self.spec.point_xy[1], self.alt])
            self.goal = Goal(tgt, time.time(), "operator")
            self._to("APPROACH", f"point {self.spec.point_xy} from home")
        else:
            self.search_yaw = inp.pose.yaw
            self.turn_done_t = time.time()
            s, self.seed = self.seed, None
            if s is not None and (s.ok or self._far_ok(s)):
                self.cands, self.misses, self.far_mode = [s], 0, not s.ok
                where = (f"at {np.round(s.point_w, 2).tolist()} ({s.depths[s.chosen]:.2f} m)" if s.ok else
                         f"beyond depth range at bearing {math.degrees(math.atan2(s.bearing_w[1], s.bearing_w[0])):.0f} deg")
                self._to("CONFIRM", f"{self.spec.target!r} seen by the operator's question {where}")
                return
            self._to("SEARCH", f"looking for {self.spec.target!r}" if self.spec.type == "goto_object" else "survey")

    # ---------------------------------------------------------------- TAKEOFF (simulators only)
    def _tick_takeoff(self, inp, _):
        if self.takeoff_thread is None:
            def run():
                ok, msg = self.api.link.takeoff(self.alt)
                self.takeoff_msg = (ok, msg)
            self.takeoff_thread = threading.Thread(target=run, daemon=True)
            self.takeoff_thread.start()
            self.event("takeoff", "takeoff requested")
        if self.takeoff_msg is not None and not self.takeoff_msg[0]:
            self.abort(f"takeoff failed: {self.takeoff_msg[1]}")
            return None
        if inp.link_state.get("armed") and abs(inp.pose.t[2] - self.alt) < self.cfg.flight.takeoff_alt_tol_m:
            self.follower.reset(inp.pose.t[:2], inp.pose.yaw)
            self._begin_main(inp)
            return self.follower.hold(self.alt, "airborne", inp.pose.t[:2], inp.pose.yaw)
        if time.time() - self.state_t > 120:
            self.abort("takeoff timeout")
        return None                                 # let the autopilot's takeoff run undisturbed

    # ---------------------------------------------------------------- SEARCH
    def _turn_step(self, inp, label):
        self.search_k += 1
        n_steps = int(math.ceil(360.0 / self.cfg.mission.search_yaw_step_deg))
        if self.search_k >= n_steps:
            return False
        self.search_yaw = wrap_pi(self.search_yaw + math.radians(self.cfg.mission.search_yaw_step_deg))
        self.turn_done_t = None
        self.turn_req_t = time.time()
        self.event("search", f"{label}: turning to {math.degrees(self.search_yaw):.0f} deg "
                             f"({self.search_k}/{n_steps - 1})")
        return True

    def _tick_search(self, inp, sightings):
        p = inp.pose
        sp = self.follower.turn_to(self.search_yaw, self.alt, inp.dt, p.t[:2], p.yaw)
        # in shadow mode nothing turns the drone: after shadow_turn_wait_s look anyway (the pilot may follow)
        settled = (abs(wrap_pi(p.yaw - self.search_yaw)) < math.radians(8) or self._parked()
                   or (self.api.link.mode == "shadow" and time.time() - self.turn_req_t > self.cfg.mission.shadow_turn_wait_s))
        if settled and self.turn_done_t is None:
            self.turn_done_t = time.time()
            self.req_after_seq = inp.frame.seq if inp.frame is not None else -1   # need a frame after the turn
        for req, res in sightings:
            if self.spec.type == "survey":
                if isinstance(res, dict):
                    note = {"heading_deg": round(math.degrees(self.search_yaw), 1), "answer": res.get("answer"),
                            "seq": res.get("seq"), "model_ms": res.get("model_ms")}
                    self.survey_notes.append(note)
                    self.event("survey", f"{note['heading_deg']} deg: {note['answer']}")
                if not self._turn_step(inp, "survey"):
                    self.result = {"ok": True, "notes": self.survey_notes}
                    self._to("DONE", f"survey of {len(self.survey_notes)} headings")
                return sp
            if not isinstance(res, Sighting):
                continue                              # not an answer to "where is the target"
            if res.ok:
                self.cands = [res]
                self.misses, self.far_mode = 0, False
                self._to("CONFIRM", f"seen at {np.round(res.point_w, 2).tolist()} ({res.depths[res.chosen]:.2f} m)")
                return sp
            if self._far_ok(res):
                self.cands = [res]
                self.misses, self.far_mode = 0, True
                b = res.bearing_w
                gr = self._ground_range(res)
                self._to("CONFIRM", f"seen beyond depth range at bearing {math.degrees(math.atan2(b[1], b[0])):.0f} deg"
                                    + (f" (at most {gr:.1f} m away)" if gr is not None else ""))
                return sp
            self.event("search", f"not seen: {res.reason}")
            if not self._turn_step(inp, "not found"):
                self.abort(f"{self.spec.target!r} not found after a full turn")
                return self._hold(inp, "aborted")
            return sp
        if (not self.waiting_vlm and self.turn_done_t is not None
                and time.time() - self.turn_done_t >= self.cfg.mission.search_settle_s):
            if self.spec.type == "survey":
                f = inp.frame
                if f is not None and f.seq > self.req_after_seq and self.api.request_ask(self.spec.question, f, "survey"):
                    self.waiting_vlm = True
            else:
                self._submit_locate(inp, self.cfg.vlm.acquire_max_crops, tag="search")
        return sp

    # ---------------------------------------------------------------- CONFIRM
    def _yesno_question(self) -> str:
        return f"Is there a {self.spec.target} in this image? Answer yes or no."

    def _accept_goal(self, inp):
        if self.far_mode:
            self._accept_far_goal(inp)
            return
        pts = np.array([c.point_w for c in self.cands])
        tgt = pts.mean(axis=0)
        self.goal = Goal(tgt, time.time(), "vlm", len(self.cands), standoff=self.standoff)
        for c in self.cands:
            self.goal.add_extent(c.extent_xy)
        last_s = self.cands[-1]
        tid = None
        if last_s.chosen is not None and last_s.seq >= 0:
            tid = self.api.tracker_lock(last_s.seq, *last_s.points_px[last_s.chosen])
        self.event("goal", f"goal confirmed at {np.round(tgt, 2).tolist()} from {len(self.cands)} sightings"
                           + (f"; YOLO track {tid} locked" if tid is not None else "; no YOLO track (VLM only)"),
                   goal=self.goal.as_dict())
        self._update_goal_plan(inp, force=True)
        self._after_goal_accepted(self._unit2(tgt[:2] - inp.pose.t[:2]))

    def _back_to_search(self, inp, why: str):
        """Give up on the current candidate: move on to the next search heading (or abort)."""
        self.cands, self.misses, self.yesno_pending = [], 0, False
        self.confirm_rounds += 1
        if self.confirm_rounds >= 4 or not self._turn_step(inp, why):
            self.abort(f"target could not be confirmed ({why})")
            return
        self._to("SEARCH", why)

    def _confirm_miss(self, res) -> bool:
        """A miss while confirming; True if the mission left CONFIRM."""
        self.misses += 1
        self.event("confirm", f"miss {self.misses}: {res.reason}")
        if self.misses < 2:
            return False
        self.turn_done_t = time.time()
        self.confirm_rounds += 1
        if self.confirm_rounds >= 4:
            self.abort("target could not be confirmed")
            return True
        self.cands, self.misses = [], 0
        self._to("SEARCH", "lost during confirmation")
        return True

    def _tick_confirm(self, inp, sightings):
        sp = self._hold(inp, "confirming", face_xy=self._cand_anchor(self.cands[-1]))
        v = self.cfg.vlm
        for req, res in sightings:
            if isinstance(res, dict):
                if res.get("tag") == "yesno" and self.yesno_pending:
                    self.yesno_pending = False
                    answer = (res.get("answer") or "").strip()
                    self.event("confirm", f"yes/no check: {answer!r}")
                    if answer.lower().startswith("yes"):
                        self._accept_goal(inp)
                    else:
                        self._back_to_search(inp, f"Molmo2 answered {answer!r} to 'is there a {self.spec.target}'")
                    return sp
                continue
            last = self.cands[-1]
            if res.ok and self.far_mode:
                ang = self._h_angle(res.point_w - last.camera_xyz, last.bearing_w)
                self.event("confirm", f"now with depth ({res.depths[res.chosen]:.1f} m, {math.degrees(ang):.0f} deg from "
                                      "the bearing): confirming in 3D")
                self.far_mode, self.cands = False, [res]
            elif res.ok:
                dist = float(np.linalg.norm(res.point_w - last.point_w))
                if dist < v.confirm_tol_m:
                    self.cands.append(res)
                else:
                    self.event("confirm", f"inconsistent sighting ({dist:.2f} m away): restart")
                    self.cands = [res]
            elif self.far_mode and self._far_ok(res):
                ang = self._h_angle(res.bearing_w, last.bearing_w)
                if ang < math.radians(v.far_bearing_tol_deg):
                    self.cands.append(res)
                else:
                    self.event("confirm", f"inconsistent bearing ({math.degrees(ang):.1f} deg apart): restart")
                    self.cands = [res]
            else:
                if self._confirm_miss(res):
                    return sp
                continue
            if len(self.cands) >= v.confirmations:
                if v.yes_no_check and not (self.far_mode and self.far_verified):
                    self.yesno_pending = True
                else:
                    self._accept_goal(inp)
                    return sp
        if not self.waiting_vlm:
            if self.yesno_pending:
                f = inp.frame
                if f is not None and self.api.request_ask(self._yesno_question(), f, "yesno", max_tokens=3):
                    self.waiting_vlm = True
            else:
                self.req_after_seq = max(self.req_after_seq, self.cands[-1].seq)
                self._submit_locate(inp, v.acquire_max_crops, prefer=self._cand_anchor(self.cands[-1]), tag="confirm")
        return sp

    # ---------------------------------------------------------------- WAIT_APPROVAL
    def _tick_wait_approval(self, inp, sightings):
        self._update_goal_plan(inp)
        sp = self._hold(inp, "waiting for approval", face_xy=self.goal.target_w)
        if self.approved is True:
            self.goal.confirmed_t = time.time()
            self.approved_dir = self.pending_dir
            self._to("APPROACH", "approved by operator")
        elif self.approved is False:
            self.abort("goal rejected by operator")
        return sp

    # ---------------------------------------------------------------- APPROACH
    def _refresh_goal(self, inp, sightings):
        """VLM re-checks + YOLO track updates. Returns False if the goal expired."""
        v = self.cfg.vlm
        g = self.goal
        for req, res in sightings:
            if not isinstance(res, Sighting):
                continue
            if res.ok and np.linalg.norm(res.point_w[:2] - g.target_w[:2]) < v.reacquire_tol_m:
                g.target_w = 0.5 * g.target_w + 0.5 * res.point_w
                g.confirmed_t, g.source = time.time(), "vlm"
                g.add_extent(res.extent_xy)            # each view adds the part of the object it sees
                g.n_updates += 1
                self.misses = 0
                if self.api.tracker_locked() is None:
                    self.api.tracker_lock(res.seq, *res.points_px[res.chosen])
            elif res.ok:
                self.misses += 1
                self.event("verify", f"Molmo2 points {np.linalg.norm(res.point_w[:2] - g.target_w[:2]):.2f} m away "
                                     "from the goal: not used")
            else:
                self.misses += 1
                self.event("verify", f"re-check miss: {res.reason}")
        tw = self.api.tracker_target_world()
        if tw is not None and np.linalg.norm(tw[:2] - g.target_w[:2]) < v.reacquire_tol_m:
            g.target_w = 0.7 * g.target_w + 0.3 * tw
            g.confirmed_t, g.source = time.time(), "track"
        if self.spec.type == "goto_object" and not self.waiting_vlm and time.time() - self.last_verify_t > v.verify_period_s:
            if self._submit_locate(inp, v.verify_max_crops, prefer=g.target_w, tag="verify"):
                self.last_verify_t = time.time()
        return self.spec.type != "goto_object" or time.time() - g.confirmed_t < v.goal_ttl_s

    def _tick_approach(self, inp, sightings):
        p = inp.pose
        if self.spec.type == "goto_point":
            return self._super_approach(inp)
        if self.goal.source == "bearing":
            if not self._refresh_far(inp, sightings):
                return self._far_relook(inp, f"bearing not re-confirmed for {self.cfg.vlm.goal_ttl_s:.0f} s")
        elif not self._refresh_goal(inp, sightings):
            self.event("goal", f"goal not re-confirmed for {self.cfg.vlm.goal_ttl_s:.0f} s: stop and re-confirm")
            self.cands = [Sighting(self.spec.target, -1, 0, True, "last goal", [(0, 0)], [None], [self.goal.target_w],
                                   chosen=0)]
            self.misses = 0
            self._to("CONFIRM", "goal expired")
            return self._hold(inp, "goal expired", face_xy=self.goal.target_w)
        if self.goal.source == "bearing":
            self.goal.approach_xy = np.asarray(self.goal.target_w[:2], float).copy()     # the hop point itself
        else:
            self._update_goal_plan(inp)
        if self.goal.approach_xy is None or (self.plan is not None and not self.plan.ok):
            if self.plan_fail_since is not None and inp.now - self.plan_fail_since > 6.0:
                self.abort(f"no hover point for 6 s: {self.plan.reason if self.plan else 'no plan'}")
            return self._hold(inp, f"no hover point: {self.plan.reason if self.plan else 'map not ready'}",
                              face_xy=self.goal.target_w)
        face = self.goal.target_w if self.spec.type == "goto_object" else None
        ap = self.goal.approach_xy
        sp, outcome, why = self._super_fly(inp, np.array([ap[0], ap[1], self.alt]), f"to {self.spec.target!r}",
                                           resend_m=0.3)
        if outcome == "arrived" and self.goal.source == "bearing":
            return self._far_relook(inp, f"advance {self.far_hops} done")
        if outcome == "arrived":
            self.hold_until = time.time() + self.cfg.mission.hold_s
            self._to("HOLD", f"arrived {np.linalg.norm(p.t[:2] - ap):.2f} m from the hover point")
            return self._hold(inp, "arrived", face_xy=face)
        if outcome in ("failed", "blocked"):
            self.abort(f"SUPER could not fly to the hover point: {why}")
            return self._hold(inp, "aborted")
        return sp

    def _super_limit_s(self, xyz, start_xy) -> float:
        return 3.0 * float(np.linalg.norm(np.asarray(xyz, float)[:2] - start_xy)) / max(
            self.cfg.flight.max_speed_m_s, 0.05) + 30.0

    def _super_approach(self, inp):
        """goto_point: SUPER flies the way, this stack's gate checks every step."""
        p, g = inp.pose, self.goal
        xyz = np.array([g.target_w[0], g.target_w[1], self.alt])
        g.approach_xy = xyz[:2].copy()
        if self.superflier is None or not self.superflier.active:
            self._super_start_xy = p.t[:2].copy()
        sp, outcome, why = self._super_fly(inp, xyz, f"point {self.spec.point_xy} from home")
        if outcome == "arrived":
            self.hold_until = time.time() + self.cfg.mission.hold_s
            self._to("HOLD", f"arrived {np.linalg.norm(p.t[:2] - g.approach_xy):.2f} m from the point (SUPER)")
            return self._hold(inp, "arrived")
        if outcome in ("failed", "blocked"):
            self.abort(f"SUPER could not fly to the point: {why}")
            return self._hold(inp, "aborted")
        if not self._parked() and time.time() - self.state_t > self._super_limit_s(xyz, self._super_start_xy):
            self.abort("SUPER did not reach the point in time")
            return self._hold(inp, "aborted")
        return sp

    # ---------------------------------------------------------------- HOLD / RETURN / LAND
    def _tick_hold(self, inp, sightings):
        face = self.goal.target_w if (self.goal is not None and self.spec.type == "goto_object") else None
        if self.spec.type == "goto_object":
            self._refresh_goal(inp, sightings)
        sp = self._hold(inp, "holding", face_xy=face)
        if time.time() >= self.hold_until:
            p = inp.pose
            dist = float(np.linalg.norm(p.t[:2] - self.goal.target_w[:2]))
            self.result = {"ok": True, "final_xy": p.t[:2].round(3).tolist(), "target_w": self.goal.target_w.round(3).tolist(),
                           "distance_to_target_m": round(dist, 3)}
            if self.goal.edge_xy is not None:
                self.result["distance_to_object_edge_m"] = round(float(np.linalg.norm(p.t[:2] - self.goal.edge_xy)), 3)
            if self.return_home:
                self.goal = Goal(np.array([self.home_xy[0], self.home_xy[1], self.alt]), time.time(), "home")
                self.plan = None
                self._to("RETURN", "mission point reached; returning home")
            else:
                self._to("DONE", f"holding {dist:.2f} m from the target")
        return sp

    def _tick_return(self, inp, sightings):
        sp, outcome, why = self._super_fly(inp, np.array([self.home_xy[0], self.home_xy[1], self.alt]), "home")
        if outcome == "arrived":
            if self.api.link.can_takeoff():
                self._to("LAND", "home reached")
                self.api.link.land()
            else:
                self._to("DONE", "home reached (the pilot lands)")
            return self._hold(inp, "home")
        if outcome in ("failed", "blocked"):
            self.abort(f"SUPER could not fly home: {why}")
            return self._hold(inp, "aborted")
        return sp

    def _tick_land(self, inp, sightings):
        if not inp.link_state.get("armed"):
            self._to("DONE", "landed and disarmed")
        return None

    def info(self) -> dict:
        return {"spec": self.spec.as_dict(), "state": self.state, "state_age_s": round(time.time() - self.state_t, 1),
                "planner": "SUPER (Track Fly)",
                "super": None if self.superflier is None else self.superflier.info(),
                "goal": self.goal.as_dict() if self.goal else None,
                "plan": self.plan.as_dict() if self.plan else None,
                "waiting_vlm": self.waiting_vlm, "search_k": self.search_k, "result": self.result,
                "events": self.events[-12:], "standoff_m": self.standoff, "altitude_m": self.alt,
                "require_approval": self.require_approval,
                "far": {"mode": self.far_mode, "hops": self.far_hops,
                        "bearing_deg": None if self.far_dir is None else round(math.degrees(math.atan2(self.far_dir[1], self.far_dir[0])), 1)}}


def make_mission(spec: MissionSpec, cfg, api, seed=None) -> Mission:
    """The mission for a spec: the object/point/survey state machine above, the person follower
    (agentic_nav/follow.py), the tool-calling instruction follower (agentic_nav/agent/) or the pilot, where the
    model writes the next pose itself (agentic_nav/pilot.py)."""
    if spec.type == "follow_person":
        from .follow import FollowMission
        return FollowMission(spec, cfg, api)
    if spec.type == "instruction":
        from .agent.mission import InstructionMission
        return InstructionMission(spec, cfg, api)
    if spec.type == "pilot":
        from .pilot import PilotMission
        return PilotMission(spec, cfg, api)
    return Mission(spec, cfg, api, seed=seed)
