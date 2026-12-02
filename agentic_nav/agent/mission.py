"""instruction: follow an instruction given in words, one validated move at a time.

    INIT -> [TAKEOFF] -> LOOK -> THINK -> [WAIT_APPROVAL] -> MOVE -> LOOK -> ... -> HOLD -> [RETURN] -> DONE
                          ^        |  (query_depth, recall, look, a refused move_to: think again)
                          +--------+

At each decision point the vehicle looks (one view ahead, or four around), then the model takes turns: each
turn it calls one tool (agent/policy.py). query_depth and recall answer and it thinks again; move_to is
checked by agent/tools.py and either flown (through the same follower and gate as every other mission) or
refused with the reason, which the model reads on its next turn; stop ends the mission after a check.

An accepted move is flown by Track Fly's SUPER (3-D voxel map, A*, trajectory): its goal (the move's goal_xy at
the mission altitude) is sent with a heartbeat (agentic_nav/super_goal.py) and Track Fly's 3-D proposal becomes
the setpoints, through the reflex, the gate and the link like any other. A move SUPER cannot fly (no trajectory,
held too long) ends early, and the model reads why.

What the model does not own, on purpose: the step budget, the turns and refused moves allowed per step, the
time limit, the operator's approval of moves, the stop check, the geofence and every clearance. They are
state of this class, so a model that loses track of them (the common failure of language models on long
missions) cannot spend them twice.
"""
from __future__ import annotations

import math
import time

import numpy as np

from ..geometry import wrap_pi
from ..mission import TERMINAL, Goal, Mission, MissionSpec
from .memory import Memory, mosaic, render_map
from .policy import TOOLS, TurnContext
from .tools import LOOK_DIRS, MoveResult, View, bearing_words, depth_text, query_depth, resolve_move, view_layout

LOOK_SETTLE_S = 0.35            # after the heading is reached, before the image is taken (blur, latency)
LOOK_TIMEOUT_S = 25.0           # per view


SELF_WORDS = {"drone", "the drone", "this drone", "itself", "myself", "me", "the vehicle", "vehicle", "my position",
              "current position", "the current position", "my current position", "the drone's position",
              "the drone's current position", "drone's current position", "here", "the uav", "uav"}


def is_self_reference(target: str) -> bool:
    """Does a target name mean the vehicle itself (rather than something to fly to)?"""
    t = " ".join(str(target).lower().replace("’", "'").split()).strip(" .")
    return t in SELF_WORDS


class InstructionMission(Mission):
    TYPES = ("instruction",)

    def __init__(self, spec: MissionSpec, cfg, api):
        super().__init__(spec, cfg, api)
        self.instruction = " ".join(spec.instruction.split())
        if not self.instruction:
            raise ValueError("an instruction mission needs the instruction")
        self.a = cfg.agent
        self.policy = api.agent_policy()
        if self.policy is None:
            raise ValueError("an instruction mission needs the model server (Qwen or Molmo2)")
        self.approve_moves = "none" if spec.require_approval is False else self.a.approve_moves
        self.memory = Memory(self.a.cache_views)
        self.step = 0
        self.turns = self.reselects = 0
        self.views: dict = {}
        self.look_plan: list = []
        self.layout = view_layout(1)
        self.base_yaw = None
        self.node = None
        self.recalled = None
        self.done_lines: list = []
        self.turn_lines: list = []
        self.trace: list = []
        self.move: MoveResult | None = None
        self.move_call = None           # (view, target, pixel) of the move being approved or flown
        self.move_start = None          # (time, xy)
        self.last_target = None         # (name, world xy) of the last thing a move flew to
        self.blocked_since = None
        self.moves_flown = 0
        self.path_m = 0.0
        self.stop_rejects = 0
        self.step_stop_rejects = 0      # ... at this decision point
        self.step_calls: list = []      # (tool, view, target) of this decision point's valid turns
        self.refused_calls: set = set() # ... those move_to refused here (a repeat is not evaluated again)
        self.failed_steps = 0
        self.pending = None             # the model request in flight: "turn" | "stop"
        self.want_stop_check = False    # the model called stop: ask the check next
        self.agent_result = {}
        self.settle_t = None
        self.look_t = None
        self.last_mosaic = None         # (image, tile labels): what the model saw last
        self.last_thought = ""
        self.stats = {"turns": 0, "decide_ms": [], "point_ms": [], "refused": {}, "invalid": 0, "stop_checks": 0,
                      "prompt_tokens_max": 0}

    # ------------------------------------------------------------------ helpers
    def _can_turn(self) -> bool:
        return not self.api.parked()

    def _tools(self) -> tuple:
        """The tools offered this turn. The list itself keeps a model from the loops small models fall into: a
        measurement is not offered twice in a row or more than twice at one place, a recall once, and a stop the
        check disagreed with not again at the same place."""
        t = [k for k in TOOLS if k != "look" or (self.a.views == 1 and self._can_turn())]
        used = [c[0] for c in self.step_calls]
        if len(self.memory.nodes) <= 1 or "recall" in used:
            t.remove("recall")                          # nothing to recall yet, or already recalled here
        if (used and used[-1] == "query_depth") or used.count("query_depth") >= 2:
            t.remove("query_depth")
        if self.step_stop_rejects:
            t.remove("stop")
        return tuple(t)

    def _arrive_m(self) -> float:
        """Within this distance of a thing it flew to, the drone has arrived at it (the stopping margin, the
        smallest move and one quantum)."""
        return self.a.stop_margin_m + self.a.min_step_m + self.a.step_quantum_m

    def _already_there(self, inp, target: str):
        """The model asks to fly to the thing the last move arrived at: no pixel can bring the drone closer, and
        from right in front of it the thing is often not recognised, so pointing would find something else."""
        lt = self.last_target
        if lt is None or not lt[2] or lt[0] != target.lower():
            return None
        d = float(np.linalg.norm(inp.pose.t[:2] - lt[1]))
        if d > self._arrive_m() + 0.3:
            return None
        return MoveResult(False, f"the drone already reached {target!r} (it is {d:.1f} m from it, as close as it "
                                 "flies to things). If the instruction ends there, call stop; otherwise name what "
                                 "comes after it", "arrived")

    def _near_last(self, inp, target: str) -> str:
        """A thing the drone flew up to is often not recognisable from right in front of it: say so."""
        if self.last_target is None or self.last_target[0] != target.lower():
            return ""
        d = float(np.linalg.norm(inp.pose.t[:2] - self.last_target[1]))
        if d > 2.5:
            return ""
        return (f". The drone is {d:.1f} m from the {target!r} it flew to; from this close it may not be recognisable. "
                "If the instruction ends there, call stop; otherwise point at what comes next")

    def _line(self, text: str):
        self.turn_lines.append(text)
        self.event("agent", text)

    def _trace(self, **kw):
        self.trace.append({"t": round(time.time(), 2), "step": self.step, "turn": self.turns, **kw})
        del self.trace[:-60]

    def on_frame_reset(self, fn):
        super().on_frame_reset(fn)
        self.memory.reframe(fn)
        if self.last_target is not None:
            name, xy, arrived = self.last_target
            self.last_target = (name, np.asarray(fn(xy), float)[:2], arrived)
        if self.state in ("MOVE", "WAIT_APPROVAL", "THINK", "LOOK"):
            # views, the pending move and its route are in the old frame: look again from here
            self.move, self.views, self.pending = None, {}, None
            self.look_plan, self.base_yaw = [], None
            self.state, self.state_t = "LOOK", time.time()
            self._super_cancel()                       # the move is not flown on in the new frame
            self.event("frame", "pose frame jumped during an instruction: looking again from here")

    # ------------------------------------------------------------------ flow
    def _begin_main(self, inp):
        self._new_step(inp, first=True)

    def _new_step(self, inp, first=False):
        self.step += 1
        if self.step > self.a.max_steps:
            self.abort(f"the {self.a.max_steps}-step budget was used up without the model calling stop")
            return
        self.turns = self.reselects = self.step_stop_rejects = 0
        self.step_calls = []
        self.refused_calls = set()
        self.turn_lines, self.recalled, self.move, self.node = [], None, None, None
        self._start_look(inp.pose.yaw, "instruction: " + self.instruction if first else f"step {self.step}")

    def _start_look(self, yaw: float, why: str):
        self.base_yaw = float(yaw)
        self.views = {}
        self.layout = view_layout(self.a.views if self._can_turn() else 1)
        self.look_plan = list(self.layout)
        self.settle_t, self.look_t = None, time.time()
        self._to("LOOK", why)

    def _finish(self, inp, why: str):
        p = inp.pose
        self.goal = Goal(np.array([p.t[0], p.t[1], self.alt]), time.time(), "agent")
        self.hold_until = time.time() + self.cfg.mission.hold_s
        self.agent_result = {"stopped_by": why, "steps": self.step, "moves": self.moves_flown,
                             "path_m": round(self.path_m, 2), "model_turns": self.stats["turns"]}
        self._to("HOLD", f"instruction complete ({why})")

    # ---------------------------------------------------------------- LOOK
    def _tick_look(self, inp, sightings):
        p, now = inp.pose, time.time()
        if self.base_yaw is None:                        # after a frame reset
            self._start_look(p.yaw, "looking again")
        name = self.look_plan[0]
        want = wrap_pi(self.base_yaw + math.radians(self.layout[name][0]))
        turning = self._can_turn()
        sp = (self.follower.turn_to(want, self.alt, inp.dt, p.t[:2], p.yaw) if turning
              else self._hold(inp, f"looking ({name})"))
        sp.reason = f"looking {self.layout[name][1]} (view {name})"
        facing = not turning or abs(wrap_pi(p.yaw - want)) < math.radians(6.0)
        timed_out = now - self.look_t > LOOK_TIMEOUT_S
        if facing and self.settle_t is None:
            self.settle_t = now
        f = inp.frame
        ready = (facing and now - self.settle_t >= LOOK_SETTLE_S and f is not None and f.stamp >= self.settle_t
                 and inp.frame_age < 1.0)
        if not ready and not timed_out:
            return sp
        if not ready:                                    # could not face it: take what the camera shows
            if f is None or inp.frame_age > 1.0:
                self.abort("no camera image to look at")
                return sp
            self.event("agent", f"view {name}: heading not reached in {LOOK_TIMEOUT_S:.0f} s; using the current image")
        pose, _gap = self.api.pose_for(f)
        if pose is None:
            if timed_out:
                self.abort("no vehicle pose for the camera image")
            return sp
        self.views[name] = View(name, f.color.copy(), f.depth.copy(), pose, self.api.cam, f.stamp)
        self.look_plan.pop(0)
        self.settle_t, self.look_t = None, now
        if self.look_plan:
            return sp
        colors = {k: v.color for k, v in self.views.items()}
        if self.node is None:
            self.node = self.memory.add(p.t[:2], self.base_yaw, now, colors)
        else:
            self.node.yaw = self.base_yaw
            self.memory.update_views(self.node, colors)
        self._to("THINK", f"place {self.node.id}: {len(self.views)} view(s) taken")
        return sp

    # ---------------------------------------------------------------- THINK
    def _context(self, inp) -> TurnContext:
        snap = inp.costmap.snap if inp.costmap is not None else None
        map_img = render_map(snap, self.memory.nodes, inp.pose.t[:2], self.base_yaw)
        words = {k: w for k, (_deg, w) in self.layout.items()}
        image, tiles = mosaic({k: v.color for k, v in self.views.items()}, map_img, self.recalled, words)
        self.last_mosaic = (image, tiles)
        return TurnContext(self.instruction, image, tiles, dict(self.views), self._tools(), self.step, self.a.max_steps,
                           self.done_lines[-6:], list(self.turn_lines[-5:]), len(self.memory.nodes), self.a.max_step_m,
                           words, self.a.view_crops, self.a.point_crops, self.cfg.vlm.point_mode)

    def _submit_turn(self, inp):
        ctx, policy = self._context(inp), self.policy

        def run(_worker, _req):
            t0 = time.perf_counter()
            turn = policy.turn(ctx)
            d = turn.as_dict()
            call = f"{turn.tool}({turn.view}, {turn.target!r})" if turn.tool in ("move_to", "query_depth") else turn.tool
            return {"kind": "agent_turn", "ok": True, "turn": d, "question": f"agent step {ctx.step}",
                    "answer": turn.error or f"{call}: {turn.thought}",
                    "model_ms": round((time.perf_counter() - t0) * 1000), "done_t": time.time()}
        if self.api.request_call(run, "agent", inp.frame, f"agent step {self.step}"):
            self.pending, self.waiting_vlm = "turn", True

    def _submit_stop_check(self, inp):
        ctx, policy, instruction = self._context(inp), self.policy, self.instruction
        done = list(self.done_lines[-6:])

        def run(_worker, _req):
            r = policy.check_stop(instruction, ctx.image, ctx.view_crops, done)
            return {"kind": "agent_stop", "ok": True, "check": r, "question": "is the instruction complete?",
                    "answer": r["answer"], "model_ms": r["ms"], "done_t": time.time()}
        if self.api.request_call(run, "agent", inp.frame, "stop check"):
            self.pending, self.waiting_vlm = "stop", True
            return True
        return False

    def _tick_think(self, inp, sightings):
        sp = self._hold(inp, "thinking")
        now = time.time()
        if now - self.t_start > self.a.mission_timeout_s:
            self.abort(f"the instruction was not completed within {self.a.mission_timeout_s:.0f} s")
            return sp
        for req, res in sightings:
            if not isinstance(res, dict) or res.get("kind") not in ("agent_turn", "agent_stop"):
                continue
            self.pending = None
            if res["kind"] == "agent_stop":
                self._on_stop_check(inp, res["check"])
            else:
                self._on_turn(inp, res["turn"])
            if self.state != "THINK":
                return sp
        if self.pending is not None:
            if not self.waiting_vlm:                       # the request failed (the base class counted it)
                self.pending = None
            return sp
        if self.want_stop_check:
            self._submit_stop_check(inp)
            return sp
        if self.turns >= self.a.max_turns or self.reselects >= self.a.max_reselects:
            self._give_up_step(inp)
            return sp
        self._submit_turn(inp)
        return sp

    def _give_up_step(self, inp):
        self.failed_steps += 1
        why = f"step {self.step}: no valid move after {self.turns} turn(s), {self.reselects} refused"
        if self.step_stop_rejects:
            self.abort(why + "; the model had called stop and the check disagreed")
        elif self.a.views == 1 and self._can_turn() and self.failed_steps <= 2:
            self.event("agent", why + "; turning left to look elsewhere")
            self.turns = self.reselects = 0
            self.turn_lines = [f"nothing workable was found in the last view; the drone turned 90 deg left, view A is new"]
            self.recalled = None
            self._start_look(wrap_pi(self.base_yaw + math.pi / 2), "looking elsewhere")
        else:
            self.abort(why)

    def _on_turn(self, inp, turn: dict):
        self.turns += 1
        self.stats["turns"] += 1
        self.stats["decide_ms"].append(turn["decide_ms"])
        if turn["point_ms"]:
            self.stats["point_ms"].append(turn["point_ms"])
        self.stats["prompt_tokens_max"] = max(self.stats["prompt_tokens_max"], turn.get("prompt_tokens") or 0)
        self.last_thought = turn["thought"]
        tool, vname, target = turn["tool"], turn["view"], turn["target"]
        if turn["error"]:
            self.stats["invalid"] += 1
            self._line(f"invalid reply: {turn['error']}")
            self._trace(tool=tool or "?", thought=turn["thought"], result=f"invalid: {turn['error']}", ok=False)
            return
        p, s = inp.pose, self.api.safety
        common = dict(home_xy=s.home_xy if s.anchored else None, people_xy=self.api.people_xy(),
                      ground_z=self.cfg.map.ground_z_m, ref_yaw=self.base_yaw)
        if turn["thought"]:
            self.event("thought", turn["thought"])
        call = (tool, vname, target.lower())
        refused_before = call in self.refused_calls
        self.step_calls.append(call)
        if refused_before and tool == "move_to":
            self.reselects += 1
            self._line(f"move_to({vname}, {target!r}) was already refused here: choose another target, view or tool")
            self._trace(tool=tool, view=vname, target=target, thought=turn["thought"], result="repeat of a refused call",
                        ok=False)
            return
        if tool == "stop":
            self._trace(tool="stop", thought=turn["thought"], result="stop requested", ok=True)
            if not self.a.stop_check:
                self._finish(inp, "the model called stop")
            elif self.stop_rejects >= self.a.max_stop_rejects:
                self._finish(inp, f"the model called stop; the check had disagreed {self.stop_rejects} times before")
            else:
                self.want_stop_check = True
            return
        if tool == "recall":
            if turn["node"] <= 0:                          # "0" from a model that left the field unused: the last place
                turn["node"] = max(1, len(self.memory.nodes) - 1)
            image, why = self.memory.recall(turn["node"], vname)
            if image is None:
                self._line(f"recall(place {turn['node']}, view {vname}): {why}")
            else:
                self.recalled = (f"RECALL - place {turn['node']} view {vname}", image)
                self._line(f"recall(place {turn['node']}, view {vname}): shown in the image as RECALL")
            self._trace(tool="recall", node=turn["node"], view=vname, thought=turn["thought"], result=self.turn_lines[-1],
                        ok=image is not None)
            return
        if tool == "look":
            rel, word = LOOK_DIRS[vname]
            self._line(f"look({vname}): the drone turned {abs(rel):.0f} deg ({word}); view A now shows that direction")
            self._trace(tool="look", view=vname, thought=turn["thought"], result=self.turn_lines[-1], ok=True)
            self.recalled = None
            self._start_look(wrap_pi(self.base_yaw + math.radians(rel)), f"look {word}")
            return
        view = self.views[vname]
        pts = [tuple(q) for q in turn["points"]]
        if tool == "query_depth":
            results = query_depth(view, pts, p, self.cfg, inp.costmap, **common)
            self._line(depth_text(vname, target, results))
            self._trace(tool="query_depth", view=vname, target=target, points=turn["points"], thought=turn["thought"],
                        result=self.turn_lines[-1], ok=bool(results))
            return
        # move_to
        there = self._already_there(inp, target)
        if there is not None and self.step_stop_rejects:
            # The model called stop here, the check said no, and the model now asks to fly to the thing the last
            # move arrived at. That the drone is there is a measured fact; that the instruction ends there, the
            # model has now said twice. The refusal below would tell it to call stop, which is no longer offered:
            # the only way on from here was to abort a mission that had reached its goal (seen with Qwen3.8-27B on
            # 24 November 2026, 1.1 m from the box the instruction named).
            self._trace(tool="move_to", view=vname, target=target, thought=turn["thought"],
                        result="already reached; taken as the stop the check had refused", ok=True)
            self._finish(inp, f"the model called stop and then asked for {target!r}, which the drone had reached "
                              "(the stop check had disagreed)")
            return
        if there is not None:
            mv = there
        elif not pts:
            mv = MoveResult(False, f"nothing matching {target!r} is visible in any view" + self._near_last(inp, target),
                            "not_seen")
        else:
            mv = resolve_move(view, pts[0][0], pts[0][1], p, self.cfg, inp.costmap, **common)
            open_way = mv.far or mv.on_ground or (mv.target_range_m or 0.0) >= self.a.max_step_m + self.a.stop_margin_m
            if turn.get("reached_by_place") and is_self_reference(target):
                # nothing called that is in view, and the name is the vehicle itself ("drone", "my position"):
                # the place "to fly to in order to reach the drone" is a guess about nothing (seen 2026-11-13: two
                # 3 m moves "toward 'drone'"). A drone that is in view is pointed at directly and stays a target.
                mv = MoveResult(False, f"{target!r} is the drone itself: name a place or an object to fly toward",
                                "self")
            elif turn.get("reached_by_place") and not open_way:
                # "the place to fly to in order to reach X" must be floor or open distance (at least a full step
                # of it); a nearby surface is the model guessing (it answers with the image centre when X is
                # not in the view at all)
                mv = MoveResult(False, f"nothing matching {target!r} is visible in any view"
                                + self._near_last(inp, target), "not_seen")
        line = f"move_to({vname}, {target!r}) -> {mv.text()}"
        if turn.get("view_asked"):
            line += f" ({target!r} is in view {vname}, not in view {turn['view_asked']})"
        if mv.ok and turn.get("reached_by_place"):
            line += f" (no {target!r} was recognised in view {vname} itself; this is where the way to it seems to be)"
        self._trace(tool="move_to", view=vname, target=target, points=turn["points"], thought=turn["thought"],
                    result=line, ok=mv.ok, move=mv.as_dict())
        if not mv.ok:
            self.reselects += 1
            self.refused_calls.add(call)
            self.stats["refused"][mv.code] = self.stats["refused"].get(mv.code, 0) + 1
            self._line(line)
            return
        self.move, self.move_call = mv, (vname, target, pts[0])
        self.event("agent", line)
        need = self.approve_moves == "all" or (self.approve_moves == "first" and self.moves_flown == 0)
        if need:
            self.approved = None
            self._to("WAIT_APPROVAL", f"move {mv.distance_m:.2f} m toward {target!r}: waiting for the operator")
        else:
            self._start_move(inp)

    def _on_stop_check(self, inp, check: dict):
        self.want_stop_check = False
        self.stats["stop_checks"] += 1
        if check["yes"]:
            self._trace(tool="stop", result="stop check: yes", ok=True)
            self._finish(inp, "the model called stop and the check agreed")
            return
        self.stop_rejects += 1
        self.step_stop_rejects += 1
        self._line("stop -> not accepted: a second look at the views says the instruction is not complete. What it "
                   "names may be farther away, or in another view, than what the drone flew to: point at it again, or "
                   "at the way toward it")
        self._trace(tool="stop", result="stop check: no", ok=False)

    # ---------------------------------------------------------------- WAIT_APPROVAL
    def _tick_wait_approval(self, inp, sightings):
        sp = self._hold(inp, "waiting for approval of the move", face_xy=self.move.goal_xy)
        if self.approved is True:
            self.approved = None
            self._start_move(inp)
        elif self.approved is False:
            self.approved = None
            vname, target, _ = self.move_call
            self.reselects += 1
            self.move = None
            self.turn_lines.append(f"move_to({vname}, {target!r}) -> Reselect: the operator rejected that move")
            self._to("THINK", "move rejected by the operator")
        elif time.time() - self.state_t > 120.0:
            self.abort("the move was not approved within 120 s")
        return sp

    # ---------------------------------------------------------------- MOVE
    def _start_move(self, inp):
        mv, p = self.move, inp.pose
        self.goal = Goal(np.array([mv.goal_xy[0], mv.goal_xy[1], self.alt]), time.time(), "agent")
        self.goal.approach_xy = mv.goal_xy.copy()
        self.plan, self.plan_t, self.plan_fail_since = mv.plan, inp.now, None
        self.move_start, self.blocked_since = (time.time(), p.t[:2].copy()), None
        self._to("MOVE", f"{mv.distance_m:.2f} m toward {self.move_call[1]!r}")

    def _end_move(self, inp, how: str):
        mv, (vname, target, _px) = self.move, self.move_call
        flown = float(np.linalg.norm(inp.pose.t[:2] - self.move_start[1]))
        self.path_m += flown
        self.moves_flown += 1
        text = f"move_to({vname}, {target!r}): flew {flown:.1f} m, {bearing_words(mv.bearing_deg)}"
        if how != "arrived":
            text += f" (ended early: {how})"
        if mv.target_w is not None:
            left = float(np.linalg.norm(inp.pose.t[:2] - mv.target_w[:2]))
            arrived = not mv.on_ground and left <= self._arrive_m()
            # The wording matters to the stop check, which reads these lines: "reached it" is read as arrival;
            # "(arrived: it flies no closer than 0.9 m to things)" was read as not being there (4 of 4 poses).
            text += (f"; the drone reached it (it is now {left:.1f} m from it)" if arrived
                     else f"; the drone is now {left:.1f} m from it")
            self.last_target = (target.lower(), mv.target_w[:2].copy(), arrived)
        else:
            text += (f"; it was farther than the camera measures ({self.cfg.camera.max_depth_m:.0f} m), so it is not "
                     "reached yet")
        self.done_lines.append((self.step, text))
        self.event("agent", text)
        self.failed_steps = 0
        self._new_step(inp)

    def _tick_move(self, inp, sightings):
        if time.time() - self.t_start > self.a.mission_timeout_s:
            self.abort(f"the instruction was not completed within {self.a.mission_timeout_s:.0f} s")
            return self._hold(inp, "time limit")
        return self._super_move(inp)

    def _super_move(self, inp):
        """The accepted move flown by SUPER. The goal's height is the mission altitude for now (mv.target_w holds the
        pointed 3-D point: its height is what a 3-D goal would pass instead)."""
        mv = self.move
        xyz = np.array([mv.goal_xy[0], mv.goal_xy[1], self.alt])
        sp, outcome, why = self._super_fly(inp, xyz, f"move toward {self.move_call[1]!r}")
        limit = 3.0 * (mv.route_m or mv.distance_m) / max(self.cfg.flight.max_speed_m_s, 0.05) + 30.0
        if outcome == "arrived":
            self._end_move(inp, "arrived")
        elif outcome in ("blocked", "failed"):
            self._end_move(inp, f"SUPER: {why}")
        elif not self.api.parked() and time.time() - self.move_start[0] > limit:
            self._end_move(inp, "it took too long")
        return sp

    # ---------------------------------------------------------------- HOLD (end)
    def _tick_hold(self, inp, sightings):
        sp = self._hold(inp, "instruction complete")
        if time.time() >= self.hold_until:
            self.result = {"ok": True, "final_xy": inp.pose.t[:2].round(3).tolist(), **self.agent_result}
            if self.return_home:
                self.goal = Goal(np.array([self.home_xy[0], self.home_xy[1], self.alt]), time.time(), "home")
                self.plan = None
                self._to("RETURN", "instruction complete; returning home")
            else:
                self._to("DONE", f"instruction complete after {self.step} step(s), {self.path_m:.1f} m")
        return sp

    def info(self) -> dict:
        d = super().info()
        med = lambda v: round(float(np.median(v))) if v else None      # noqa: E731
        d["agent"] = {"instruction": self.instruction, "step": self.step, "max_steps": self.a.max_steps,
                      "turns": self.turns, "max_turns": self.a.max_turns, "reselects": self.reselects,
                      "max_reselects": self.a.max_reselects, "views": sorted(self.views), "thought": self.last_thought,
                      "move": None if self.move is None else {**self.move.as_dict(), "view": self.move_call[0],
                                                              "target": self.move_call[1],
                                                              "pixel": [round(v, 1) for v in self.move_call[2]]},
                      "approve_moves": self.approve_moves, "moves": self.moves_flown, "path_m": round(self.path_m, 2),
                      "stop_rejects": self.stop_rejects, "places": [n.as_dict() for n in self.memory.nodes[-12:]],
                      "cached_views": self.memory.cached(), "done": [f"{i}. {t}" for i, t in self.done_lines[-8:]],
                      "this_step": self.turn_lines[-6:], "trace": self.trace[-14:],
                      "tiles": None if self.last_mosaic is None else self.last_mosaic[1],
                      "stats": {"model_turns": self.stats["turns"], "decide_ms_median": med(self.stats["decide_ms"]),
                                "point_ms_median": med(self.stats["point_ms"]), "refused": self.stats["refused"],
                                "invalid": self.stats["invalid"], "stop_checks": self.stats["stop_checks"],
                                "prompt_tokens_max": self.stats["prompt_tokens_max"]}}
        return d
