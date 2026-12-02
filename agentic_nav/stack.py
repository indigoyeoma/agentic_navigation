"""The navigation stack: wires the layers together and runs them at their own rates.

    camera (30 Hz) -> perception thread: YOLO + ByteTrack every frame, 3D map at map.integrate_hz
    control thread (flight.setpoint_hz): costmap -> mission tick -> safety filter -> link
    VLM worker: Molmo2 requests from the mission, answered asynchronously (~1-1.5 s)

Every decision is logged (results/runs/<date>/<time>/*.jsonl, power-cut safe)."""
from __future__ import annotations

import dataclasses
import math
import threading
import time
import traceback
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import numpy as np

from . import actions, durable
from .ask import Asker
from .config import PKG_ROOT
from .geometry import CameraModel
from .mapping import VoxelMap, depth_to_rays
from .mission import TERMINAL, Mission, MissionSpec, TickInput, make_mission
from .planner import build_costmap
from .safety import SafetyFilter, coast_free_distance, coast_speed
from .vlm import Sighting, VlmRequest, VlmWorker


# Missions that fly somewhere: every way to a place is SUPER's, in Track Fly (super_goal.py; follow_person: Track
# Fly's follower, which plans with SUPER too).
FLYING_MISSIONS = ("goto_object", "goto_point", "instruction", "follow_person", "pilot")
# Following a person needs the YOLO person detector and Track Fly's person tracker. Since 1 December 2026 YOLO belongs
# to yolo_fast_livo_UAV and Agentic Navigation is the agent's control only: follow_person is not offered here (its code,
# agentic_nav/follow.py, is kept, and its tests run it by setting NavStack.follow_person_offered on their own stack).
FOLLOW_REFUSED = ("follow_person is not offered in Agentic Navigation (since 1 December 2026): following a person needs "
                  "the YOLO person detector and tracker, which belong to yolo_fast_livo_UAV; use it there")
LIVE_REFUSED = ("live commanding is unavailable: every route is planned by SUPER (in Track Fly), which plans through "
                "space its map has not seen, and commanding with SUPER has not been approved. Missions run in shadow "
                "mode only (computed, checked and shown, never sent)")

class RateMeter:
    def __init__(self):
        self.n, self.t0, self.hz = 0, time.time(), 0.0
        self.ms = 0.0

    def tick(self, ms=None):
        self.n += 1
        if ms is not None:
            self.ms = 0.8 * self.ms + 0.2 * ms if self.ms else ms
        now = time.time()
        if now - self.t0 >= 2.0:
            self.hz = self.n / (now - self.t0)
            self.n, self.t0 = 0, now

    def as_dict(self):
        return {"hz": round(self.hz, 1), "ms": round(self.ms, 2)}


class NavStack:
    def __init__(self, cfg, source, link, backend=None, detector=None, tracker=None, run_root=None,
                 record=False, tag="run", lidar=None, drone_console=None):
        self.cfg, self.source, self.link = cfg, source, link
        self.detector, self.tracker = detector, tracker
        self.lidar = lidar                       # lidar.RosLidarSource / BagLidarSource, or None (--lidar)
        self.drone_console = drone_console       # drone_console.DroneConsoleMonitor, or None
        self.lidar_check = None
        self.lidar_note = "off"
        # The spine (agentic_nav/spine.py): Track Fly's validated pose, LiDAR and person tracker, when the link
        # is one (--link spine). Its world-frame LiDAR scans are the map's second sensor unless another was given.
        self.spine = getattr(link, "spine", None)
        if self.spine is not None and lidar is None and cfg.spine.lidar:
            from .spine import SpineLidar
            self.lidar = lidar = SpineLidar(self.spine)
        self.control_error = None                # (time, text) of the last exception in the control loop
        self.people_unmarked = 0                 # sensor returns on people kept out of the static map
        self._pending_resets: list = []          # estimator resets heard, applied at the next control tick
        self.frame_resets = 0                    # pose-frame jumps (estimator resets) handled
        self._speed = 0.0                        # the vehicle's horizontal speed, from consecutive poses
        self._last_xy = None
        self._ground_applied = None
        if lidar is not None and not getattr(lidar, "world_frame", False):
            from .lidar import GroundCheck, LidarMount
            self.lidar_mount = LidarMount.from_cfg(cfg.lidar)
            self.lidar_check = GroundCheck(self.lidar_mount, cfg.lidar.ground_tol_deg, roll_deg=cfg.lidar.mount_roll_deg,
                                           gravity_tol_deg=cfg.lidar.gravity_tol_deg)
        self.map = VoxelMap(cfg.map)
        self.safety = SafetyFilter(cfg)
        if self.lidar is not None and cfg.map.forget_after_s > 0:
            self.map.enable_forgetting(cfg.map.forget_after_s)      # only with a 360-degree sensor (mapping.py)
        from .reflex import Reflex
        self.reflex = Reflex(cfg, on_event=self._reflex_event)
        self.cam: CameraModel | None = None
        self.backend = backend
        self.vlm = VlmWorker(backend, lambda: self.cam, cfg.vlm, cfg.camera, self._on_vlm, ground_z=cfg.map.ground_z_m,
                             min_height=cfg.map.obstacle_min_height_m) if backend else None
        self.mission: Mission | None = None
        self.costmap = None
        self._cm_key = None
        self.last_setpoint = None
        self.last_safety = None
        self.sent = False
        self.coast = None                        # the coast guard's speed caps for the latest setpoint
        self._summary_lock = threading.Lock()    # the control loop and an operator's stop both write summary.json
        self.tick_gaps = {"max_s": 0.0, "over_3_periods": 0, "last_long": None}
        self.engaged = False                     # a setpoint of the current mission reached the autopilot
        self.disengaged = None                   # why commanding stopped for good (pilot took over), or None
        self._frame_poses: OrderedDict = OrderedDict()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.rates = {k: RateMeter() for k in ("perception", "detector", "map", "control", "costmap", "lidar")}
        self.perception_note = "starting"
        self.last_dets = None
        self.last_sighting: Sighting | None = None
        self.last_answer = None
        stamp = datetime.now()
        root = Path(run_root) if run_root else PKG_ROOT / "results" / "runs"
        self.run_dir = root / stamp.strftime("%Y%m%d") / f"{stamp.strftime('%H%M%S')}_{tag}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        durable.write_json(self.run_dir / "config.json", cfg.as_dict())
        self.events = durable.JsonlLog(self.run_dir / "events.jsonl", fsync_s=0.0)
        self.ticks = durable.JsonlLog(self.run_dir / "ticks.jsonl", fsync_s=2.0)
        self.sightings_log = durable.JsonlLog(self.run_dir / "sightings.jsonl", fsync_s=0.0)
        self._last_tick_log = 0.0
        self.recorder = None
        self._want_record = record
        self.trajectory: list = []               # (t, x, y, z, yaw) at ~5 Hz
        self.threads = []
        self.action = None                       # what the stack wants the drone to do now (actions.describe)
        self.action_log = actions.ActionLog()
        self.vlm_view = None                     # (request, result, time): the frame Molmo2 last answered about
        self._obj_grid, self._obj_key = None, None
        self.bench = None                        # bench.BenchLeveler: the parked drone's pose from the floor (link none)
        self.support_cells = 0                   # cells of the surface a parked drone stands on, left out of the last plan
        self._held_since = None                  # continuous safety holds while flying a leg (watchdog)
        self._molmo_ok = (0.0, None)
        self.asker = Asker(self)                 # operator questions (console "Ask Molmo2"): agentic_nav/ask.py

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        t_end = time.time() + 20
        while self.source.K is None and time.time() < t_end:
            time.sleep(0.05)
        if self.source.K is None:
            raise RuntimeError("camera intrinsics unavailable")
        self.cam = CameraModel.from_cfg(self.source.K, self.cfg.camera)
        if self._want_record:
            from .recorder import Recorder
            self.recorder = Recorder(self.run_dir / "recording", self.source.K, self.cfg.record.hz,
                                     {"camera_cfg": self.cfg.camera.__dict__})
        lp = self.link.latest_pose()
        if lp is not None:
            self.map.recenter(lp.t[:2], force=True)
            self.safety.set_home(lp.t[:2])       # the geofence's anchor: once, here (or at the first pose)
        if hasattr(self.link, "reset_listeners"):
            self.link.reset_listeners.append(self._on_frame_reset)
        loops = [(self._perception_loop, "perception"), (self._control_loop, "control")]
        if self.lidar is not None:
            loops.append((self._lidar_loop, "lidar"))
        if (self.link.kind == "none" and hasattr(self.link, "set_pose") and self.cfg.link.bench_autolevel
                and self.source.name in ("ros", "realsense")):
            from .bench import BenchLeveler
            self.bench = BenchLeveler(self.link, self.cam, self.cfg.map.ground_z_m, on_change=self._on_bench_pose)
            loops.append((self._bench_loop, "bench"))
        for fn, name in loops:
            th = threading.Thread(target=fn, daemon=True, name=name)
            th.start()
            self.threads.append(th)
        self.log_event({"t": time.time(), "kind": "stack", "msg": f"started: link {self.link.kind}/{self.link.mode}, "
                        f"source {self.source.name}, detector {'on' if self.detector else 'off'}, "
                        f"VLM {'on' if self.vlm else 'off'}, LiDAR {self.lidar.name if self.lidar else 'off'}"})
        return self

    def stop(self):
        if self.mission is not None and self.mission.state not in TERMINAL:
            self.mission.abort("stack stopped")
            self._write_summary()
        self._stop.set()
        for th in self.threads:
            th.join(timeout=3)
        if self.vlm:
            self.vlm.stop()
        if self.recorder:
            self.recorder.close()
        for log in (self.events, self.ticks, self.sightings_log, self.asker.log):
            log.close()

    # ------------------------------------------------------------------ logging
    def log_event(self, e: dict):
        self.events.write(e)

    def log_sighting(self, s: Sighting, state: str):
        self.sightings_log.write({"state": state, **s.as_dict()})

    # ------------------------------------------------------------------ mission API
    follow_person_offered = False                # see FOLLOW_REFUSED

    def start_mission(self, spec: MissionSpec) -> Mission:
        if spec.type == "follow_person" and not self.follow_person_offered:
            raise RuntimeError(FOLLOW_REFUSED)
        if self.mission is not None and self.mission.state not in TERMINAL:
            raise RuntimeError(f"a mission is running ({self.mission.state}); stop it first")
        needs_vlm = spec.type in ("goto_object", "survey", "instruction", "pilot") or (spec.type == "follow_person"
                                                                                and bool(spec.target.strip()))
        if needs_vlm and self.vlm is None:
            raise RuntimeError("this mission needs the model (no VLM backend configured)")
        if needs_vlm and not self.vlm.ready():
            raise RuntimeError("the Qwen server is not ready (start it: bash scripts/qwen_server.sh 27b)"
                               if self.cfg.vlm.backend == "qwen" else
                               "the Molmo2 server is not ready (start it: bash scripts/molmo_vllm.sh)")
        if spec.type == "follow_person" and self.spine is None:
            raise RuntimeError("follow_person needs Track Fly's person tracker (start with --link spine)")
        if spec.type in FLYING_MISSIONS and self.spine is None:
            raise RuntimeError(f"{spec.type} needs Track Fly: every way to a place is planned by SUPER in Track Fly "
                               "(start the stack with start_agentic_nav.sh, or --link spine)")
        if spec.type in FLYING_MISSIONS and getattr(self.link, "mode", None) == "live":
            raise RuntimeError(LIVE_REFUSED)
        seed = None
        if spec.from_ask is not None:                     # console "Fly this route" on an operator question's answer
            if spec.type == "goto_object":
                seed = self.asker.seed_for(spec.from_ask)     # None when too old: the mission searches as usual
            elif spec.type == "goto_point":
                xy, pose = self.asker.point_for(spec.from_ask), self.link.latest_pose()
                if xy is None or pose is None:
                    raise RuntimeError("that answer has no point to fly to any more (or there is no pose yet); ask again")
                spec.point_xy = [round(float(xy[0] - pose.t[0]), 3), round(float(xy[1] - pose.t[1]), 3)]
        if self.tracker is not None:
            self.tracker.unlock()
        self.engaged, self.disengaged = False, None
        m = make_mission(spec, self.cfg, self, seed=seed)
        self.mission = m
        m.event("mission", f"start {spec.type}: {spec.as_dict()}"
                + (" (starts from the operator question's sighting)" if seed is not None else ""))
        return m

    def ask(self, question: str, standoff_m=None, altitude_m=None) -> dict:
        """An operator question from the console (agentic_nav/ask.py): navigation questions get the exact commands."""
        return self.asker.submit(question, standoff_m, altitude_m)

    def stop_mission(self, reason="stopped by operator"):
        if self.mission is not None:
            self.mission.abort(reason)
            self._write_summary()

    def request_locate(self, target, frame, crops, prefer, tag) -> bool:
        pose, gap = self._pose_for(frame)
        if pose is None:
            return False
        return self.vlm.submit(VlmRequest("locate", target, frame, pose, gap, crops, prefer, tag))

    def request_ask(self, question, frame, tag="", max_tokens=96) -> bool:
        """A question about the image: needs no pose (only pointing is lifted to 3D), so it also works before the
        drone's pose arrives, e.g. to check Molmo2 from the console."""
        if self.vlm is None:
            return False
        pose, gap = self._pose_for(frame)
        return self.vlm.submit(VlmRequest("ask", question, frame, pose, gap, 0, None, tag, max_tokens))

    def command(self, text: str, **spec_kw) -> dict:
        """One sentence from the operator -> one skill of the closed list (agent/router.py) -> that mission.
        hold stops the running mission; return_home is a goto_point to the geofence's anchor."""
        from .agent.router import route
        chooser = None
        if self.vlm is not None and self.molmo_ready():
            pol = self.agent_policy()
            chooser = getattr(pol, "choose", None)
        r = route(text, chooser)
        if r.skill == "hold":
            self.stop_mission("hold (operator command)")
            return {"route": r.as_dict(), "mission": None}
        if r.skill == "return_home":
            pose = self.link.latest_pose()
            if pose is None or not self.safety.anchored:
                raise RuntimeError("no pose or no home yet: cannot fly home")
            d = self.safety.home_xy - pose.t[:2]
            spec = MissionSpec(type="goto_point", point_xy=[float(d[0]), float(d[1])], return_home=False, **spec_kw)
        elif r.skill == "survey":
            spec = MissionSpec(type="survey", **spec_kw)
        elif r.skill == "instruction":
            spec = MissionSpec(type="instruction", instruction=r.instruction, **spec_kw)
        else:
            spec = MissionSpec(type=r.skill, target=r.target, **spec_kw)
        self.log_event({"t": time.time(), "kind": "command", "msg": f"{text!r} -> {r.skill} ({r.how}: {r.why})"})
        m = self.start_mission(spec)
        return {"route": r.as_dict(), "mission": m.info()}

    def request_call(self, fn, tag, frame, what="") -> bool:
        """Run fn(worker, request) on Molmo2's thread when it is free (several requests in a row count as one
        turn: the agent's decide-then-point). The result, a plain dict, is delivered to the mission."""
        if self.vlm is None or frame is None:
            return False
        return self.vlm.submit(VlmRequest("call", what, frame, None, 0.0, 0, None, tag, fn=fn)) is True

    def agent_policy(self):
        """The model side of the instruction harness (agent/policy.py); a test may set stack.policy itself."""
        if getattr(self, "policy", None) is None:
            from .vlm import make_policy
            self.policy = make_policy(self.backend, self.cfg.vlm)      # None: the simulator's stand-in cannot choose tools
        return self.policy

    def pilot_model(self):
        """The pilot mission's model client (agentic_nav/pilot.py): the Qwen server only; a test may set
        stack.pilot_client itself."""
        if getattr(self, "pilot_client", None) is None:
            if self.backend is None or getattr(self.backend, "name", "") != "qwen":
                return None
            from .pilot import PilotModel
            self.pilot_client = PilotModel(self.backend, self.cfg.pilot.thought_chars, self.cfg.pilot.model_timeout_s)
        return self.pilot_client

    def pose_for(self, frame):
        """(vehicle pose when the frame was taken, gap in s), or (None, gap)."""
        return self._pose_for(frame)

    def people_xy(self) -> list:
        """World xy of the people Track Fly ranges right now, and the followed person's last estimate for a while
        after they were lost (none without the spine)."""
        return self.spine.people_xy(lost_keep_s=self.cfg.spine.lost_keepout_s) if self.spine is not None else []

    def _unmark_people(self, pts, hit, stamp):
        """Returns on people are not obstacles of the static map. The voxel map has no notion of time: a walking
        person integrated as a surface leaves a trail of occupied cells until other rays happen to cross them, and
        a follower behind them flies along exactly that trail (simulated: the gate held 95 times and the person was
        lost). People are kept away from by the gate's keep-out instead, which follows them. Track Fly did the same
        for its trajectory planner's map. Without the spine, or with nobody measured, nothing changes."""
        if self.spine is None or not len(pts):
            return hit
        people = self.spine.people_for_map(stamp, self.cfg.spine.person_unmark_m)
        if not people:
            return hit
        xy = np.array([q for q, _ in people], float)
        r2 = np.array([r * r for _, r in people], float)
        p = np.asarray(pts)
        d2 = ((p[:, None, :2] - xy[None, :, :]) ** 2).sum(-1)
        on = (d2 < r2[None, :]).any(1) & (p[:, 2] < self.cfg.map.ground_z_m + 2.3)
        n = int(np.count_nonzero(hit & on))
        if not n:
            return hit
        self.people_unmarked += n
        return hit & ~on

    def tracker_lock(self, seq, u, v):
        return self.tracker.lock_at(seq, u, v) if self.tracker else None

    def tracker_locked(self):
        return self.tracker.locked_id if self.tracker else None

    def tracker_target_world(self):
        return self.tracker.target_world(max_age_s=0.5) if self.tracker else None

    def set_home(self, xy, force: bool = False):
        """Anchor the geofence. A mission starting does not move it (it is anchored where the stack first knew
        its position); the operator can re-anchor it (console "Home here")."""
        if self.safety.set_home(xy, force=force) and force:
            self.log_event({"t": time.time(), "kind": "home", "msg": f"geofence re-anchored at {np.round(xy, 2).tolist()}"})

    def rehome(self):
        pose = self.link.latest_pose()
        if pose is None:
            raise RuntimeError("no pose: the geofence cannot be anchored")
        if self.mission is not None and self.mission.state not in TERMINAL:
            raise RuntimeError("a mission is running; stop it before moving the geofence")
        self.set_home(pose.t[:2], force=True)
        return self.safety.home_xy.round(3).tolist()

    # ------------------------------------------------------------------ the pose frame jumped
    def _on_frame_reset(self, reset, status):
        """The autopilot's estimator reset (or the LiDAR odometry restarted), heard on the spine's ROS thread. The
        map is cleared at once (its own lock; every update made in the old frame is dropped by the map's epoch),
        and the rest waits for the control loop's next tick, which is the only thread that changes the mission:
        changing its goal and route here could happen in the middle of its tick."""
        self.map.clear()
        with self._lock:
            self._frame_poses.clear()
            self._pending_resets.append((reset, status))

    def _apply_frame_resets(self):
        with self._lock:
            pending, self._pending_resets = self._pending_resets, []
        for reset, status in pending:
            self._apply_frame_reset(reset, status)

    def _apply_frame_reset(self, reset, status):
        """Poses now live in a new frame. Everything built in the old one is dropped or carried over. The map is
        rebuilt from the next frames; the geofence anchor and the running mission's world points move with the
        frame when the reset says how (Track Fly's adapter measures it); when it does not, the mission ends and the
        fence is anchored anew."""
        from .spine import reframe_xy
        self.frame_resets += 1
        self.map.clear()
        with self._lock:
            self._frame_poses.clear()
        self._obj_grid = self._obj_key = None
        self.last_sighting = None
        self._last_xy = None
        kind = ((status.get("odometry") or {}).get("last_reset") or {}).get("kind") or "unknown"
        m = self.mission
        active = m is not None and m.state not in TERMINAL
        if reset is not None:
            fn = lambda p: reframe_xy(p, reset)           # noqa: E731
            self.safety.reframe_home(fn)
            if active:
                try:
                    m.on_frame_reset(fn)
                except Exception as exc:
                    m.abort(f"pose frame jumped ({kind}) and the mission could not be carried over: {exc}")
            msg = f"pose frame jumped ({kind}): map cleared, geofence and mission moved with the frame"
        else:
            self.safety.anchored = False                  # anchored again at the next pose
            self.safety.last_sent = None
            if active:
                m.abort(f"pose frame jumped ({kind}) by an unknown amount: goals no longer mean anything")
            msg = f"pose frame jumped ({kind}) by an unknown amount: map cleared, geofence anchored anew"
        self.log_event({"t": time.time(), "kind": "frame_reset", "msg": msg})

    def _update_speed(self, pose):
        """The vehicle's horizontal speed, for the gate's stopping distance: over at least 0.1 s of pose time (poses
        33 ms apart with a few ms of stamp jitter would make it jump), and a jump no vehicle of this kind makes
        (over 15 m/s: a glitch in the pose stream) is ignored."""
        last = self._last_xy
        if last is not None and pose.stamp - last[0] < 0.1:
            return
        if last is not None and pose.stamp - last[0] <= 1.0:
            v = float(np.linalg.norm(pose.t[:2] - last[1])) / (pose.stamp - last[0])
            if v < 15.0:
                self._speed = 0.5 * self._speed + 0.5 * v
        self._last_xy = (pose.stamp, pose.t[:2].copy())

    def _update_ground(self):
        """The ground height the LiDAR measures (Track Fly) replaces the configured one while it is fresh: the
        autopilot's z = 0 is where its estimator started, not the ground under the vehicle now."""
        if self.spine is None or not self.cfg.spine.use_ground:
            return
        z = self.spine.ground_z()
        if z is None:
            return
        step = self.cfg.spine.ground_step_m
        # Hysteresis on the measured value, not on its rounding: a ground at -0.925 m (measured live, +-6 mm from
        # scan to scan) would otherwise flip between the -0.90 and -0.95 bands and rebuild the costmap each time.
        if self._ground_applied is None or abs(z - self._ground_applied) >= step:
            z = round(z / step) * step
            self._ground_applied = z
            self.cfg.map.ground_z_m = float(z)
            if self.vlm is not None:
                self.vlm.ground_z = float(z)
            self._cm_key = None

    def object_grid(self):
        """All-heights obstacle footprints (for stand-offs from an object's edge); rebuilt when the map changed."""
        if not self.map.n_integrated:
            return None
        key = (self.map.epoch, self.map.n_integrated)
        if self._obj_key != key:
            self._obj_grid, self._obj_key = self.map.object_snapshot(), key
        return self._obj_grid

    HOLD_ABORT_S = 20.0

    def _watchdog(self, now, res):
        """A flight leg the safety filter keeps holding for HOLD_ABORT_S makes no progress: end the mission with the
        reason instead of hovering there silently (only where the stack commands a vehicle)."""
        m = self.mission
        if m is None or m.state not in ("APPROACH", "RETURN", "MOVE") or self.link.mode not in ("sitl", "live") or not res.held:
            self._held_since = None
            return
        if self._held_since is None:
            self._held_since = now
        elif now - self._held_since > self.HOLD_ABORT_S:
            m.abort(f"no progress: the safety filter held the drone for {self.HOLD_ABORT_S:.0f} s ({'; '.join(res.reasons)})")
            self._held_since = None

    def _check_takeover(self, st: dict):
        """Once this mission's setpoints have reached the autopilot, a mode other than GUIDED or a disarm
        means the pilot (or an autopilot failsafe: RTL, LAND, ...) has taken over. The mission is aborted
        and nothing more is sent until the operator starts a new mission, so switching back to GUIDED
        never makes the drone resume a mission or fly back to an old hold point."""
        if not self.engaged or self.disengaged is not None or not self.link.may_command:
            return
        m = self.mission
        if m is not None and m.state in ("TAKEOFF", "LAND"):
            return                               # the mission itself changed the mode (simulators only)
        mode, armed = st.get("mode"), st.get("armed")
        why = "disarmed" if armed is False else (f"mode {mode}" if mode not in (None, "GUIDED") else None)
        foreign = st.get("foreign_setpoint_s_ago")
        if why is None and foreign is not None and foreign < 1.0:
            why = f"another node published on {st.get('foreign_setpoint_topic')}, e.g. the console's drive pad"
        if why is None:
            return
        active = m is not None and m.state not in TERMINAL
        self.disengaged = f"pilot took over ({why})" if active else f"{why} after the mission ended"
        self.log_event({"t": time.time(), "kind": "takeover", "msg": f"{self.disengaged}: agentic_nav stopped commanding"})
        self.link.release()
        if active:
            m.abort(f"{self.disengaged}; agentic_nav stopped commanding")

    def _on_vlm(self, req, res):
        if req.kind == "call" and req.ask_id is not None:          # an operator question: never mission input
            rec = self.asker.on_result(req, res)
            self.vlm_view = (req, rec if rec is not None else res, time.time())
            s = res.get("sighting") if isinstance(res, dict) else None
            if isinstance(s, Sighting) and any(w is not None for w in s.world):
                self.last_sighting = s
            return
        self.vlm_view = (req, res, time.time())
        if isinstance(res, Sighting):
            self.last_sighting = res
        else:
            self.last_answer = res
        if self.mission is not None and req.tag != "console":     # operator questions are not mission input
            self.mission.deliver(req, res)

    # ------------------------------------------------------------------ bench (link none)
    def _bench_loop(self):
        """BenchLeveler: one floor fit every few seconds on the newest frame, at the lowest priority."""
        seq = -1
        while not self._stop.is_set():
            if not self.bench.due():
                self._stop.wait(0.2)
                continue
            f = self.source.wait_newer(seq, timeout=0.5)
            if f is None or f.depth is None:
                continue
            seq = f.seq
            try:
                self.bench.update(f.depth, f.K or self.source.K)
            except Exception:
                traceback.print_exc()

    def _on_bench_pose(self, pose, text):
        """The bench pose changed: everything mapped with the old one is wrong. The pose is already set, so clearing
        now (epoch + 1) drops any rays still being computed with the old pose (VoxelMap.integrate's epoch)."""
        self.map.clear()
        with self._lock:
            self._frame_poses.clear()
        self.map.recenter(pose.t[:2], force=True)
        self.log_event({"t": time.time(), "kind": "bench", "msg": text})

    def flight_z(self, pose) -> float:
        """The height whose flight band the stack plans in: the drone's own, except on the bench (link none), where
        the parked drone plans at the altitude it would fly: the running mission's, else flight.altitude_m. (The
        console's answers use the same band.)"""
        if self.parked():
            m = self.mission
            return float(m.alt) if m is not None and m.state not in TERMINAL else float(self.cfg.flight.altitude_m)
        return float(pose.t[2])

    def parked(self) -> bool:
        """The vehicle is not flying and nothing will make it: the bench (link none), or the spine link with the
        vehicle disarmed (on the bench, or carried by hand with the LiDAR odometry as its pose). Missions then
        plan at the altitude they would fly, and everything is display only."""
        if self.link.kind == "none":
            return True
        return self.link.kind == "spine" and not self.link.state().get("armed")

    def flight_snapshot(self, alt: float, pose=None):
        """The flight-band snapshot at altitude alt. While the drone is on the ground (link state 'landed': always on
        the bench) the surface it stands on is left out (VoxelMap.support_mask): it takes off vertically from it."""
        snap = self.map.snapshot(alt)
        pose = pose if pose is not None else self.link.latest_pose()
        n = 0
        if pose is not None and self.link.state().get("landed"):
            m = self.map.support_mask(snap, pose.t)
            if m is not None:
                n = int(np.count_nonzero(m & snap.occupied))
                snap = dataclasses.replace(snap, occupied=snap.occupied & ~m)
        self.support_cells = n
        return snap

    def _pose_for(self, frame):
        if frame.pose is not None:
            return frame.pose, 0.0
        with self._lock:
            hit = self._frame_poses.get(frame.seq)
        if hit is not None:
            return hit
        pose, gap = self.link.pose_at(frame.stamp)
        if pose is None or gap > self.cfg.safety.pose_timeout_s:
            return None, gap
        return pose, gap

    # ------------------------------------------------------------------ perception
    def _perception_loop(self):
        seq = -1
        last_map = 0.0
        grid_uv = None
        stride = self.cfg.map.pixel_stride
        while not self._stop.is_set():
            f = self.source.wait_newer(seq, timeout=0.5)
            if f is None:
                self.perception_note = "no camera frames"
                continue
            seq = f.seq
            t0 = time.perf_counter()
            epoch = self.map.epoch                 # read before the pose: see _on_bench_pose
            pose, gap = (f.pose, 0.0) if f.pose is not None else self.link.pose_at(f.stamp)
            if pose is None or gap > self.cfg.safety.pose_timeout_s:
                self.perception_note = f"no pose for the frame (gap {gap:.2f} s)"
                pose = None
            else:
                self.perception_note = "ok"
                with self._lock:
                    self._frame_poses[f.seq] = (pose, gap)
                    while len(self._frame_poses) > 150:
                        self._frame_poses.popitem(last=False)
            if self.detector is not None:
                td = time.perf_counter()
                dets = self.detector.detect(f.color)
                self.last_dets = (f.seq, dets)
                if self.tracker is not None:
                    self.tracker.update(dets, f, pose, self.cam)
                self.rates["detector"].tick((time.perf_counter() - td) * 1000)
            if pose is not None and f.stamp - last_map >= 1.0 / self.cfg.map.integrate_hz:
                last_map = f.stamp
                tm = time.perf_counter()
                self.map.recenter(pose.t[:2])
                if grid_uv is None:
                    vs, us = np.mgrid[stride // 2:f.depth.shape[0]:stride, stride // 2:f.depth.shape[1]:stride]
                    grid_uv = (us.ravel().astype(np.float32), vs.ravel().astype(np.float32))
                pts, hit, origin = depth_to_rays(f.depth, self.cam, pose, stride, self.cfg.camera.min_depth_m,
                                                 self.cfg.camera.max_depth_m, grid_uv)
                hit = self._unmark_people(pts, hit, f.stamp)
                self.map.integrate(pts, hit, origin, f.stamp, epoch=epoch)
                self.rates["map"].tick((time.perf_counter() - tm) * 1000)
            if self.recorder is not None and pose is not None:     # frames without a pose cannot be replayed
                self.recorder.offer(f, pose)
            self.rates["perception"].tick((time.perf_counter() - t0) * 1000)

    def _lidar_loop(self):
        """MID-360 clouds -> the same voxel map as the depth camera, at lidar.integrate_hz, posed at mid-scan."""
        from .lidar import lidar_rays
        lc = self.cfg.lidar
        seq, last = -1, 0.0
        while not self._stop.is_set():
            c = self.lidar.wait_newer(seq, timeout=0.5)
            if c is None:
                self.lidar_note = "no LiDAR clouds"
                continue
            seq = c.seq
            if getattr(self.lidar, "world_frame", False):
                self._integrate_world_cloud(c)
                continue
            if c.stamp - last < 1.0 / lc.integrate_hz - 0.01:     # the margin: real scans are 99.98 ms apart, so an
                continue                                          # exact 5 Hz gate would take every third scan
            t0 = time.perf_counter()
            epoch = self.map.epoch
            pose, gap = self.link.pose_at(c.stamp + lc.scan_s / 2)
            if pose is None or gap > lc.max_pose_gap_s:
                self.lidar_note = "no pose for the cloud" + ("" if pose is None else f" (gap {gap:.2f} s)")
                continue
            status = self.lidar_check.update(c.xyz, pose, gravity=self.lidar.gravity())
            if lc.require_level_ground and status != "ok":
                self.lidar_note = f"not integrated: {self.lidar_check.reason}"
                continue
            last = c.stamp
            self.map.recenter(pose.t[:2])
            pts, hit, origin = lidar_rays(c.xyz, pose, self.lidar_mount, lc.min_range_m, lc.max_range_m, lc.max_points)
            hit = self._unmark_people(pts, hit, c.stamp)
            self.map.integrate(pts, hit, origin, c.stamp, epoch=epoch)
            self.map.forget()
            self.lidar_note = f"integrating ({self.lidar_check.status})"
            self.rates["lidar"].tick((time.perf_counter() - t0) * 1000)

    def _integrate_world_cloud(self, c):
        """A scan Track Fly already moved into the world frame (each point with the vehicle pose at its own
        time): no pose lookup, no mount. Guards: the pose must be healthy, and the scan must not claim the
        ground is above the vehicle (a wrong mount would)."""
        from .spine import world_cloud_rays
        sc = self.cfg.spine
        last = getattr(self, "_wc_last", 0.0)
        if c.stamp - last < 1.0 / sc.lidar_integrate_hz - 0.01:
            return
        ok, why = self.link.pose_health() if hasattr(self.link, "pose_health") else (True, "")
        if not ok:
            self.lidar_note = f"not integrated: {why}"
            return
        pose = self.link.latest_pose()
        g = self.spine.ground_z() if self.spine is not None else None
        if pose is not None and g is not None and g > pose.t[2] + 0.2:
            self.lidar_note = (f"not integrated: the LiDAR puts the ground {g - pose.t[2]:.1f} m above the vehicle "
                               "(check the LiDAR mount in vehicle_mounts.yaml)")
            return
        t0 = time.perf_counter()
        epoch = self.map.epoch
        self._wc_last = c.stamp
        self.map.recenter(c.origin[:2])
        pts, hit, origin = world_cloud_rays(c, sc.lidar_max_range_m, sc.lidar_max_points)
        if len(pts):
            hit = self._unmark_people(pts, hit, c.stamp)
            self.map.integrate(pts, hit, origin, c.stamp, epoch=epoch)
        self.map.forget()
        self.lidar_note = "integrating (world-frame scans from Track Fly)"
        self.rates["lidar"].tick((time.perf_counter() - t0) * 1000)

    # ------------------------------------------------------------------ control
    def _current_costmap(self, pose):
        z = self.flight_z(pose)
        key = (self.map.epoch, self.map.n_integrated, round(z / 0.2))
        if key != self._cm_key:
            t0 = time.perf_counter()
            self.costmap = build_costmap(self.flight_snapshot(z, pose), self.cfg.planner)
            self._cm_key = key
            self.rates["costmap"].tick((time.perf_counter() - t0) * 1000)
        return self.costmap

    def _control_loop(self):
        period = 1.0 / self.cfg.flight.setpoint_hz
        next_t = time.time()
        self._last_traj = 0.0
        last_start = None
        while not self._stop.is_set():
            next_t += period
            t0 = time.perf_counter()
            if last_start is not None:
                # how regular the loop is: a live velocity link brakes after link.stall_brake_s without a setpoint
                gap = t0 - last_start
                self.tick_gaps["max_s"] = max(self.tick_gaps["max_s"], gap)
                if gap > 3 * period:
                    self.tick_gaps["over_3_periods"] += 1
                    self.tick_gaps["last_long"] = (round(time.time(), 2), round(gap, 3))
            last_start = t0
            try:
                self._control_tick(time.time(), period)
            except Exception as exc:
                # The loop must outlive any fault in it, and say so: a silent death would leave the last
                # setpoint standing and every rate on the console frozen at its last value.
                text = f"{type(exc).__name__}: {exc}"
                if self.control_error is None or self.control_error[1] != text:
                    traceback.print_exc()
                    self.log_event({"t": time.time(), "kind": "control_error", "msg": f"control loop error: {text}"})
                self.control_error = (time.time(), text)
                self.sent = False
                try:
                    self.link.idle()                 # a velocity interface stops the vehicle now
                except Exception:
                    traceback.print_exc()
                m = self.mission
                if m is not None and m.state not in TERMINAL:
                    m.abort(f"control loop error: {text}")
            self.rates["control"].tick((time.perf_counter() - t0) * 1000)
            delay = next_t - time.time()
            if delay > 0:
                self._stop.wait(delay)
            else:
                next_t = time.time()

    def _control_tick(self, now, period):
        if self._pending_resets:
            self._apply_frame_resets()
        pose = self.link.latest_pose()
        pose_age = now - pose.stamp if pose is not None else math.inf
        if pose is not None and not self.safety.anchored:
            self.safety.set_home(pose.t[:2])            # the first pose anchors the geofence
        if pose is not None:
            self._update_speed(pose)
        self._update_ground()
        frame = self.source.latest()
        frame_age = now - frame.stamp if frame is not None else math.inf
        cm = self._current_costmap(pose) if (pose is not None and self.map.n_integrated) else None
        map_age = now - self.map.stamp if self.map.n_integrated else math.inf
        st = self.link.state()
        self._check_takeover(st)
        sp, res = None, None
        if self.mission is not None:
            inp = TickInput(now, period, pose, pose_age, frame, frame_age, cm, st)
            try:
                sp = self.mission.tick(inp)
            except Exception as exc:
                traceback.print_exc()
                self.mission.abort(f"mission error: {type(exc).__name__}: {exc}")
                sp = None
            airborne = self.parked() or (bool(st.get("armed")) and pose is not None and pose.t[2] > 0.3)
            pose_ok = self.link.pose_health() if hasattr(self.link, "pose_health") else (True, "")
            people = self.people_xy()
            # the reflex: while the mission holds a point (the model is thinking), step out of the way of what comes
            # closer and come back afterwards. Its setpoints go through the gate like the mission's.
            flying = airborne and self.mission.state not in ("INIT", "TAKEOFF", "LAND", *TERMINAL)
            if flying:
                sp = self.reflex.apply(sp, pose, cm, now, period, people_xy=people,
                                       home_xy=self.safety.home_xy if self.safety.anchored else None,
                                       fence_radius_m=self.cfg.geofence.radius_m)
            else:
                self.reflex.apply(None, None, None, now, period)
            res = self.safety.apply(sp, pose, pose_age, frame_age, cm, map_age, airborne, pose_ok=pose_ok,
                                    speed_m_s=self._speed, people_xy=people)
            self._watchdog(now, res)
            if res.held and pose is not None and sp is not None and res.setpoint is not None:
                if self.reflex.active:
                    self.reflex.on_held(pose.t[:2])       # the mission's hold point stays: the reflex returns to it
                else:
                    self.mission.follower.reset(pose.t[:2], res.setpoint.yaw)
            if res.setpoint is not None:
                limits = self._coast_limits(pose, res.setpoint, cm, people)
                self.coast = limits
                self.sent = (self.disengaged is None
                             and self.link.send_setpoint(res.setpoint.xyz, res.setpoint.yaw, limits=limits))
                self.engaged = self.engaged or self.sent
                plan = self.mission.plan
                self.link.publish_shadow(res.setpoint, plan.waypoints if plan is not None and plan.ok else None,
                                         limits=limits)
            else:
                self.sent = False
                self.link.idle()
            self.action = actions.describe(pose, sp, res, self.sent, self.link,
                                           state=f"REFLEX_{self.reflex.state}" if self.reflex.active
                                           else self.mission.state)
            if self.action is not None and self.disengaged is not None:
                self.action["status"] = "DISENGAGED"
                self.action["text"] = f"nothing sent: {self.disengaged}. " + self.action["text"]
                self.action["summary"] = f"nothing sent: {self.disengaged}. " + self.action["summary"]
            self.action_log.offer(self.mission.state, self.action)
            if self.mission.state in TERMINAL and self.mission.result is not None and not getattr(self.mission, "_summarized", False):
                self._write_summary()
        self.last_setpoint, self.last_safety = sp, res
        if self.mission is None:
            self.action = None
            self.link.idle()
        if pose is not None and now - self._last_traj >= 0.2:
            self.trajectory.append((round(now, 2), *[round(float(v), 3) for v in pose.t], round(pose.yaw, 3)))
            self._last_traj = now
        if now - self._last_tick_log >= 0.5:
            self._last_tick_log = now
            self.ticks.write(self._tick_record(now, pose, pose_age, frame_age, map_age, st, sp, res))

    def _coast_limits(self, pose, sp, cm, people):
        """Velocity interface only (the console's MAVROS): if commands stopped arriving, ArduPilot would keep the
        last velocity for GUID_TIMEOUT before stopping. Cap the horizontal speed so that this coast plus the reaction
        time and braking stays short of every mapped obstacle (the clearance) and person (the keep-out) along the
        direction of travel, and the descent rate so it stays above the floor margin. None when the link does not
        coast (the position interface holds the last target) or the guard is off."""
        T = self.link.coast_s()
        if T <= 0 or pose is None or sp is None:
            return None
        s, gf = self.cfg.safety, self.cfg.geofence
        t_all = T + s.latency_s
        out = {"coast_s": round(t_all, 2)}
        d = np.asarray(sp.xyz[:2], float) - pose.t[:2]
        if float(np.linalg.norm(d)) > 1e-3:
            free = coast_free_distance(cm, pose.t[:2], d, s.min_clearance_m, people, s.person_keepout_m, max_m=12.0)
            out["free_m"] = round(free, 2)
            out["xy"] = coast_speed(free, t_all, s.max_decel_m_s2)
        floor = gf.min_alt_m - 0.4                 # 0.4 m above the frame's z = 0 at the lowest mission altitude 0.8 m
        out["down"] = coast_speed(max(0.0, float(pose.t[2]) - floor), t_all, s.max_decel_m_s2)
        return out

    def set_commanding(self, on: bool) -> dict:
        """The console's commanding switch (live mode only)."""
        if not getattr(self.link, "allow_live", False):
            raise RuntimeError("not live: start with --live (start_agentic_nav.sh flight --live) to command the drone")
        self.link.set_commanding(bool(on))
        self.log_event({"t": time.time(), "kind": "commanding",
                        "msg": "commanding switched ON: setpoints go to the autopilot while the gate is open" if on
                        else "commanding switched OFF: setpoints are only shown"})
        return {"commanding": self.link.commanding}

    def _reflex_event(self, msg: str):
        m = self.mission
        if m is not None:
            m.event("reflex", msg)
        else:
            self.log_event({"t": time.time(), "kind": "reflex", "msg": msg})

    def _tick_record(self, now, pose, pose_age, frame_age, map_age, st, sp, res):
        m = self.mission
        return {"t": round(now, 3), "state": m.state if m else "IDLE",
                "pose": pose.as_dict() if pose is not None else None, "pose_age": _r(pose_age),
                "frame_age": _r(frame_age), "map_age": _r(map_age), "link": st,
                "setpoint": None if sp is None else {"xyz": np.round(sp.xyz, 3).tolist(), "yaw_deg": round(math.degrees(sp.yaw), 1),
                                                     "mode": sp.mode, "reason": sp.reason},
                "sent": None if res is None or res.setpoint is None else
                {"xyz": np.round(res.setpoint.xyz, 3).tolist(), "yaw_deg": round(math.degrees(res.setpoint.yaw), 1),
                 "held": res.held, "reasons": res.reasons, "clearance_m": _r(res.clearance_m)},
                "commanded": self.sent, "disengaged": self.disengaged, "reflex": self.reflex.state,
                "action": None if self.action is None else {k: self.action.get(k) for k in ("status", "text", "relative")},
                "goal": m.goal.as_dict() if (m and m.goal) else None}

    def _write_summary(self):
        m = self.mission
        if m is None:
            return
        # one writer at a time: an operator's stop (console thread) and the control loop seeing the mission end could
        # both write it, and two writers of the same temporary file failed the console's stop request (seen in a test)
        with self._summary_lock:
            m._summarized = True
            durable.write_json(self.run_dir / "summary.json", {
                "mission": m.info(), "events": m.events, "trajectory": self.trajectory[-3000:],
                "vlm": self.vlm.info() if self.vlm else None, "link": self.link.info(),
                "rates": {k: v.as_dict() for k, v in self.rates.items()}, "control_gaps": dict(self.tick_gaps)})

    # ------------------------------------------------------------------ status
    def status(self) -> dict:
        m = self.mission
        sp, res = self.last_setpoint, self.last_safety
        return {
            "time": round(time.time(), 3),
            "camera": self.source.info(),
            "link": self.link.info(),
            "perception": {"note": self.perception_note, **{k: v.as_dict() for k, v in self.rates.items()},
                           "map_integrations": self.map.n_integrated, "map_last_ms": round(self.map.last_ms, 2),
                           "map_rays": self.map.last_rays,
                           "detections": 0 if self.last_dets is None else len(self.last_dets[1].conf),
                           "tracker": self.tracker.info() if self.tracker else None},
            "vlm": self.vlm.info() if self.vlm else None,
            "mission": m.info() if m else None,
            "setpoint": None if sp is None else {"xyz": np.round(sp.xyz, 3).tolist(), "yaw_deg": round(math.degrees(sp.yaw), 1),
                                                 "mode": sp.mode, "reason": sp.reason},
            "safety": None if res is None else {"held": res.held, "reasons": res.reasons, "clearance_m": _r(res.clearance_m),
                                                "n_held": self.safety.n_held},
            "reflex": self.reflex.info(),
            "commanded": self.sent,
            "engaged": self.engaged,
            "disengaged": self.disengaged,
            "action": self.action,
            "actions": self.action_log.recent(40),
            "defaults": {"altitude_m": self.cfg.flight.altitude_m, "standoff_m": self.cfg.flight.standoff_m,
                         "require_approval": self.cfg.mission.require_goal_approval,
                         "return_home": self.cfg.mission.return_home, "max_speed_m_s": self.cfg.flight.max_speed_m_s,
                         "geofence_m": self.cfg.geofence.radius_m},
            "vlm_view": self._vlm_view_info(),
            "ask": self.asker.info(),
            "run_dir": str(self.run_dir),
            "recorder": self.recorder.info() if self.recorder else None,
            "lidar": self._lidar_info(),
            "drone_console": self._drone_console_info(),
            "bench": self.bench.info() if self.bench is not None else None,
            "support_cells": self.support_cells,
            "spine": self.spine.info() if self.spine is not None else None,
            "home": self.safety.home_xy.round(3).tolist() if self.safety.anchored else None,
            "speed_m_s": round(self._speed, 2),
            "coast": None if self.coast is None else {k: (round(v, 3) if isinstance(v, float) else v)
                                                      for k, v in self.coast.items()},
            "control_gaps": {"max_s": round(self.tick_gaps["max_s"], 3), "over_3_periods": self.tick_gaps["over_3_periods"],
                             "last_long": self.tick_gaps["last_long"]},
            "frame_resets": self.frame_resets,
            "people_unmarked": self.people_unmarked,
            "control_error": None if self.control_error is None else
            {"age_s": round(time.time() - self.control_error[0], 1), "text": self.control_error[1]},
        }

    def _lidar_info(self):
        if self.lidar is None:
            return None
        if getattr(self.lidar, "world_frame", False):
            # the mount is Track Fly's (vehicle_mounts.yaml); it is right when the ground the LiDAR measures lies
            # below the vehicle, wrong when it lies above (the same check that keeps such scans out of the map)
            gz = self.spine.ground_z() if self.spine is not None else None
            pose = self.link.latest_pose()
            above = None if (gz is None or pose is None) else round(float(pose.t[2] - gz), 3)
            ground = {"status": "unverified" if above is None else ("ok" if above > -0.2 else "fail"),
                      "reason": ("no ground estimate from the LiDAR yet" if above is None else
                                 f"the LiDAR sees the ground {above:.2f} m below the vehicle" if above > -0.2 else
                                 f"the LiDAR puts the ground {-above:.2f} m above the vehicle: check the mount"),
                      "method": "Track Fly ground estimate", "tilt_deg": None, "lidar_above_ground_m": above}
            return {**self.lidar.info(), "note": self.lidar_note, "ground": ground,
                    "integrate": self.rates["lidar"].as_dict(), "mount": "Track Fly's vehicle_mounts.yaml"}
        lc = self.cfg.lidar
        return {**self.lidar.info(), "note": self.lidar_note, "ground": self.lidar_check.info(),
                "integrate": self.rates["lidar"].as_dict(),
                "mount": {"xyz": list(lc.mount_xyz), "roll_deg": lc.mount_roll_deg, "pitch_deg": lc.mount_pitch_deg,
                          "yaw_deg": lc.mount_yaw_deg}}

    def _drone_console_info(self):
        if self.drone_console is None:
            return None
        return self.drone_console.info(link_kind=self.link.kind, link_mode=self.link.mode,
                                       lidar_enabled=self.lidar is not None and self.lidar.name == "ros")


    def _vlm_view_info(self):
        if self.vlm_view is None:
            return None
        req, res, t = self.vlm_view
        d = {"t": round(t, 2), "kind": req.kind, "tag": req.tag, "seq": req.frame.seq,
             "stamp": round(req.frame.stamp, 2), "age_s": round(time.time() - t, 1), "ask_id": req.ask_id}
        if isinstance(res, Sighting):
            far = res.far_idx is not None
            d.update(target=res.target, ok=res.ok, reason=res.reason, n_points=len(res.points_px),
                     model_ms=round(res.model_ms), far=far, prompt=f"Point to the {res.target}.",
                     result=(f"{len(res.points_px)} point(s); used one at {res.depths[res.chosen]:.2f} m" if res.ok else
                             (f"{len(res.points_px)} point(s), no depth: bearing only" if far else res.reason)))
        elif isinstance(res, dict) and req.ask_id is not None:
            d.update(question=res.get("question"), status=res.get("status"), headline=res.get("headline"),
                     model_ms=res.get("model_ms"))
        elif isinstance(res, dict):
            d.update(question=res.get("question"), answer=res.get("answer"), model_ms=res.get("model_ms"),
                     ok=res.get("ok", True), prompt=res.get("question"),
                     result=res.get("answer") if res.get("ok", True) else f"error: {res.get('error')}")
        return d

    # ------------------------------------------------------------------ preflight
    def molmo_ready(self) -> bool | None:
        t, v = self._molmo_ok
        if self.backend is None:
            return None
        if time.time() - t > 5.0:
            import urllib.request
            try:
                with urllib.request.urlopen(self.cfg.vlm.url.rstrip("/") + "/v1/models", timeout=1.5) as r:
                    v = r.status == 200
            except Exception:
                v = getattr(self.backend, "name", "") == "oracle"
            self._molmo_ok = (time.time(), v)
        return v

    def preflight(self, system: dict | None = None) -> list[dict]:
        """Checklist for a (shadow) flight test: status ok | warn | fail | info, a value and a hint."""
        out = []

        def add(name, status, value, hint=""):
            out.append({"name": name, "status": status, "value": value, "hint": hint})
        L = self.link
        lk = L.kind
        add("Commanding", "info" if L.mode == "live" else "ok",
            {"shadow": "SHADOW: actions are computed and shown, nothing is sent", "sitl": "simulator: setpoints go to the simulated vehicle",
             "live": "LIVE: setpoints reach the autopilot whenever every gate is open"}.get(L.mode, L.mode),
            "" if L.mode != "live" else "the pilot's mode switch always wins")
        ci = self.source.info()
        fps = float(ci.get("fps") or 0)
        want = float(getattr(self.source, "fps", None) or
                     (15.0 if self.source.name in ("ros", "console_bag") else self.cfg.camera.fps))   # the console runs 15 fps
        add("Camera", "ok" if fps >= 0.8 * want and ci.get("state") == "ready" else ("warn" if fps >= 0.4 * want else "fail"),
            f"{ci.get('source', self.source.name)} {fps:.0f} fps ({ci.get('state')})",
            ci.get("error") or ("the console's RealSense stream (ROS topics) is slow or stopped" if self.source.name == "ros"
                                else "RealSense on a USB 3 port"))
        f = self.source.latest()
        if f is not None and f.depth is not None:
            valid = float((f.depth[::8, ::8] > 0).mean())
            add("Depth", "ok" if valid >= 0.5 else "warn", f"{valid * 100:.0f}% of pixels valid",
                "low outdoors toward the sky is normal; low toward the ground means a blocked/dirty lens")
        lp = L.latest_pose()
        age = None if lp is None else time.time() - lp.stamp
        hz = L.poses.rate_hz() if lk not in ("none", "replay") else None
        if lp is None:
            add("Pose", "fail", "no pose", "MAVROS /mavros/local_position/pose not arriving")
        else:
            st = "ok" if age < 0.3 and (hz is None or hz >= 20) else ("warn" if age < 0.5 and (hz is None or hz >= 10) else "fail")
            add("Pose", st, f"{', '.join(f'{v:.2f}' for v in lp.t)} m, yaw {math.degrees(lp.yaw):.0f} deg, age {age:.2f} s"
                + (f", {hz:.0f} Hz" if hz is not None else ""), "needs >= 20 Hz (flight controller SRn_POSITION / SRn_EXTRA1)")
        if self.bench is not None:
            b = self.bench.info()
            add("Bench pose", {"level": "ok", "levelled": "ok", "moving": "warn"}.get(b["state"], "info"), b["text"],
                "the parked drone's roll, pitch and height are measured from the floor every few seconds; a moving camera "
                "smears the map (nothing measures the bench drone's motion)")
        vs = L.state()
        if lk == "spine" and self.lidar is None:
            add("LiDAR", "info", "off for this session (spine.lidar false; Track Fly started with lidar:=none)",
                "not a fault: the map has the depth camera only (8 m, 56 degrees), the follower has no LiDAR "
                "obstacle map and the ground height is the configured one. FAST-LIO2 needs the LiDAR")
        if lk == "spine":
            sp = self.spine.info()
            ok, why = L.pose_health()
            src = {"lio": "FAST-LIO2 (LiDAR + IMU, no GPS)", "bench": "bench (fixed)", "autopilot": "the autopilot's estimator"}
            add("Vehicle pose (Track Fly)", "ok" if ok else "fail",
                (f"{src.get(sp['pose_source'], sp['pose_source'])}, healthy" if ok else why)
                + (f", {sp['resets']} estimator reset(s)" if sp.get("resets") else ""),
                "the validated pose every part of the stack uses; when it is not healthy nothing moves and the map is "
                "not updated" + ("" if sp["pose_source"] != "lio" else
                                 ". FAST-LIO2's frame is not the autopilot's: with it the stack shows what it would "
                                 "do and commands nothing"))
            lio = sp.get("lio")
            if lio is not None:
                fl, ok_lio = lio.get("fast_lio") or {}, bool(lio.get("healthy"))
                add("LiDAR odometry", "ok" if ok_lio else "warn",
                    ("healthy" if ok_lio else "; ".join(lio.get("reasons") or ["not healthy"]))
                    + (f": {fl.get('rate_hz', 0):.0f} scans/s, {fl.get('effective_points')} matched points, residual "
                       f"{100 * (fl.get('residual_mean') or 0):.1f} cm, weakest direction {fl.get('constraint_points', 0):.0f}"
                       if fl else "")
                    + (", it is the vehicle pose" if lio.get("mode") == "primary" else ", beside the autopilot's pose"),
                    "FAST-LIO2 (track_fly/docs/lio.md). Weakest direction under 20: little holds the position that "
                    "way; under 3 for half a second the pose is withheld")
            add("Person tracker (Track Fly)", "ok" if sp["tracker_alive"] else "warn",
                "running" + (f", following #{sp['target']['track_id']} ({sp['target']['status']})" if sp.get("target") else
                             ", nobody selected") if sp["tracker_alive"] else "not running",
                "follow_person needs it; start_agentic_nav.sh starts it")
            f = sp.get("follower")
            add("Follower (Track Fly)", "ok" if f else "info", f"{f['state']}: {f['reason']}" if f else "no proposal",
                "its proposal is turned into setpoints by the follow_person mission, through this stack's gate")
        if lk == "spine" and getattr(L, "_state", None) is None:
            add("Flight controller", "info" if L.pose_source() in ("lio", "bench") else "fail",
                "no autopilot telemetry (MAVROS is not running)",
                "missions are planned and shown; nothing can be commanded. Console v2 starts MAVROS")
        elif lk in ("mavros", "mavlink", "spine"):
            add("Flight controller", "ok" if vs.get("connected") else "fail",
                f"{'connected' if vs.get('connected') else 'NOT connected'}, mode {vs.get('mode')}, "
                f"{'ARMED' if vs.get('armed') else 'disarmed'}" + ("" if vs.get("landed") is None else (", on the ground" if vs.get("landed") else ", in the air")),
                "" if lk not in ("mavros", "spine") or vs.get("mavros_msgs") else "mavros_msgs missing: sudo bash sudo_setup.sh")
            if lk in ("mavros", "spine"):
                # how a live command would reach the autopilot (the lab console's MAVROS: velocity setpoints only)
                li = L.info()
                cmd, ph = li.get("command") or {}, float(li.get("pose_hz") or 0.0)
                iface, note, rr = cmd.get("interface"), cmd.get("interface_note"), cmd.get("rate_request") or {}
                if cmd.get("direction_fault"):
                    st, val = "fail", cmd["direction_fault"]
                elif iface is None:
                    st, val = ("fail" if L.mode == "live" else "warn"), f"no setpoint interface: {note}"
                elif ph < 10:
                    st, val = "warn", f"{iface} via {note}; pose {ph:.0f} Hz (needs 10; asked for {rr.get('hz')} Hz)"
                else:
                    st, val = "ok", f"{iface} via {note}; pose {ph:.0f} Hz"
                if vs.get("landed_state"):
                    val += f"; {vs['landed_state']}"
                if L.mode == "live":
                    val += "; commanding " + ("ON" if cmd.get("commanding") else "OFF (press Commanding on the Action card)")
                g = self.tick_gaps
                if g["over_3_periods"]:
                    val += f"; control loop paused {g['over_3_periods']}x (longest {g['max_s']:.2f} s)"
                add("Command path", st, val, "GUIDED is chosen on the lab console's mode selector (not on the X6's RC "
                    "switch); the pilot's mode switch always wins. README, Live commanding")
            gps, ns = vs.get("gps"), vs.get("navsat")
            if gps:
                add("GPS", "ok" if gps["fix_type"] >= 3 and gps["satellites"] >= 8 else "warn",
                    f"fix type {gps['fix_type']}, {gps['satellites']} satellites" + (f", HDOP {gps['hdop']}" if gps.get("hdop") else ""),
                    "outdoors: 3D fix (>= 3) and >= 8 satellites before flying a mission")
            elif ns:
                add("GPS", "ok" if ns["status"] >= 0 else "warn", f"NavSatFix status {ns['status']} ({ns['lat']}, {ns['lon']})",
                    "status -1 = no fix")
            elif lk in ("mavros", "spine"):
                add("GPS", "info", "no GPS topic", "indoors no GPS is expected (the pose then needs another source)")
            b = vs.get("battery")
            if b:
                pct = b.get("percentage", b.get("remaining"))
                pct = pct * 100 if (pct is not None and pct <= 1.0) else pct
                add("Battery", "ok" if pct is None or pct >= 40 else "warn",
                    f"{b.get('voltage')} V" + (f", {pct:.0f}%" if pct is not None else ""))
        if self.drone_console is not None:                   # the lab's drone console: MAVROS owner, sensors
            out.extend(self.drone_console.rows(link_kind=lk, link_mode=L.mode,
                                               lidar_enabled=self.lidar is not None and self.lidar.name == "ros"))
        if self.lidar is not None and getattr(self.lidar, "world_frame", False):
            li, r = self.lidar.info(), self.rates["lidar"].as_dict()
            ad = li.get("adapter") or {}
            fresh = li["state"] == "ready" and li["age_s"] is not None and li["age_s"] < 1.5
            add("LiDAR (Track Fly)", ("ok" if li["hz"] >= 5 else "warn") if fresh else "fail",
                (f"{li['hz']} Hz world-frame scans, {li['points']} points"
                 + (f", stamps: {ad.get('stamp_source')}" if ad.get("stamp_source") else "")
                 + (f", each point moved with the vehicle ({ad.get('deskewed')} scans)" if ad.get("deskew") else ""))
                if li["clouds"] else f"no scans ({li['state']})",
                "Track Fly's livox_adapter: the MID-360's points in the world frame, one pose per point")
            gz = li.get("ground_z")
            add("Ground (LiDAR)", "ok" if gz is not None else "info",
                f"{gz:+.2f} m in the world frame" if gz is not None else "not measured (the configured ground height is used)",
                "the ground height under the vehicle; it sets the map's flight band and what counts as an object")
            add("LiDAR in map", "ok" if r["hz"] > 0 else "warn", f"{r['hz']} Hz, {r['ms']} ms per scan: {self.lidar_note}")
        elif self.lidar is not None:
            li, g, r = self.lidar.info(), self.lidar_check.info(), self.rates["lidar"].as_dict()
            fresh = li["state"] == "ready" and li["age_s"] is not None and li["age_s"] < 1.5
            add("LiDAR", ("ok" if li["hz"] >= 5 else "warn") if fresh else "fail",
                f"{li['source']} {li['hz']} Hz, {li['points']} points, clock {li['clock']}" if li["clouds"] else
                f"no clouds ({li['state']})", "the drone console's MID-360 on /mavros/livox/lidar")
            add("LiDAR mount", {"ok": "ok", "unverified": "warn", "fail": "fail"}[g["status"]], g["reason"],
                "scripts/calibrate_lidar.py measures roll, pitch and height from the ground")
            add("LiDAR in map", "ok" if r["hz"] > 0 else "warn", f"{r['hz']} Hz, {r['ms']} ms per cloud: {self.lidar_note}")
        mr = self.molmo_ready()
        if mr is not None:
            add("Molmo2", "ok" if mr else "fail", "server ready" if mr else "server not reachable",
                "bash scripts/molmo_vllm.sh")
        det = self.rates["detector"].as_dict()
        add("YOLO", "ok" if det["hz"] >= 10 else ("info" if self.detector is None else "warn"),
            "off" if self.detector is None else f"{det['hz']} Hz, {det['ms']} ms")
        mp = self.rates["map"].as_dict()
        add("3D map", "ok" if mp["hz"] >= 5 else "warn",
            f"{mp['hz']} Hz, {self.map.n_integrated} " + ("updates (depth + LiDAR)" if self.lidar is not None else "depth frames"),
            "needs pose + depth")
        ctl = self.rates["control"].as_dict()
        ce = self.control_error
        if ce is not None and time.time() - ce[0] < 60.0:
            add("Control loop", "fail", f"error {time.time() - ce[0]:.0f} s ago: {ce[1]} ({ctl['hz']} Hz now)",
                "an exception in the control loop: the running mission was stopped and nothing was sent in that tick; "
                "the traceback is in the log")
        else:
            add("Control loop", "ok" if ctl["hz"] >= 0.9 * self.cfg.flight.setpoint_hz else "warn",
                f"{ctl['hz']} Hz, {ctl['ms']} ms")
        import shutil
        free = shutil.disk_usage(self.run_dir).free / 1e9
        add("Recording", "ok" if self.recorder is not None else "warn",
            ("on: " + str(self.run_dir / "recording")) if self.recorder is not None else "off (decisions are still logged)",
            "start with --record to keep camera + pose for replay")
        add("Disk", "ok" if free >= 10 else ("warn" if free >= 3 else "fail"), f"{free:.0f} GB free")
        if system:
            temps = system.get("temps_c") or {}
            tmax = max(temps.values()) if temps else None
            add("Jetson", "ok" if (tmax is None or tmax < 85) and (system.get("mem_available_gib") or 9) >= 2 else "warn",
                f"{system.get('power_mode')}, {system.get('mem_available_gib')} GiB free"
                + (f", max {tmax:.0f} C" if tmax is not None else ""))
        gf = self.cfg.geofence
        add("Geofence", "info", f"{gf.radius_m:.0f} m around home, {gf.min_alt_m:.1f}-{gf.max_alt_m:.1f} m altitude",
            "the autopilot's own FENCE_* should be at least as large")
        return out


def _r(x, n=3):
    if x is None:
        return None
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return round(float(x), n)
