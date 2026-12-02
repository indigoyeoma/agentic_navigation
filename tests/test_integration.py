"""Where the two halves meet inside the stack: commands, the console's new endpoints, estimator resets, the
LiDAR's ground height and world-frame scans.

    venv/bin/python -m unittest tests.test_integration

Kinematic simulator, no ROS, no Molmo2 server (Track Fly's side is a stand-in with the Spine's getters).
"""
import json
import math
import sys
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentic_nav.agent.router import route, route_by_rules  # noqa: E402
from agentic_nav.config import load_config  # noqa: E402
from agentic_nav.console import serve  # noqa: E402
from agentic_nav.geometry import CameraModel  # noqa: E402
from agentic_nav.mission import TERMINAL, MissionSpec  # noqa: E402
from tests.fakes import BoxScene, PointingModel, PointMassLink, SceneCamera, box, cylinder  # noqa: E402
from agentic_nav.spine import SpineLidar, WorldCloud  # noqa: E402
from agentic_nav.stack import NavStack  # noqa: E402

# The open field the stack tests run in (it was config/worlds/open_field.yaml of the removed Python simulator)
OPEN_FIELD = [box("red box", (2.6, 8.0, 0.5), (1.0, 1.0, 1.0), (205, 35, 35)),
              box("gray wall", (-0.8, 4.2, 1.25), (3.4, 0.3, 2.5), (150, 150, 155)),
              cylinder("blue barrel", (-6.0, 1.0, 0.6), 0.4, 1.2, (40, 70, 200)),
              cylinder("yellow pole", (3.5, 5.0, 1.5), 0.1, 3.0, (235, 205, 40)),
              cylinder("tree trunk", (-3.0, 7.5, 1.5), 0.25, 3.0, (110, 80, 50)),
              box("green crate", (5.0, -3.0, 0.4), (0.8, 0.8, 0.8), (40, 160, 70))]


class _Vehicle:
    """Airborne at 1.5 m over the origin, facing north (missions start without a take-off)."""

    def __init__(self):
        self.link = PointMassLink(xyz=(0.0, 0.0, 0.0), yaw_deg=90.0, max_speed=2.0).start()
        self.link.takeoff(1.5)
        t_end = time.time() + 10
        while time.time() < t_end and self.link.latest_pose().t[2] < 1.45:
            time.sleep(0.05)

    def stop(self):
        self.link.stop()


class RouterTests(unittest.TestCase):
    def test_rules(self):
        cases = {
            "Fly to the red box.": ("goto_object", "red box"),
            "please go over to the picnic table": ("goto_object", "picnic table"),
            "Follow me": ("follow_person", ""),
            "follow the person in the red jacket": ("follow_person", "person in the red jacket"),
            "track that man with the backpack": ("follow_person", "man with the backpack"),
            "Go through the doorway, then fly to the yellow box.": ("instruction", ""),
            "fly to the car and then to the shed": ("instruction", ""),
            "follow the fence to the gate": ("instruction", ""),            # not a person: a route
            "Look around and tell me what you see": ("survey", ""),
            "come back": ("return_home", ""),
            "return to launch": ("return_home", ""),
            "STOP!": ("hold", ""),
            "hold position": ("hold", ""),
        }
        for text, (skill, target) in cases.items():
            r = route_by_rules(text)
            self.assertIsNotNone(r, text)
            self.assertEqual((r.skill, r.target), (skill, target), text)
        self.assertEqual(route_by_rules("go through the gate").instruction, "go through the gate")
        self.assertIsNone(route_by_rules("the blue one"))                    # no pattern: not the rules' call
        self.assertIsNone(route_by_rules("   "))

    def test_the_model_is_asked_only_without_a_pattern_and_only_between_two_skills(self):
        asked = []

        def chooser(question, options):
            asked.append(options)
            return "a"
        self.assertEqual(route("stop", chooser).skill, "hold")
        self.assertEqual(asked, [])                                          # the rules decided
        r = route("the blue one", chooser)
        self.assertEqual((r.skill, r.target, r.how), ("goto_object", "the blue one", "model"))
        self.assertEqual(asked, [["a", "b"]])
        self.assertEqual(route("the blue one", lambda q, o: "b").skill, "instruction")
        self.assertEqual(route("the blue one", lambda q, o: "kill motors").how, "default")   # not an option: ignored
        self.assertEqual(route("the blue one", lambda q, o: 1 / 0).skill, "instruction")     # the model is down
        self.assertEqual(route("the blue one").how, "default")
        with self.assertRaises(ValueError):
            route("  ")


class StandIn:
    """Track Fly's getters, enough for the stack (nobody in view, a ground height, world-frame scans on demand)."""

    def __init__(self):
        self.ground, self.cloud, self.healthy = None, None, True

    def ground_z(self, max_age_s=2.0):
        return self.ground

    people = ()                                       # (xy, radius) of people measured now

    def people_xy(self, max_age_s=1.0, lost_keep_s=10.0):
        return [np.asarray(q, float) for q, _ in self.people]

    def people_for_map(self, stamp, base_m=0.6, max_age_s=1.0):
        return [(np.asarray(q, float), r) for q, r in self.people]

    def latest_batch(self, max_age_s=1.0):
        return None

    def batches(self):
        return []

    def tracker_alive(self, max_age_s=1.5):
        return True

    def target(self, max_age_s=1.0):
        return None

    def follower(self, yaw=None, max_age_s=0.6):
        return None                                   # Track Fly proposes nothing here: the vehicle holds

    goals: list = []                                  # what the stack sent toward SUPER (no SUPER runs here)

    def send_goal(self, goal_id, xyz, yaw=None):
        self.goals.append((goal_id, [float(v) for v in xyz]))
        return True

    def cancel_goal(self, goal_id="*"):
        self.goals.append((goal_id, None))
        return True

    def lidar_status(self, max_age_s=3.0):
        return {"streaming": True, "deskew": "on"}

    def wait_cloud(self, seq, timeout=1.0):
        c = self.cloud
        if c is not None and c.seq > seq:
            return c
        time.sleep(min(timeout, 0.05))
        return None

    cloud_rate = 10.0

    def info(self):
        return {"pose_source": "autopilot", "pose_healthy": self.healthy, "pose_reasons": [], "resets": 0,
                "ground_z": self.ground, "cloud_hz": 10.0, "target": None, "tracker_alive": True, "follower": None,
                "lio": None, "counts": {}, "error": None}


class StackTests(unittest.TestCase):
    """One stack on a point-mass vehicle with a ray-cast camera (tests/fakes.py), with the stand-in as its spine."""

    @classmethod
    def setUpClass(cls):
        cls.world = BoxScene(OPEN_FIELD)
        cls.cfg = load_config(overrides=["link.kind=mavlink", "link.mode=sitl", "mission.require_goal_approval=false",
                                         "mission.return_home=false"])
        cls.veh = _Vehicle()
        cls.src = SceneCamera(cls.world, cls.veh.link, lambda K: CameraModel.from_cfg(K, cls.cfg.camera), fps=15).start()
        cls.tf = StandIn()
        cls.stack = NavStack(cls.cfg, cls.src, cls.veh.link,
                             PointingModel(cls.world, CameraModel.from_cfg(cls.src.K, cls.cfg.camera), latency_s=0.05),
                             None, None, run_root=ROOT / "results" / "test_runs", tag="integration").start()
        cls.stack.spine = cls.tf
        cls.port = 18096
        cls.httpd = serve(cls.stack, cls.port)
        t_end = time.time() + 10
        while time.time() < t_end and not cls.stack.map.n_integrated:
            time.sleep(0.1)

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.stack.stop()
        cls.src.stop()
        cls.veh.stop()

    def tearDown(self):
        self.stack.stop_mission("test over")
        self.tf.ground = None
        self.cfg.map.ground_z_m = 0.0
        self.stack._ground_applied = None

    def post(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as exc:
            return exc.code, json.load(exc)

    def wait(self, cond, timeout=10.0):
        t_end = time.time() + timeout
        while time.time() < t_end:
            if cond():
                return True
            time.sleep(0.05)
        return False

    # ---- commands ------------------------------------------------------------------------------
    def test_a_sentence_starts_the_mission_of_its_skill(self):
        code, r = self.post("/api/command", {"text": "fly to the red box"})
        self.assertEqual(code, 200, r)
        self.assertEqual((r["route"]["skill"], r["route"]["target"]), ("goto_object", "red box"))
        self.assertEqual(self.stack.mission.spec.type, "goto_object")
        code, r = self.post("/api/command", {"text": "stop"})
        self.assertEqual((code, r["route"]["skill"], r["mission"]), (200, "hold", None))
        self.assertEqual(self.stack.mission.state, "ABORTED")
        self.assertIn("hold (operator command)", self.stack.mission.result["reason"])
        r = self.stack.command("look around and tell me what you see")
        self.assertEqual(self.stack.mission.spec.type, "survey")
        self.stack.stop_mission()
        self.assertEqual(self.post("/api/command", {"text": ""})[0], 400)
        self.assertEqual(self.post("/api/command", {"text": "x" * 301})[0], 400)

    def test_follow_and_instruction_need_their_parts(self):
        spine, self.stack.spine = self.stack.spine, None
        try:
            code, r = self.post("/api/command", {"text": "follow me"})
            self.assertEqual(code, 409)
            self.assertIn("follow_person is not offered in Agentic Navigation", r["error"])   # YOLO is Track Fly's
        finally:
            self.stack.spine = spine
        code, r = self.post("/api/command", {"text": "go through the gate, then to the barrel"})
        self.assertEqual(code, 409)                                          # the simulator's stand-in cannot choose tools
        self.assertIn("needs the model server", r["error"])
        self.assertEqual(self.post("/api/follow/select", {"u": 10, "v": 10})[0], 409)   # no follow mission
        with self.assertRaisesRegex(RuntimeError, "belong to yolo_fast_livo_UAV"):     # routed, then refused
            self.stack.command("follow the person in the red jacket", require_approval=False)
        # the follower code is kept: with it offered (only tests do this) the console's selection still works
        self.stack.follow_person_offered = True
        try:
            r = self.stack.command("follow the person in the red jacket", require_approval=False)
            self.assertEqual((r["route"]["skill"], self.stack.mission.spec.target),
                             ("follow_person", "person in the red jacket"))
            self.assertTrue(self.wait(lambda: self.stack.mission.state == "SELECT"))
            code, r = self.post("/api/follow/select", {"u": 320, "v": 240})
            self.assertEqual((code, r["ok"]), (200, True))
        finally:
            self.stack.follow_person_offered = False
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/agent.jpg", timeout=10) as resp:
            self.assertEqual(resp.headers["Content-Type"], "image/jpeg")     # a placeholder: no agent has looked

    def test_return_home_goes_to_the_fence_anchor_and_home_moves_only_when_told(self):
        """Flying there and back was measured here in the kinematic simulator until 30 November 2026; every way to a
        place is now SUPER's (Track Fly), which this simulator cannot run: what is left is where the goals go."""
        s, link = self.stack, self.veh.link
        home = s.safety.home_xy.copy()
        n = len(self.tf.goals)
        start = link.latest_pose().t[:2].copy()                              # the mission's home
        s.start_mission(MissionSpec(type="goto_point", point_xy=[2.0, 1.5], require_approval=False))
        self.assertTrue(self.wait(lambda: len(self.tf.goals) > n, 10))
        goal_id, xyz = self.tf.goals[n]
        np.testing.assert_allclose(xyz[:2], start + [2.0, 1.5], atol=0.05)   # x, y from home ...
        self.assertAlmostEqual(xyz[2], self.cfg.flight.altitude_m)           # ... at the mission altitude
        s.stop_mission("test over")
        self.assertIn((goal_id, None), self.tf.goals)                          # cancelled when the mission ended
        np.testing.assert_allclose(s.safety.home_xy, home)                   # a mission did not move the fence
        there = link.latest_pose().t[:2].copy()
        r = s.command("come back", require_approval=False)
        self.assertEqual(r["route"]["skill"], "return_home")
        np.testing.assert_allclose(s.mission.spec.point_xy, home - there, atol=0.05)
        s.stop_mission("test over")
        code, r = self.post("/api/home", {})
        self.assertEqual(code, 200)
        np.testing.assert_allclose(r["home"], link.latest_pose().t[:2], atol=0.05)
        np.testing.assert_allclose(s.safety.home_xy, r["home"], atol=1e-3)

    # ---- the pose frame jumps ------------------------------------------------------------------
    def test_estimator_reset_moves_fence_and_goal_and_clears_the_map(self):
        s = self.stack
        self.assertTrue(self.wait(lambda: s.map.n_integrated > 5))
        s.start_mission(MissionSpec(type="goto_point", point_xy=[0.0, 3.0], require_approval=False))
        self.assertTrue(self.wait(lambda: s.mission.state == "APPROACH" and s.mission.goal is not None, 30))
        goal, home, epoch, resets = s.mission.goal.target_w.copy(), s.safety.home_xy.copy(), s.map.epoch, s.frame_resets
        # the frame turns 90 degrees about the origin and moves 5 m east: new = to + Rz(yaw) (old - pivot)
        reset = (math.pi / 2, np.zeros(3), np.array([5.0, 0.0, 0.0]))
        s._on_frame_reset(reset, {"odometry": {"last_reset": {"kind": "position"}}})     # as the spine's thread does
        self.assertGreater(s.map.epoch, epoch)                           # the map at once
        self.assertTrue(self.wait(lambda: s.frame_resets == resets + 1, 2))   # the rest at the next control tick
        self.assertTrue(self.wait(lambda: s.map.epoch == epoch + 2, 2), s.map.epoch)   # (counted before the clear)
        np.testing.assert_allclose(s.safety.home_xy, [5.0 - home[1], home[0]], atol=1e-9)
        np.testing.assert_allclose(s.mission.goal.target_w[:2], [5.0 - goal[1], goal[0]], atol=1e-9)
        self.assertNotIn(s.mission.state, TERMINAL)                          # the mission goes on in the new frame
        moved = np.array([5.0 - goal[1], goal[0]])                           # SUPER's goal moved too
        self.assertTrue(self.wait(lambda: any(g[1] is not None and np.allclose(g[1][:2], moved, atol=1e-6)
                                              for g in self.tf.goals), 2))
        self.assertIsNone(s.mission.plan)                                    # ... on a route planned afresh
        # a jump nobody measured: the goal means nothing any more
        s._on_frame_reset(None, {"odometry": {"last_reset": {"kind": "yaw"}}})
        self.assertTrue(self.wait(lambda: s.mission.state == "ABORTED", 2))
        self.assertIn("by an unknown amount", s.mission.result["reason"])
        self.assertTrue(self.wait(lambda: s.safety.anchored, 3))             # anchored again at the next pose
        np.testing.assert_allclose(s.safety.home_xy, self.veh.link.latest_pose().t[:2], atol=0.3)

    # ---- the LiDAR's ground and scans ----------------------------------------------------------
    def test_measured_ground_replaces_the_configured_one_in_steps(self):
        s = self.stack
        self.tf.ground = -0.912
        self.assertTrue(self.wait(lambda: abs(self.cfg.map.ground_z_m + 0.9) < 1e-9, 3), self.cfg.map.ground_z_m)
        self.assertAlmostEqual(s.vlm.ground_z, -0.9)
        self.tf.ground = -0.93                                               # within a step: no new band, no rebuild
        time.sleep(0.4)
        self.assertAlmostEqual(self.cfg.map.ground_z_m, -0.9)
        self.tf.ground = -0.97                                               # more than a step: the next band
        self.assertTrue(self.wait(lambda: abs(self.cfg.map.ground_z_m + 0.95) < 1e-9, 3), self.cfg.map.ground_z_m)
        self.tf.ground = -0.93
        time.sleep(0.4)
        self.assertAlmostEqual(self.cfg.map.ground_z_m, -0.95)
        self.tf.ground = None                                                # the estimate goes stale: the last one stays
        time.sleep(0.4)
        self.assertAlmostEqual(self.cfg.map.ground_z_m, -0.95)

    def test_world_frame_scans_enter_the_map_only_with_a_usable_pose(self):
        s = self.stack
        lidar = SpineLidar(self.tf)
        self.assertTrue(lidar.world_frame)
        pose = self.veh.link.latest_pose()
        # a wall of points 6 m west of the vehicle, where the camera (facing north) sees nothing
        ys, zs = np.meshgrid(np.linspace(-2, 2, 41), np.linspace(1.0, 2.0, 6))
        wall = np.c_[np.full(ys.size, pose.t[0] - 6.0), pose.t[1] + ys.ravel(), zs.ravel()].astype(np.float32)
        origin = np.array([pose.t[0], pose.t[1], pose.t[2] + 0.1])

        def occupied_west():
            snap = s.map.snapshot(1.5)
            i, j = snap.world_to_cell(np.array([pose.t[0] - 6.0, pose.t[1]]))
            return bool(snap.occupied[i - 1:i + 2, j - 5:j + 6].any())
        self.assertFalse(occupied_west())
        s.link.pose_health = lambda: (False, "estimator reset 0.2 s ago")    # Track Fly says: do not trust the pose
        try:
            s._wc_last = 0.0
            s._integrate_world_cloud(WorldCloud(wall, origin, time.time(), 1))
            self.assertIn("not integrated: estimator reset", s.lidar_note)
            self.assertFalse(occupied_west())
            s.link.pose_health = lambda: (True, "ok")
            self.tf.ground = pose.t[2] + 1.0                                 # a mount error: "ground" above the vehicle
            s._integrate_world_cloud(WorldCloud(wall, origin, time.time(), 2))
            self.assertIn("above the vehicle", s.lidar_note)
            self.assertFalse(occupied_west())
            self.tf.ground = None
            # the control loop may have stepped the map's ground toward that "ground" meanwhile: put it back
            time.sleep(0.2)
            self.cfg.map.ground_z_m = 0.0
            for k in range(3):                                               # log-odds: a few scans make a cell occupied
                s._wc_last = 0.0
                s._integrate_world_cloud(WorldCloud(wall, origin, time.time(), 3 + k))
            self.assertIn("integrating", s.lidar_note)
            self.assertTrue(occupied_west())
        finally:
            del s.link.pose_health

    def test_people_are_kept_out_of_the_static_map(self):
        s = self.stack
        pose = self.veh.link.latest_pose()
        # a person 4 m west and a post 4 m south-west of the vehicle, both seen by world-frame scans
        person, post = pose.t[:2] + [-4.0, 0.0], pose.t[:2] + [-4.0, -2.5]
        ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        ring = lambda c, r: np.c_[c[0] + r * np.cos(ang), c[1] + r * np.sin(ang)]       # noqa: E731
        pts = np.vstack([np.c_[np.repeat(ring(person, 0.25), 6, 0), np.tile(np.linspace(0.8, 1.7, 6), 24)],
                         np.c_[np.repeat(ring(post, 0.15), 6, 0), np.tile(np.linspace(0.8, 1.7, 6), 24)]]).astype(np.float32)
        origin = np.array([pose.t[0], pose.t[1], pose.t[2] + 0.1])

        def occupied(xy):
            snap = s.map.snapshot(1.5)
            i, j = snap.world_to_cell(np.asarray(xy))
            return bool(snap.occupied[i - 3:i + 4, j - 3:j + 4].any())
        self.tf.people = [(person, 0.8)]
        n0 = s.people_unmarked
        try:
            for k in range(4):
                s._wc_last = 0.0
                s._integrate_world_cloud(WorldCloud(pts, origin, time.time(), 10 + k))
        finally:
            self.tf.people = ()
        self.assertTrue(occupied(post))                                  # the post is an obstacle
        self.assertFalse(occupied(person))                               # the person is not: the gate keeps 2 m instead
        self.assertEqual(s.people_unmarked - n0, 4 * 144)
        self.assertEqual(s._unmark_people(pts, np.ones(len(pts), bool), time.time()).sum(), len(pts))   # nobody: as is
        spine, s.spine = s.spine, None
        try:
            self.assertEqual(s._unmark_people(pts, np.ones(len(pts), bool), time.time()).sum(), len(pts))
        finally:
            s.spine = spine

    def test_speed_is_measured_over_a_tenth_of_a_second_and_ignores_glitches(self):
        from agentic_nav.geometry import Pose
        s = self.stack
        saved = (s._last_xy, s._speed)
        try:
            s._last_xy, s._speed = None, 0.0
            t0 = 1000.0
            for k in range(40):                                          # 1.2 m/s with 3 ms of stamp jitter at 30 Hz
                stamp = t0 + k / 30.0 + (0.003 if k % 2 else -0.003)
                s._update_speed(Pose(stamp, np.array([1.2 * (stamp - t0), 0.0, 1.5]), np.eye(3)))
            self.assertAlmostEqual(s._speed, 1.2, delta=0.1)
            s._update_speed(Pose(t0 + 40 / 30.0 + 0.2, np.array([40.0, 0.0, 1.5]), np.eye(3)))   # a 38 m jump
            self.assertAlmostEqual(s._speed, 1.2, delta=0.1)
        finally:
            s._last_xy, s._speed = saved

    def test_status_and_preflight_carry_the_spine(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/status", timeout=10) as r:
            st = json.load(r)
        self.assertEqual(st["spine"]["pose_source"], "autopilot")
        self.assertIsNotNone(st["home"])
        self.assertIsNone(st["control_error"])
        self.assertIn("speed_m_s", st)
        names = [row["name"] for row in st["preflight"]]
        self.assertIn("Control loop", names)
        # with Track Fly's LiDAR as the map's second sensor the status keeps the shape the console page reads
        # (the page once stopped rendering on a missing "ground")
        s = self.stack
        lidar, s.lidar = s.lidar, SpineLidar(self.tf)
        try:
            self.tf.ground = -0.9
            li = s._lidar_info()
            self.assertEqual(li["ground"]["status"], "ok")
            self.assertIn("below the vehicle", li["ground"]["reason"])
            self.tf.ground = self.veh.link.latest_pose().t[2] + 1.0
            self.assertEqual(s._lidar_info()["ground"]["status"], "fail")
            self.tf.ground = None
            self.assertEqual(s._lidar_info()["ground"]["status"], "unverified")
            rows = {r["name"]: r for r in s.preflight()}
            self.assertIn("LiDAR (Track Fly)", rows)
            self.assertIn("Ground (LiDAR)", rows)
        finally:
            s.lidar = lidar

    def test_the_commanding_switch_needs_a_live_link(self):
        s = self.stack
        code, r = self.post("/api/commanding", {"on": True})
        self.assertEqual(code, 409)                                          # a simulator link is not live-capable
        self.assertIn("not live", r["error"])
        self.assertEqual(self.post("/api/commanding", {"on": "yes"})[0], 400)
        seen = []
        s.link.allow_live, s.link.commanding = True, False
        s.link.set_commanding = lambda on: (seen.append(on), setattr(s.link, "commanding", on)) and True
        try:
            code, r = self.post("/api/commanding", {"on": True})
            self.assertEqual((code, r["commanding"]), (200, True))
            code, r = self.post("/api/commanding", {"on": False})
            self.assertEqual((code, r["commanding"]), (200, False))
            self.assertEqual(seen, [True, False])
        finally:
            for k in ("allow_live", "commanding", "set_commanding"):
                delattr(s.link, k)

    def test_speed_caps_reach_the_link_when_it_coasts(self):
        s = self.stack
        calls = []
        orig = s.link.send_setpoint
        s.link.coast_s = lambda: 3.0                                         # as the MAVROS velocity interface reports
        s.link.send_setpoint = lambda xyz, yaw, limits=None: (calls.append(limits), orig(xyz, yaw, limits=limits))[1]
        pose0 = s.link.latest_pose()
        ahead = 1.5 * np.array([np.cos(pose0.yaw), np.sin(pose0.yaw)]) + pose0.t[:2] - self.stack.safety.home_xy
        try:
            # a short hop straight ahead (no turn), stopped as soon as the first moving setpoint is out: later tests
            # expect the vehicle where it was, facing the way it faced (what its camera has mapped). Track Fly's
            # proposal for it is given here as its message would carry it (a 0.3 m/s step ahead): what is tested is
            # what the stack does with a moving setpoint, not how SUPER plans
            from agentic_nav.spine import FollowerProposal
            v = 0.3 * np.array([np.cos(pose0.yaw), np.sin(pose0.yaw), 0.0])
            self.tf.follower = lambda yaw=None, max_age_s=0.6: FollowerProposal(
                time.time(), "GOTO", "on SUPER's trajectory", v, 0.0, goal_source="external",
                external_goal={"goal": {"id": self.tf.goals[-1][0]}},
                geofence={"min_z_m": self.cfg.geofence.min_alt_m, "max_z_m": self.cfg.geofence.max_alt_m})
            s.start_mission(MissionSpec(type="goto_point", point_xy=[float(ahead[0]), float(ahead[1])], require_approval=False))
            self.assertTrue(self.wait(lambda: any(c and "xy" in c for c in calls), 10))
            s.stop_mission("test over")
            c = next(c for c in calls if c and "xy" in c)
            self.assertAlmostEqual(c["coast_s"], 3.0 + self.cfg.safety.latency_s)
            self.assertGreaterEqual(c["xy"], 0.0)
            self.assertIn("down", c)
            self.assertIsNotNone(s.status()["coast"])
        finally:
            s.stop_mission("test over")
            del self.tf.follower
            del s.link.coast_s
            del s.link.send_setpoint
            with s.link._lock:                                               # put the vehicle back where it was
                s.link.p[:] = pose0.t
                s.link.yaw = pose0.yaw
                s.link.target, s.link.target_yaw = pose0.t.copy(), pose0.yaw
        n = len(calls)
        self.assertTrue(self.wait(lambda: len(calls) == n, 1))               # the class's method again
        calls.clear()

    def test_preflight_shows_the_command_path(self):
        s = self.stack
        real = s.link

        class LiveMavros:
            """The real (kinematic) link underneath, reporting like a live MAVROS link on the console's MAVROS."""
            kind, mode, _state = "mavros", "live", {"connected": True, "armed": False, "mode": "LOITER"}

            def __init__(self, cmd, hz):
                self.cmd, self.hz = cmd, hz

            def __getattr__(self, k):
                return getattr(real, k)

            def state(self):
                return {**real.state(), **self._state, "mavros_msgs": True}

            def info(self):
                return {**real.info(), "pose_hz": self.hz, "command": self.cmd}
        cmd = {"live_capable": True, "commanding": False, "interface": "velocity",
               "interface_note": "/mavros/setpoint_velocity/cmd_vel_unstamped", "rate_request": {"hz": 30.0},
               "direction_fault": None}
        cases = [(cmd, 30.0, "ok", "velocity via /mavros/setpoint_velocity/cmd_vel_unstamped; pose 30 Hz; commanding OFF"),
                 (cmd, 2.0, "warn", "pose 2 Hz (needs 10; asked for 30.0 Hz)"),
                 ({**cmd, "interface": None, "interface_note": "nothing subscribes"}, 30.0, "fail", "no setpoint interface"),
                 ({**cmd, "direction_fault": "velocity commands move the drone the wrong way"}, 30.0, "fail", "wrong way")]
        try:
            for c, hz, status, text in cases:
                s.link = LiveMavros(c, hz)
                row = next(r for r in s.preflight() if r["name"] == "Command path")
                self.assertEqual(row["status"], status, row)
                self.assertIn(text, row["value"])
        finally:
            s.link = real

    def test_a_fault_in_the_control_loop_is_reported_and_survived(self):
        s = self.stack
        s.link.state = lambda: 1 / 0
        try:
            self.assertTrue(self.wait(lambda: s.control_error is not None, 3))
            self.assertIn("ZeroDivisionError", s.control_error[1])
            self.assertFalse(s.sent)
        finally:
            del s.link.state                                                 # the class's method again
        row = next(r for r in s.preflight() if r["name"] == "Control loop")
        self.assertEqual(row["status"], "fail")                              # the checklist says what happened
        self.assertIn("ZeroDivisionError", row["value"])
        s.rates["control"].hz = 0.0
        self.assertTrue(self.wait(lambda: s.rates["control"].as_dict()["hz"] > 5.0, 6))   # the loop is still running
        s.control_error = None


if __name__ == "__main__":
    unittest.main()
