"""Unit tests for the flight-test features: action descriptions, far-target (bearing) math, Molmo2 point
choice without depth, and the console's access control (no camera, VLM or ROS needed).

    env -u PYTHONPATH venv/bin/python -m unittest -v tests.test_flight"""
import http.client
import json
import math
import sys
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentic_nav import actions  # noqa: E402
from agentic_nav.config import load_config  # noqa: E402
from agentic_nav.fc_link import NullLink  # noqa: E402
from tests.fakes import PointMassLink  # noqa: E402
from agentic_nav.geometry import Pose  # noqa: E402
from agentic_nav.mission import Mission, MissionSpec  # noqa: E402
from agentic_nav.planner import Setpoint  # noqa: E402
from agentic_nav.safety import SafetyResult  # noqa: E402
from agentic_nav.vlm import Sighting, choose_far_point  # noqa: E402


class ActionTests(unittest.TestCase):
    def setUp(self):
        self.pose = Pose.from_xyz_yaw(time.time(), (0.0, 0.0, 1.5), math.radians(90))     # facing north

    def test_relative_motion_in_body_frame(self):
        sp = Setpoint(np.array([-0.5, 1.0, 2.0]), math.radians(120), "FOLLOW", "")
        a = actions.describe(self.pose, sp, SafetyResult(sp, False, []), False, NullLink())
        r = a["relative"]
        self.assertAlmostEqual(r["forward_m"], 1.0, places=2)      # north = forward
        self.assertAlmostEqual(r["left_m"], 0.5, places=2)         # west = left when facing north
        self.assertAlmostEqual(r["up_m"], 0.5, places=2)
        self.assertAlmostEqual(r["turn_deg"], 30.0, places=1)      # +30 deg = counter-clockwise = left
        self.assertIn("1.0 m forward", a["text"])
        self.assertIn("0.5 m left", a["text"])
        self.assertIn("climb 0.5 m", a["text"])
        self.assertIn("turn left 30°", a["text"])
        self.assertEqual(a["status"], "SHADOW")                    # the bench link only ever proposes

    def test_status_and_brake(self):
        sp = Setpoint(np.array([0.0, 0.0, 1.5]), math.radians(90), "HOLD", "")
        k = PointMassLink()
        a = actions.describe(self.pose, sp, SafetyResult(sp, False, []), True, k)
        self.assertEqual(a["status"], "SENT")
        self.assertTrue(a["text"].startswith("Hold position"))
        a = actions.describe(self.pose, sp, SafetyResult(sp, True, ["camera stale (0.90 s)"]), False, k)
        self.assertEqual(a["status"], "BLOCKED")
        self.assertTrue(a["text"].startswith("SAFETY BRAKE: camera stale"))

    def test_action_log_dedup(self):
        log = actions.ActionLog()
        sp = Setpoint(np.array([0.0, 1.0, 1.5]), math.radians(90), "FOLLOW", "")
        a = actions.describe(self.pose, sp, SafetyResult(sp, False, []), False, NullLink())
        for _ in range(5):
            log.offer("APPROACH", dict(a))                          # same action, same second: one entry
        self.assertEqual(len(log.recent()), 1)
        log.offer("HOLD", dict(a, mode="HOLD"))
        self.assertEqual(len(log.recent()), 2)


class _Api:
    """The bits of the stack a Mission touches in these tests."""
    link = NullLink()

    def log_event(self, e):
        pass

    def log_sighting(self, s, state):
        pass

    def set_home(self, xy):
        pass

    def request_locate(self, *a, **k):
        return False

    def request_ask(self, *a, **k):
        return False


class MissionInputTests(unittest.TestCase):
    def test_non_sighting_answer_during_search_is_ignored(self):
        """A free-text answer (e.g. an operator question) arriving in SEARCH must not crash the mission."""
        from agentic_nav.mission import TickInput
        from agentic_nav.vlm import VlmRequest
        cfg = load_config()
        m = Mission(MissionSpec(type="goto_object", target="chair"), cfg, _Api())
        pose = Pose.from_xyz_yaw(time.time(), (0.0, 0.0, 1.0), 0.0)

        def tick():
            return m.tick(TickInput(time.time(), 0.1, pose, 0.0, None, 1.0, None, {"armed": False}))
        tick()
        self.assertEqual(m.state, "SEARCH")
        m.deliver(VlmRequest("ask", "what is this?", None, pose, 0.0, tag="console"),
                  {"kind": "ask", "question": "what is this?", "answer": "a chair", "ok": True, "tag": "console"})
        tick()
        self.assertEqual(m.state, "SEARCH")


class FarTargetMathTests(unittest.TestCase):
    def mission(self, **over):
        cfg = load_config(overrides=[f"{k}={v}" for k, v in over.items()])
        m = Mission(MissionSpec(type="goto_object", target="red car", standoff_m=3.0), cfg, _Api())
        m.home_xy = np.zeros(2)
        return m

    def test_ground_range_bounds_the_target(self):
        m = self.mission()
        down = math.radians(6.0)                                    # ray 6 deg below the horizon, camera 3 m up
        s = Sighting("red car", 1, 0.0, False, "", [(320, 300)], [None], [None],
                     camera_xyz=np.array([0.0, 0.0, 3.0]), rays_w=[np.array([0.0, math.cos(down), -math.sin(down)])],
                     far_idx=0)
        self.assertAlmostEqual(m._ground_range(s), 3.0 / math.tan(down), places=3)
        s.rays_w = [np.array([0.0, 1.0, 0.05]) / np.linalg.norm([0.0, 1.0, 0.05])]   # above the horizon
        self.assertIsNone(m._ground_range(s))

    @staticmethod
    def costmap(known=None, occupied=None):
        """60 x 60 m map at 0.1 m (origin -30, -30), all observed and free unless told otherwise."""
        from agentic_nav.mapping import GridSnapshot
        from agentic_nav.planner import build_costmap
        n = 600
        occ = np.zeros((n, n), bool) if occupied is None else occupied
        kn = np.ones((n, n), bool) if known is None else known
        snap = GridSnapshot(time.time(), np.array([-30.0, -30.0]), 0.1, occ, kn, (1.5, 4.0))
        return build_costmap(snap, load_config().planner)

    def test_step_is_capped_by_geofence_and_ground_range(self):
        m = self.mission(**{"geofence.radius_m": 25.0, "mission.far_step_m": 4.0})
        d, cm = np.array([0.0, 1.0]), self.costmap()
        hop, step, why = m._far_hop(np.array([0.0, 10.0]), d, None, cm)
        self.assertAlmostEqual(step, 4.0)
        np.testing.assert_allclose(hop, [0.0, 14.0])
        hop, step, why = m._far_hop(np.array([0.0, 22.0]), d, None, cm)         # 1 m inside the 25 m fence
        self.assertAlmostEqual(step, 2.0, places=6)
        self.assertEqual(why, "geofence")
        hop, step, why = m._far_hop(np.array([0.0, 10.0]), d, 5.0, cm)          # target at most 5 m away
        self.assertAlmostEqual(step, 5.0 - 3.0 - 0.5)                            # minus standoff and 0.5 m
        hop, step, why = m._far_hop(np.array([0.0, 23.6]), d, None, cm)         # no room left
        self.assertIsNone(hop)

    def test_never_steps_into_unseen_space(self):
        """No depth toward the target (blocked lens, or a target the depth camera cannot see): no step, or a
        step that stops where the observed free space ends."""
        m = self.mission(**{"geofence.radius_m": 25.0, "mission.far_step_m": 4.0})
        d = np.array([0.0, 1.0])
        hop, step, why = m._far_hop(np.array([0.0, 0.0]), d, None, self.costmap(known=np.zeros((600, 600), bool)))
        self.assertIsNone(hop)
        self.assertIn("not seen free space", why)
        known = np.zeros((600, 600), bool)
        known[:, :300 + 22] = True                    # observed up to y = 2.2 m: a target with no depth there
        hop, step, why = m._far_hop(np.array([0.0, 0.0]), d, None, self.costmap(known=known))
        self.assertIsNotNone(hop)
        self.assertLessEqual(hop[1], 2.2)
        self.assertEqual(why, "observed free space ends")
        # a target with no depth 3 m ahead leaves a shadow behind it: no step may cross it, even sideways
        known = np.ones((600, 600), bool)
        known[296:305, 330:360] = False               # x -0.4..0.5, y 3..6: the object and its shadow
        hop, step, why = m._far_hop(np.array([0.0, 0.0]), d, None, self.costmap(known=known))
        self.assertIsNotNone(hop)
        cm = self.costmap(known=known)
        self.assertTrue(m._seen_free_line(cm, np.zeros(2), hop))
        line = np.linspace([0.0, 0.0], hop, 200)
        in_shadow = (np.abs(line[:, 0] - 0.05) < 0.45) & (line[:, 1] > 3.0) & (line[:, 1] < 6.0)
        self.assertFalse(in_shadow.any(), f"the step to {hop} crosses the unseen object")

    def test_far_point_choice(self):
        s = Sighting("red car", 1, 0.0, False, "", [(100, 240), (600, 240)], [None, None], [None, None],
                     camera_xyz=np.array([0.0, 0.0, 3.0]),
                     rays_w=[np.array([-0.5, 0.866, 0.0]), np.array([0.5, 0.866, 0.0])])
        self.assertEqual(choose_far_point(s, prefer_w=np.array([10.0, 17.0, 3.0])), 1)    # toward the east one
        self.assertEqual(choose_far_point(s, prefer_w=np.array([-10.0, 17.0, 3.0])), 0)


class ObjectEdgeTests(unittest.TestCase):
    def snap(self):
        from agentic_nav.mapping import GridSnapshot
        occ = np.zeros((200, 200), bool)                     # 0.1 m cells, origin (-10, -10)
        occ[150:160, 150:160] = True                          # a 1 x 1 m box at x, y in [5, 6]
        occ[160:200, 158:160] = True                          # a wall touching it, running east for 4 m
        occ[100:103, 50:53] = True                            # something unrelated
        return GridSnapshot(time.time(), np.array([-10.0, -10.0]), 0.1, occ, np.ones_like(occ), (0.4, 8.0))

    def test_edge_nearest_the_drone(self):
        from agentic_nav.planner import object_edge_point
        e = object_edge_point(self.snap(), (5.5, 5.5), (0.0, 5.5))        # pointed at the middle of the top
        np.testing.assert_allclose(e, [5.05, 5.55], atol=0.11)
        e = object_edge_point(self.snap(), (5.5, 5.5), (5.5, 0.0))        # approached from the south
        self.assertAlmostEqual(e[1], 5.05, delta=0.06)

    def test_touching_wall_is_cut_and_flat_target_has_no_edge(self):
        from agentic_nav.planner import object_edge_point
        e = object_edge_point(self.snap(), (5.5, 5.5), (12.0, 5.9))       # the wall runs toward this drone
        self.assertLess(np.linalg.norm(e - [5.5, 5.5]), 3.0 + 0.15, "the blob must stop 3 m from the target")
        self.assertIsNone(object_edge_point(self.snap(), (-5.0, -5.0), (0.0, 0.0)))


class ObjectExtentTests(unittest.TestCase):
    def test_surface_stops_at_depth_jumps_and_ground(self):
        from agentic_nav.geometry import CameraModel
        from agentic_nav.vlm import object_extent
        cfg = load_config()
        K = {"fx": 600.0, "fy": 600.0, "cx": 320.0, "cy": 240.0, "width": 640, "height": 480}
        cam = CameraModel.from_cfg(K, cfg.camera)
        pose = Pose.from_xyz_yaw(time.time(), (0.0, 0.0, 1.0), math.radians(90))      # facing north, 1 m up
        depth = np.full((480, 640), 6.0, np.float32)                                    # a wall at 6 m
        rows = np.arange(480)[:, None]
        floor = np.where(rows > 245, (1.0 + 0.05) * 600.0 / np.maximum(rows - 240.0, 1e-3), 99.0)
        depth = np.minimum(depth, np.broadcast_to(floor, depth.shape)).astype(np.float32)   # the floor below the horizon
        depth[150:300, 300:345] = 5.0                                                   # a chair at 5 m
        depth[280:330, 240:420] = 3.0                                                   # a table at 3 m in front of it
        depth[100:110, 100:110] = 0.0                                                   # a hole elsewhere
        ext = object_extent(depth, cam, pose, 322, 200, ground_z=0.0, min_height=0.3)
        self.assertIsNotNone(ext)
        dist = np.linalg.norm(ext - pose.t[:2], axis=1)          # the camera sits 0.2 m ahead: chair at 5.2 m
        self.assertGreater(dist.min(), 5.1, "the table in front (3.2 m) must not be part of the chair")
        self.assertLess(dist.max(), 5.3, "the wall behind (6.2 m) must not be part of the chair")
        self.assertLess(np.ptp(ext[:, 0]), 0.5, "only the chair's width")

    def test_large_box_seen_from_above_keeps_its_near_edge(self):
        """Drone 3 m up, 5.6 m from a 2 x 2 x 1.5 m box, Molmo2 pointing at the middle of the top (~7 m away): the
        surface must reach the box's near edge (~5.8 m away; a depth band around the point cut it off, 2026-11-05).
        (Closer than ~3.8 m a level camera does not see the near edge below it at all: Goal.add_extent keeps the
        edge from the earlier, farther views.)"""
        from agentic_nav.geometry import CameraModel
        from agentic_nav.vlm import object_extent
        cfg = load_config()
        K = {"fx": 603.79, "fy": 603.17, "cx": 330.25, "cy": 253.6, "width": 640, "height": 480}
        cam = CameraModel.from_cfg(K, cfg.camera)
        lo, hi = np.array([4.0, 19.0, 0.0]), np.array([6.0, 21.0, 1.5])                  # the box, on flat ground
        pose = Pose.from_xyz_yaw(time.time(), (1.5, 14.0, 3.0), math.atan2(6.0, 3.5))   # facing the box centre
        R, t = cam.cam_to_world(pose)
        # its depth image, by ray casting (it was rendered by the removed Python simulator)
        vs, us = np.mgrid[0:480, 0:640].astype(float)
        rays = np.stack([(us - K["cx"]) / K["fx"], (vs - K["cy"]) / K["fy"], np.ones_like(us)], axis=-1)
        D = rays @ R.T
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (lo - t) / D, (hi - t) / D
            near = np.nanmax(np.minimum(t1, t2), axis=-1)
            far = np.nanmin(np.maximum(t1, t2), axis=-1)
            ground = np.where(D[..., 2] < -1e-6, -t[2] / D[..., 2], np.inf)
        depth = np.minimum(np.where((near <= far) & (near > 0), near, np.inf), ground)
        depth = np.where(np.isfinite(depth) & (depth < 20.0), depth, 0.0).astype(np.float32)
        u, v, _ = cam.world_to_pixel(pose, np.array([5.0, 20.0, 1.5]))                   # middle of the top face
        ext = object_extent(depth, cam, pose, float(u[0]), float(v[0]), 0.0, 0.4)
        self.assertIsNotNone(ext)
        edge = ext[np.argmin(np.linalg.norm(ext - pose.t[:2], axis=1))]
        true = float(np.linalg.norm(np.maximum(np.maximum(lo[:2] - pose.t[:2], 0.0), pose.t[:2] - hi[:2])))
        self.assertLess(np.linalg.norm(edge - pose.t[:2]) - true, 0.15,
                        f"edge {np.round(edge, 2)} is {np.linalg.norm(edge - pose.t[:2]):.2f} m away, the box {true:.2f} m")


class TrackerHandoffTests(unittest.TestCase):
    def test_lock_uses_the_nearest_frame_with_the_object(self):
        """YOLO saw the chair only in frames 10 and 21; Molmo2 answered about frame 15 or 16."""
        from agentic_nav.detector import TargetTracker
        tr = TargetTracker(load_config().detector)
        chair = np.array([[560, 225, 639, 388, 7, 0.6, 56, 0]], float)      # x0 y0 x1 y1 id score cls idx
        tv = np.array([[612, 172, 639, 224, 1, 0.5, 62, 0]], float)
        for s in range(10, 22):
            tr.history.append((s, float(s), np.vstack([tv, chair]) if s in (10, 21) else tv))
        self.assertEqual(tr.lock_at(15, 613, 310), 7)                     # frame 10 is 5 frames away
        tr.unlock()
        tr.history.clear()
        for s in range(10, 30):
            tr.history.append((s, float(s), np.vstack([tv, chair]) if s == 10 else tv))
        self.assertIsNone(tr.lock_at(16, 613, 310), "6 frames away is too far")
        self.assertEqual(tr.lock_at(16, 620, 200), 1, "the tv is in every frame")


class GoalExtentTests(unittest.TestCase):
    def test_union_keeps_the_near_edge_seen_from_farther_away(self):
        from agentic_nav.mission import Goal
        g = Goal(np.array([5.0, 20.0, 1.5]), time.time(), "vlm", standoff=3.0)
        g.add_extent(np.array([[4.0, 19.0], [5.0, 19.0], [4.0, 20.0]]))      # far view: the near corner
        g.add_extent(np.array([[4.6, 19.6], [5.5, 20.4]]))                  # close view: only the far part
        g.add_extent(None)
        drone = np.array([3.0, 17.2])
        edge = g.extent_xy[np.argmin(np.linalg.norm(g.extent_xy - drone, axis=1))]
        np.testing.assert_allclose(edge, [4.0, 19.0])
        g.add_extent(np.random.default_rng(0).uniform(4, 6, (5000, 2)))
        self.assertLessEqual(len(g.extent_xy), 2000)


class AskWithoutPoseTests(unittest.TestCase):
    def test_question_needs_no_pose(self):
        """The console's 'Ask Molmo2' must work before the drone's pose arrives (it said 'busy', 2026-11-05)."""
        from types import SimpleNamespace
        from agentic_nav.stack import NavStack
        got = []
        dummy = SimpleNamespace(_pose_for=lambda f: (None, math.inf),
                                vlm=SimpleNamespace(submit=lambda r: got.append(r) or True))
        self.assertTrue(NavStack.request_ask(dummy, "What is this?", SimpleNamespace(seq=1, stamp=0.0), "console"))
        self.assertEqual((got[0].kind, got[0].target, got[0].tag), ("ask", "What is this?", "console"))


class TrimRepetitionTests(unittest.TestCase):
    def test_loop_is_cut(self):
        from agentic_nav.vlm import trim_repetition
        loop = ("The shelf contains several items:\n\nBooks\nA box\nA computer tower power supply case\n"
                + "A computer tower power supply case\n" * 7 + "A computer tower")
        out = trim_repetition(loop)
        self.assertEqual(out.count("A computer tower power supply case"), 1)
        self.assertTrue(out.endswith("..."))
        self.assertEqual(trim_repetition("Yes."), "Yes.")
        self.assertEqual(trim_repetition("The objects closest are a tower and a strip."),
                         "The objects closest are a tower and a strip.")


class _StubStack:
    def status(self):
        return {"ok": True}

    def preflight(self, system=None):
        return []


class ConsoleAccessTests(unittest.TestCase):
    """Bound to all interfaces, the console serves this machine freely and others only with the token."""

    @classmethod
    def setUpClass(cls):
        from agentic_nav.console import local_addresses, serve
        cls.port = 18094
        cls.httpd = serve(_StubStack(), cls.port, host="0.0.0.0")
        cls.lan = (local_addresses() or [None])[0]
        cls.token = cls.httpd.urls[-1].split("token=")[-1] if len(cls.httpd.urls) > 1 else None

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def get(self, host, path, headers=None):
        c = http.client.HTTPConnection(host, self.port, timeout=5)
        c.request("GET", path, headers=headers or {})
        r = c.getresponse()
        body = r.read()
        c.close()
        return r.status, r.getheader("Set-Cookie"), body

    def test_localhost_needs_no_token(self):
        st, _, body = self.get("127.0.0.1", "/api/status")
        self.assertEqual(st, 200)
        self.assertTrue(json.loads(body)["ok"])

    def test_other_machines_need_the_token(self):
        if self.lan is None or self.token is None:
            self.skipTest("no LAN address on this machine")
        st, _, _ = self.get(self.lan, "/api/status")
        self.assertEqual(st, 403)
        st, _, _ = self.get(self.lan, "/api/status?token=wrong")
        self.assertEqual(st, 403)
        st, cookie, _ = self.get(self.lan, f"/?token={self.token}")
        self.assertEqual(st, 200)
        self.assertIn("hn_token=", cookie)
        self.assertIn("HttpOnly", cookie)
        st, _, _ = self.get(self.lan, "/api/status", {"Cookie": f"hn_token={self.token}"})
        self.assertEqual(st, 200)

    def test_cross_site_post_refused(self):
        if self.lan is None or self.token is None:
            self.skipTest("no LAN address on this machine")
        c = http.client.HTTPConnection(self.lan, self.port, timeout=5)
        c.request("POST", "/api/mission/stop", body="{}", headers={
            "Content-Type": "application/json", "Cookie": f"hn_token={self.token}", "Origin": "http://evil.example"})
        self.assertEqual(c.getresponse().status, 403)
        c.close()


if __name__ == "__main__":
    unittest.main()
