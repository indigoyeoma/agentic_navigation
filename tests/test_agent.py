"""The agent harness (agentic_nav/agent/): tools, memory, policy text, and the instruction mission in closed loop.

    venv/bin/python -m unittest tests.test_agent

Everything runs without the model server: the tools are checked against ray-cast boxes whose truth is known
(tests/fakes.py). The instruction mission flown end to end is checked in Gazebo (scripts/run_gazebo.sh).
"""
import json
import math
import sys
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentic_nav.agent import tools as T  # noqa: E402
from agentic_nav.agent.memory import TILE_H, TILE_W, Memory, mosaic, render_map  # noqa: E402
from agentic_nav.agent.policy import (TOOLS, Turn, TurnContext, build_prompt, decision_schema, parse_decision,  # noqa: E402
                                      point_phrase, reach_phrase, stop_question)
from agentic_nav.config import load_config  # noqa: E402
from agentic_nav.geometry import CameraModel, Pose, rpy_to_R  # noqa: E402
from agentic_nav.mapping import VoxelMap, depth_to_rays  # noqa: E402
from agentic_nav.planner import build_costmap  # noqa: E402
from tests.fakes import D435I_K, SCENES, BoxScene  # noqa: E402


class Scene:
    """One decision point in a ray-cast scene: views, map, costmap."""

    def __init__(self, world="two_rooms", xy=(0.0, 0.0), yaw_deg=90.0, n_views=6, alt=1.5):
        self.cfg = load_config()
        self.world = BoxScene(SCENES[world])
        self.cam = CameraModel.from_cfg(dict(D435I_K), self.cfg.camera)
        ren = self.world
        vmap = VoxelMap(self.cfg.map)
        self.views = {}
        for name, (rel, _word) in T.view_layout(n_views).items():
            pose = Pose(time.time(), np.array([xy[0], xy[1], alt]), rpy_to_R(0, 0, math.radians(yaw_deg + rel)))
            rgb, depth = ren.render(*self.cam.cam_to_world(pose))
            self.views[name] = T.View(name, rgb, depth, pose, self.cam, pose.stamp)
            pts, hit, origin = depth_to_rays(depth, self.cam, pose, 4, self.cfg.camera.min_depth_m, self.cfg.camera.max_depth_m)
            vmap.recenter(pose.t[:2])
            vmap.integrate(pts, hit, origin, pose.stamp)
        self.pose = self.views["A"].pose
        self.cm = build_costmap(vmap.snapshot(alt), self.cfg.planner)

    def pixel(self, view, world_point):
        u, v, front = self.cam.world_to_pixel(self.views[view].pose, world_point)
        assert front[0], "the point is behind this view"
        return float(u[0]), float(v[0])

    def move(self, view, u, v, **kw):
        return T.resolve_move(self.views[view], u, v, self.pose, self.cfg, self.cm, home_xy=np.zeros(2), **kw)


class ToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = Scene()                      # two_rooms, at home, facing north: red box front-right, doorway ahead

    def test_step_quantisation_is_the_papers_formula(self):
        q = T.quantize_step
        self.assertAlmostEqual(q(10.0, 0.9, 3.0, 0.25), 3.0)             # capped at the largest step
        self.assertAlmostEqual(q(2.0, 0.9, 3.0, 0.25), 1.0)              # 1.1 m usable -> 4 quanta
        self.assertAlmostEqual(q(0.8, 0.9, 3.0, 0.25), 0.0)              # inside the stopping margin
        self.assertAlmostEqual(q(math.inf, 0.0, 3.0, 0.25), 3.0)         # a bearing without a distance

    def test_depth_stats(self):
        d = np.zeros((20, 20), np.float32)
        d[8:13, 8:13] = 2.0
        d[10, 10] = 1.5
        st = T.depth_stats(d, 10, 10)
        self.assertEqual(st["n"], 25)
        self.assertAlmostEqual(st["min"], 1.5)
        self.assertAlmostEqual(st["median"], 2.0)
        self.assertAlmostEqual(st["mean"], (24 * 2.0 + 1.5) / 25, places=5)
        self.assertIsNone(T.depth_stats(d, 2, 2))                        # a hole
        self.assertIsNone(T.depth_stats(d, 40, 5))                       # outside the image

    def test_move_toward_an_object_stops_short_of_it(self):
        s = self.s
        box = s.world.find("red box")[0]
        u, v = s.pixel("F", [box.center[0], box.center[1], 0.8])
        mv = s.move("F", u, v)
        self.assertTrue(mv.ok, mv.reason)
        self.assertEqual(mv.code, "execute")
        true_range = box.surface_distance((0, 0))
        self.assertLess(abs(mv.target_range_m - true_range), 0.25)       # the pixel's depth is the box's face
        self.assertLessEqual(mv.distance_m, min(s.cfg.agent.max_step_m, true_range - s.cfg.agent.stop_margin_m) + 1e-6)
        self.assertAlmostEqual(mv.distance_m / s.cfg.agent.step_quantum_m, round(mv.distance_m / s.cfg.agent.step_quantum_m))
        self.assertGreaterEqual(box.surface_distance(mv.goal_xy), s.cfg.agent.stop_margin_m - 0.05)
        want = math.degrees(math.atan2(box.center[1], box.center[0])) - 90.0
        self.assertLess(abs(mv.bearing_deg - want), 6.0)                 # relative to the heading (north)
        self.assertTrue(mv.plan.ok)
        self.assertIn("Execute: fly", mv.text())

    def test_a_far_pixel_is_a_bearing_flown_one_full_step(self):
        s = self.s
        u, v = s.pixel("A", [1.5, 12.0, 1.5])                            # through the doorway, 12 m away
        self.assertEqual(float(s.views["A"].depth[int(v), int(u)]), 0.0)  # beyond the depth range
        mv = s.move("A", u, v)
        self.assertTrue(mv.ok, mv.reason)
        self.assertTrue(mv.far)
        self.assertIsNone(mv.target_w)
        self.assertAlmostEqual(mv.distance_m, s.cfg.agent.max_step_m)

    def test_ground_points_take_no_stopping_margin(self):
        s = self.s
        u, v = s.pixel("A", [0.0, 5.0, 0.0])                             # the floor 5 m ahead
        mv = s.move("A", u, v)
        self.assertTrue(mv.ok and mv.on_ground, mv.reason)
        self.assertAlmostEqual(mv.distance_m, 3.0)
        near = s.move("A", *s.pixel("A", [0.0, 4.2, 0.0]))
        self.assertTrue(near.on_ground)
        self.assertAlmostEqual(near.distance_m, 3.0)                     # min(3, 4.2), no 0.9 m taken off

    def test_refusals_say_why(self):
        s = self.s
        sky = s.move("A", 320, 5)                                        # 21 deg above the horizon, no depth
        self.assertFalse(sky.ok)
        self.assertEqual(sky.code, "no_depth_ray")
        self.assertTrue(s.move("A", *s.pixel("A", [1.5, 12.0, 2.0])).ok)   # just above the horizon: a far bearing
        self.assertEqual(s.move("A", 900, 100).code, "off_image")
        no_map = T.resolve_move(s.views["A"], 320, 400, s.pose, s.cfg, None)
        self.assertEqual(no_map.code, "no_map")
        # 1.1 m from the south wall: the stopping margin leaves nothing to fly
        near = Scene("two_rooms", xy=(0.0, -0.3))
        wall = near.move("D", 320, 200)
        self.assertFalse(wall.ok)
        self.assertEqual(wall.code, "too_close")
        self.assertIn("call stop", wall.reason)
        self.assertTrue(wall.text().startswith("Reselect:"))

    def test_fence_and_people_are_checked(self):
        s = self.s
        u, v = s.pixel("A", [0.0, 5.0, 0.0])
        cfg = load_config(overrides=["geofence.radius_m=2.0"])
        fenced = T.resolve_move(s.views["A"], u, v, s.pose, cfg, s.cm, home_xy=np.zeros(2))
        self.assertTrue(fenced.ok)                                       # shortened to stay inside the fence
        self.assertLessEqual(fenced.distance_m, 2.0)
        self.assertGreater(fenced.shortened_m, 0.9)
        person = s.move("A", u, v, people_xy=[np.array([0.0, 3.5])])
        self.assertTrue(person.ok)
        self.assertGreaterEqual(float(np.linalg.norm(person.goal_xy - [0.0, 3.5])), s.cfg.safety.person_keepout_m - 1e-6)
        blocked = s.move("A", u, v, people_xy=[np.array([0.0, 1.2])])    # someone 1.2 m ahead, on the way
        self.assertFalse(blocked.ok)
        self.assertEqual(blocked.code, "person")
        self.assertIn("passes", blocked.reason)

    def test_a_blocked_line_to_a_connected_place_is_left_to_super(self):
        """Since 30 November 2026 no 2-D route is planned: a goal behind an obstacle is accepted when free space
        connects it to the drone (SUPER plans the way round when the move is flown; a move it cannot fly ends early
        and the model is told), and the goal itself keeps the clearance."""
        s = Scene("lab_room")                                            # the table stands 2.5 m ahead
        table = s.world.find("table")[0]
        mv = s.move("A", 320.0, 150.0)                                   # the wall beyond the table, 7 m away
        self.assertTrue(mv.ok, mv.reason)
        self.assertGreaterEqual(table.surface_distance(mv.goal_xy), s.cfg.safety.min_clearance_m - 0.1)
        self.assertGreater(mv.shortened_m, 1.0)                          # its far side is in the table's keep-out
        self.assertIn("less than asked", mv.text())
        self.assertIn("SUPER plans the way", mv.plan.reason)
        # a bearing straight at a post 1.5 m ahead, free space all around it: accepted at the full step, the way
        # round is SUPER's (no route length); with the post's row closed off into a wall, only the straight part
        # short of it is accepted
        from agentic_nav.mapping import GridSnapshot
        pose = Pose.from_xyz_yaw(time.time(), (0.0, 0.0, 1.5), math.pi / 2)              # facing north
        view = T.View("A", np.zeros((480, 640, 3), np.uint8), np.zeros((480, 640), np.float32), pose,
                      CameraModel.from_cfg(D435I_K, s.cfg.camera))
        for wall in (False, True):
            occ = np.zeros((120, 120), bool)
            occ[59:62, 74:77] = True                                     # the post around (0, 1.5)
            if wall:
                occ[:, 74:77] = True
            cm = build_costmap(GridSnapshot(time.time(), np.array([-6.0, -6.0]), 0.1, occ, np.ones_like(occ),
                                            (0.5, 2.3)), s.cfg.planner)
            r = T.resolve_move(view, 320.0, 240.0, pose, s.cfg, cm, home_xy=np.zeros(2))
            self.assertTrue(r.ok, r.reason)
            self.assertTrue(r.far)
            if not wall:
                self.assertAlmostEqual(r.distance_m, s.cfg.agent.max_step_m)
                self.assertIsNone(r.route_m)
                self.assertIn("around an obstacle", r.plan.reason)
            else:
                self.assertLess(r.distance_m, 1.0)
                self.assertEqual(r.route_m, r.distance_m)
        # straight at the table's face, 2.5 m away: 0.9 m short of it
        face = s.move("A", *s.pixel("A", [0.0, 2.5, 1.0]))
        self.assertTrue(face.ok, face.reason)
        self.assertAlmostEqual(face.distance_m, 1.5)
        # from 1.2 m in front of the table nothing closer is allowed, and the refusal says what to do
        close = Scene("lab_room", xy=(0.0, 1.3))
        ref = close.move("A", *close.pixel("A", [0.0, 2.5, 1.3]))
        self.assertFalse(ref.ok)
        self.assertIn(ref.code, ("too_close", "at_target"))
        self.assertIn("call stop", ref.reason)

    def test_query_depth_reports_depth_and_previews_the_move(self):
        s = self.s
        box = s.world.find("red box")[0]
        u, v = s.pixel("F", [box.center[0], box.center[1], 0.8])
        res = T.query_depth(s.views["F"], [(u, v), (320, 5)], s.pose, s.cfg, s.cm, home_xy=np.zeros(2))
        self.assertEqual(len(res), 2)
        self.assertLess(abs(res[0]["depth"]["median"] - res[0]["preview"]["target_range_m"]), 0.6)
        self.assertTrue(res[0]["preview"]["ok"])
        self.assertIsNone(res[1]["depth"])
        text = T.depth_text("F", "red box", res)
        self.assertIn("m away", text)
        self.assertIn("Execute", text)
        self.assertIn("nothing like that", T.depth_text("F", "unicorn", []))

    def test_view_layouts(self):
        self.assertEqual(list(T.view_layout(1)), ["A"])
        self.assertEqual([d for d, _ in T.view_layout(4).values()], [0.0, 90.0, 180.0, -90.0])
        six = [d for d, _ in T.view_layout(6).values()]
        self.assertEqual(sorted(d % 360 for d in six), [0.0, 60.0, 120.0, 180.0, 240.0, 300.0])
        hfov = 2 * math.degrees(math.atan(D435I_K["width"] / 2 / D435I_K["fx"]))
        self.assertLess(60.0 - hfov, 5.0)                                # six views: gaps under 5 degrees
        self.assertGreater(90.0 - hfov, 30.0)                            # four views: gaps over 30 degrees
        self.assertEqual(T.bearing_words(3), "straight ahead")
        self.assertEqual(T.bearing_words(-40), "40 deg to the right of ahead")


class MemoryTests(unittest.TestCase):
    def test_cache_is_bounded_and_places_stay(self):
        m = Memory(max_views=6)
        img = np.zeros((480, 640, 3), np.uint8)
        for k in range(4):
            m.add((k, 0), 0.0, k, {"A": img, "B": img, "C": img})
        self.assertEqual(len(m.nodes), 4)
        self.assertLessEqual(m.cached(), 6)
        self.assertEqual(m.nodes[-1].views.keys(), {"A", "B", "C"})      # never the newest
        self.assertEqual(m.nodes[0].views, {})
        image, why = m.recall(4, "B")
        self.assertEqual(image.shape, (TILE_H, TILE_W, 3))
        self.assertIsNone(why)
        self.assertIn("no longer kept", m.recall(1, "A")[1])
        self.assertIn("there is no place 9", m.recall(9, "A")[1])
        self.assertIn("has no view F", m.recall(4, "F")[1])

    def test_reframe_moves_places_and_headings(self):
        m = Memory()
        m.add((1.0, 0.0), 0.0, 0, {})
        m.reframe(lambda p: np.array([-p[1], p[0]]) + [5.0, 0.0])        # +90 deg, then 5 m east
        np.testing.assert_allclose(m.nodes[0].xy, [5.0, 1.0], atol=1e-9)
        self.assertAlmostEqual(m.nodes[0].yaw, math.pi / 2)

    def test_map_is_heading_up_with_numbered_places(self):
        s = Scene("two_rooms")
        m = Memory()
        m.add((0.0, -1.0), math.pi / 2, 0, {})
        img = render_map(s.cm.snap, m.nodes, (0.0, 0.0), math.pi / 2)
        self.assertEqual(img.shape, (TILE_H, TILE_W, 3))
        k = TILE_H / 16.0
        cx, cy = TILE_W // 2, TILE_H // 2
        self.assertEqual(tuple(img[cy + 2, cx]), (220, 30, 30))                       # the vehicle, in the middle
        self.assertEqual(tuple(img[int(cy + 1.0 * k), cx - 9]), (40, 110, 230))       # place 1, one metre behind
        # the east wall (x = 5) is to the right when facing north; the west wall to the left
        right = img[cy - 40, int(cx + 4.95 * k) - 3:int(cx + 4.95 * k) + 4]
        self.assertTrue((right.max(axis=1) < 60).any(), "east wall not drawn on the right")
        # facing east instead, that wall is at the top
        east = render_map(s.cm.snap, m.nodes, (0.0, 0.0), 0.0)
        top = east[int(cy - 4.95 * k) - 3:int(cy - 4.95 * k) + 4, cx + 30]
        self.assertTrue((top.max(axis=1) < 60).any(), "east wall not drawn ahead when facing east")
        self.assertEqual(render_map(None, [], (0, 0), 0.0).shape, (TILE_H, TILE_W, 3))

    def test_mosaic_is_one_image_with_every_tile(self):
        v = np.full((480, 640, 3), 200, np.uint8)
        mp = np.zeros((TILE_H, TILE_W, 3), np.uint8)
        one, labels = mosaic({"A": v}, mp, None, {"A": "ahead"})
        self.assertEqual(labels, ["VIEW A - ahead", "MAP - top view, red arrow = drone"])
        self.assertEqual(one.shape[1], 2 * TILE_W + 6)
        words = {k: w for k, (_d, w) in T.view_layout(6).items()}
        six, labels = mosaic({k: v for k in words}, mp, ("RECALL - place 1 view A", v), words)
        self.assertEqual(len(labels), 8)
        self.assertEqual(labels[1], "VIEW B - front-left")
        self.assertEqual(six.shape[:2], (2 * (TILE_H + 28) + 6, 4 * TILE_W + 18))
        self.assertEqual(six.dtype, np.uint8)


class PolicyTextTests(unittest.TestCase):
    def ctx(self, **kw):
        v = {"A": None, "B": None}
        base = dict(instruction="Fly to the red box.", image=None, tiles=["VIEW A - ahead", "MAP"], views=v,
                    tools=("move_to", "query_depth", "stop"), step=2, max_steps=14, done_lines=[(1, "move_to(A, 'x'): flew 2 m")],
                    turn_lines=["move_to(A, 'wall') -> Reselect: blocked"], n_nodes=2, max_step_m=3.0,
                    words={"A": "ahead", "B": "left"})
        base.update(kw)
        return TurnContext(**base)

    def test_prompt_carries_instruction_tools_and_history(self):
        p = build_prompt(self.ctx())
        self.assertEqual(p.count('"Fly to the red box."'), 2)            # at the start and again before the reply
        for part in ("VIEW A (camera ahead)", "VIEW B (camera left)", "- move_to:", "- query_depth:", "- stop:",
                     "Step 2 of at most 14", "1. move_to(A, 'x'): flew 2 m", "Reselect: blocked", "Do not repeat"):
            self.assertIn(part, p)
        self.assertNotIn("- recall:", p)                                 # not offered this turn
        self.assertNotIn("- look:", p)
        self.assertIn("RECALL", build_prompt(self.ctx(tiles=["VIEW A - ahead", "MAP", "RECALL - place 1 view A"])))
        self.assertLess(len(p), 2400)                                    # ~600 tokens: well inside the 4096 window

    def test_schema_lists_only_what_is_offered(self):
        sc = decision_schema(("move_to", "stop"), ["A", "B"], 3)
        self.assertEqual(sc["properties"]["tool"]["enum"], ["move_to", "stop"])
        self.assertEqual(sc["properties"]["view"]["enum"], ["A", "B"])
        self.assertEqual(list(sc["properties"])[:2], ["thought", "tool"])           # the reasoning comes first
        self.assertEqual(sc["properties"]["node"]["maximum"], 3)
        self.assertEqual(set(TOOLS), {"move_to", "query_depth", "recall", "look", "stop"})

    def test_parse_decision(self):
        ok = parse_decision(json.dumps({"thought": "box ahead", "tool": "move_to", "view": "A", "target": " the  red box ",
                                        "node": 0}), ("move_to", "stop"), ["A"])
        self.assertIsNone(ok.error)
        self.assertEqual((ok.tool, ok.view, ok.target), ("move_to", "A", "the red box"))
        bad = [('{"thought": "x", "tool": "mo', "not valid JSON"), ("[1]", "not a JSON object"),
               (json.dumps({"tool": "fly", "view": "A", "target": "x"}), "not one of the tools"),
               (json.dumps({"tool": "recall", "view": "A", "target": "x"}), "not one of the tools"),   # not offered
               (json.dumps({"tool": "move_to", "view": "C", "target": "x"}), "needs a view that is shown"),
               (json.dumps({"tool": "move_to", "view": "A", "target": ""}), "and a target"),
               (json.dumps({"tool": "move_to", "view": "A", "target": "None."}), "write what to fly toward"),
               (json.dumps({"tool": "query_depth", "view": "A", "target": "none"}), "write what to measure")]
        for text, why in bad:
            self.assertIn(why, parse_decision(text, ("move_to", "query_depth", "stop", "look"), ["A"]).error)
        self.assertIn("look needs view", parse_decision(json.dumps({"tool": "look", "view": "A"}), ("look",), ["A"]).error)
        self.assertIsNone(parse_decision(json.dumps({"tool": "stop"}), ("stop",), ["A"]).error)
        self.assertIsNone(parse_decision(json.dumps({"tool": "stop", "target": "none"}), ("stop",), ["A"]).error)
        sc = decision_schema(("move_to", "stop"), ["A"], 1)["properties"]["target"]
        self.assertEqual((sc["minLength"], sc["maxLength"]), (1, 60))      # the server enforces it: no empty targets

    def test_self_reference(self):
        from agentic_nav.agent.mission import is_self_reference
        for t in ("drone", "The drone.", "my current position", "itself", "here"):
            self.assertTrue(is_self_reference(t), t)
        for t in ("the other drone", "drone on the floor", "doorway", "red box", "person"):
            self.assertFalse(is_self_reference(t), t)

    def test_phrases(self):
        self.assertEqual(point_phrase("The red box."), "red box")
        self.assertEqual(reach_phrase("a doorway"), "place the drone should fly to in order to reach the doorway")
        q = stop_question("Fly to X.", [(1, "move_to(A, 'X'): flew 2 m")])
        self.assertIn('"Fly to X."', q)
        self.assertIn("flew 2 m", q)
        self.assertTrue(q.endswith("Answer yes or no."))
        self.assertIn("nothing yet", stop_question("Fly to X."))


class GroundingTests(unittest.TestCase):
    """policy.MolmoPolicy.ground: where the pixel of a target comes from (a stand-in backend; the "image" of a
    view is its name here)."""

    class Backend:
        def __init__(self, answers):
            self.answers, self.calls = answers, []

        def point(self, image, target, mode="fast", max_crops=None):
            self.calls.append((image, target))
            return {"points": [{"x": u, "y": v} for u, v in self.answers.get((image, target), [])],
                    "timing": {"model_ms": 10.0}}

    def ctx(self):
        views = {k: T.View(k, k, None, None, None) for k in "ABCDEF"}
        return TurnContext("go", None, [], views, ("move_to", "query_depth", "stop"), 1, 14, [], [], 1, 3.0)

    def test_the_thing_is_where_pointing_finds_it(self):
        from agentic_nav.agent.policy import MolmoPolicy
        b = self.Backend({("C", "table"): [(5, 6)]})
        t = MolmoPolicy(b).ground(self.ctx(), Turn(tool="move_to", view="A", target="the table"))
        self.assertEqual((t.view, t.view_asked, t.points, t.reached_by_place), ("C", "A", [(5.0, 6.0)], False))
        self.assertEqual([c[0] for c in b.calls], ["A", "B", "F", "C"])  # the named view, then its neighbours outward
        self.assertEqual(t.point_ms, 40.0)
        named = self.Backend({("A", "table"): [(1, 2)], ("C", "table"): [(5, 6)]})
        t = MolmoPolicy(named).ground(self.ctx(), Turn(tool="move_to", view="A", target="table"))
        self.assertEqual((t.view, t.view_asked, len(named.calls)), ("A", None, 1))

    def test_seen_nowhere_a_move_asks_for_the_place_to_fly_to(self):
        from agentic_nav.agent.policy import MolmoPolicy
        b = self.Backend({("A", reach_phrase("doorway")): [(300, 200)]})
        t = MolmoPolicy(b).ground(self.ctx(), Turn(tool="move_to", view="A", target="doorway"))
        self.assertTrue(t.reached_by_place)
        self.assertEqual((t.view, t.points, len(b.calls)), ("A", [(300.0, 200.0)], 7))
        # a measurement of a place nobody saw would be a made-up number: no fallback for query_depth
        b = self.Backend({("A", reach_phrase("doorway")): [(300, 200)]})
        t = MolmoPolicy(b).ground(self.ctx(), Turn(tool="query_depth", view="A", target="doorway"))
        self.assertEqual((t.points, t.reached_by_place, len(b.calls)), ([], False, 6))


class Scripted:
    """A policy that replays a list of turns (callables get the context), then stops."""

    def __init__(self, turns, stop_answers=()):
        self.turns, self.stop_answers, self.contexts, self.stop_asked = list(turns), list(stop_answers), [], 0

    def turn(self, ctx):
        self.contexts.append(ctx)
        t = self.turns.pop(0) if self.turns else Turn(tool="stop", thought="done")
        return t(ctx) if callable(t) else t

    def check_stop(self, instruction, image, crops=8, done_lines=()):
        self.stop_asked += 1
        yes = self.stop_answers.pop(0) if self.stop_answers else True
        return {"yes": yes, "answer": "yes" if yes else "no", "ms": 1}


def toward(world_point, target="it"):
    """A turn that points at a world point in whichever view sees it most centrally."""
    def make(ctx):
        best = None
        for name, view in ctx.views.items():
            u, v, front = view.cam.world_to_pixel(view.pose, world_point)
            if front[0] and -40 <= u[0] < view.cam.width + 40 and 0 <= v[0] < view.cam.height:
                off = abs(u[0] - view.cam.cx)                            # the views leave gaps of 4 degrees: the
                if best is None or off < best[0]:                        # nearest view's edge pixel stands in
                    best = (off, name, float(np.clip(u[0], 1, view.cam.width - 2)), float(v[0]))
        assert best is not None, "the point is in no view"
        return Turn(tool="move_to", view=best[1], target=target, points=[(best[2], best[3])], thought="go there")
    return make


# The instruction mission flown in the Python simulator (MissionTests: oracle and scripted policies through the real
# harness, refusals, budgets, the stop check, approval, look and recall) and the oracle's shortest-path scoring were
# removed on 30 November 2026 with the simulator and the 2-D planner: a move is flown by SUPER in Track Fly, and
# Gazebo (scripts/run_gazebo.sh --mission instruction) is the end-to-end check.


if __name__ == "__main__":
    unittest.main()
