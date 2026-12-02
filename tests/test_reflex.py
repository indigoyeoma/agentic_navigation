"""The reflex (agentic_nav/reflex.py): what the vehicle does by itself while the mission stands still (the model
is thinking, an approval is awaited): step away from something that comes closer, come back when it has gone.

    venv/bin/python -m unittest tests.test_reflex
"""
import math
import sys
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentic_nav.config import load_config  # noqa: E402
from agentic_nav.geometry import Pose, rpy_to_R  # noqa: E402
from agentic_nav.mapping import GridSnapshot  # noqa: E402
from agentic_nav.planner import Setpoint, build_costmap, segment_clearance  # noqa: E402
from agentic_nav.reflex import Reflex  # noqa: E402
from agentic_nav.safety import SafetyFilter  # noqa: E402

DT = 0.1


def costmap(cfg, blocks=(), unknown=()):
    """A 20 x 20 m grid centred on the origin; blocks and unknown: (x0, x1, y0, y1) rectangles."""
    res, n = 0.1, 200
    occ, known = np.zeros((n, n), bool), np.ones((n, n), bool)

    def cells(r):
        x0, x1, y0, y1 = r
        return (slice(max(int(round((x0 + 10) / res)), 0), max(int(round((x1 + 10) / res)), 0)),
                slice(max(int(round((y0 + 10) / res)), 0), max(int(round((y1 + 10) / res)), 0)))
    for r in blocks:
        occ[cells(r)] = True
    for r in unknown:
        known[cells(r)] = False
    snap = GridSnapshot(time.time(), np.array([-10.0, -10.0]), res, occ, known, (0.5, 2.3))
    return build_costmap(snap, cfg.planner)


def box(x, y, half=0.3):
    return (x - half, x + half, y - half, y + half)


class Sim:
    """The reflex and the real gate around a point vehicle that flies toward the gated setpoint (1 m/s per metre,
    at most 1 m/s), under a mission that holds one point."""

    def __init__(self, cfg, hold_xy=(0.0, 0.0), people=()):
        self.cfg = cfg
        self.reflex = Reflex(cfg)
        self.gate = SafetyFilter(cfg)
        self.gate.set_home(np.zeros(2))
        self.p = np.array(hold_xy, float)
        self.yaw = 0.0
        self.hold = np.array(hold_xy, float)
        self.t = 1000.0
        self.people = list(people)
        self.held = 0
        self.min_clear = math.inf
        self.modes = []

    def pose(self):
        return Pose(time.time(), np.array([self.p[0], self.p[1], 1.5]), rpy_to_R(0, 0, self.yaw))

    def mission_setpoint(self):
        return Setpoint(np.array([self.hold[0], self.hold[1], 1.5]), 0.0, "HOLD", "thinking")

    def tick(self, cm, sp=None):
        sp = sp or self.mission_setpoint()
        pose = self.pose()
        out = self.reflex.apply(sp, pose, cm, self.t, DT, people_xy=self.people, home_xy=np.zeros(2),
                                fence_radius_m=self.cfg.geofence.radius_m)
        res = self.gate.apply(out, pose, 0.0, 0.0, cm, 0.0, True, people_xy=self.people)
        if res.held:
            self.held += 1
            self.reflex.on_held(self.p)
        d = res.setpoint.xyz[:2] - self.p
        n = float(np.linalg.norm(d))
        if n > 1e-9:
            self.p = self.p + d / n * min(n * 1.0, 1.0) * DT
        dyaw = (res.setpoint.yaw - self.yaw + math.pi) % (2 * math.pi) - math.pi
        self.yaw += float(np.clip(dyaw, -math.radians(45) * DT, math.radians(45) * DT))
        self.t += DT
        self.min_clear = min(self.min_clear, segment_clearance(cm, self.p, self.p))
        self.modes.append(self.reflex.state)
        return out, res

    def run(self, cm_at, seconds):
        for k in range(int(seconds / DT)):
            self.tick(cm_at(k * DT))


class ReflexTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()

    def test_nothing_near_means_the_missions_setpoint_untouched(self):
        s = Sim(self.cfg)
        cm = costmap(self.cfg, [box(6, 0)])
        for _ in range(30):
            out, _res = s.tick(cm)
            self.assertEqual(s.reflex.state, "IDLE")
            np.testing.assert_allclose(out.xyz[:2], [0, 0])
        self.assertLess(np.linalg.norm(s.p), 1e-6)

    def test_something_that_was_always_this_close_is_not_fled(self):
        """The agent stops 0.9 m from the thing it flew to: standing next to it is not a threat."""
        s = Sim(self.cfg)
        cm = costmap(self.cfg, [(0.9, 1.5, -0.3, 0.3)])
        s.run(lambda t: cm, 5.0)
        self.assertEqual(set(s.modes), {"IDLE"})
        self.assertLess(np.linalg.norm(s.p), 1e-6)

    def test_an_approaching_obstacle_is_dodged_and_the_vehicle_comes_back(self):
        s = Sim(self.cfg)

        def world(t):                                   # a 0.6 m block from 4 m east, 0.3 m/s toward and through
            x = 4.0 - 0.3 * t                           # the hold point, gone west after about 30 s
            return costmap(self.cfg, [box(x, 0.0)])
        s.run(world, 20.0)
        self.assertIn("DODGE", s.modes)
        self.assertGreater(np.linalg.norm(s.p), 0.5, "it stepped away")
        # never closer than the vehicle body plus a margin (the block's edge came within 0 m of the hold point)
        self.assertGreater(s.min_clear, 0.55, f"min clearance {s.min_clear:.2f} m")
        s.run(lambda t: world(20.0 + t), 40.0)
        self.assertIn("RETURN", s.modes)
        self.assertEqual(s.reflex.state, "IDLE")
        self.assertLess(np.linalg.norm(s.p), 0.25, f"back at the hold point, not {s.p}")
        self.assertGreater(s.min_clear, 0.55)

    def test_dodge_setpoints_pass_the_gate(self):
        s = Sim(self.cfg)
        s.run(lambda t: costmap(self.cfg, [box(3.0 - 0.3 * t, 0.2)]), 12.0)
        self.assertIn("DODGE", s.modes)
        self.assertEqual(s.held, 0, "the gate held a reflex setpoint")

    def test_the_mission_moving_again_takes_over_at_once(self):
        s = Sim(self.cfg)
        s.run(lambda t: costmap(self.cfg, [box(2.0 - 0.3 * t, 0.0)]), 5.0)
        self.assertTrue(s.reflex.active)
        cm = costmap(self.cfg, [box(0.5, 0.0)])
        move = Setpoint(np.array([s.p[0] - 0.4, s.p[1] + 0.3, 1.5]), 0.0, "FOLLOW", "toward the doorway")
        out, _ = s.tick(cm, move)
        self.assertIs(out, move)
        self.assertEqual(s.reflex.state, "IDLE")

    def test_it_does_not_flee_into_space_nobody_has_seen(self):
        s = Sim(self.cfg)
        # known only in a 0.4 m corridor to the east, where the obstacle comes from
        unknown = [(-10, -0.2, -10, 10), (-0.2, 10, 0.2, 10), (-0.2, 10, -10, -0.2)]
        s.run(lambda t: costmap(self.cfg, [box(3.0 - 0.3 * t, 0.0, 0.2)], unknown), 7.0)
        self.assertLess(np.linalg.norm(s.p), 0.25, f"it left the seen space: {s.p}")
        self.assertIn("no free way", s.reflex.info()["why"])

    def test_it_stays_inside_the_fence_and_near_the_hold_point(self):
        cfg = load_config(overrides=["geofence.radius_m=1.0", "reflex.max_excursion_m=1.5"])
        s = Sim(cfg)
        far = []

        def world(t):
            far.append(float(np.linalg.norm(s.p)))
            return costmap(cfg, [box(3.0 - 0.3 * t, 0.0)])
        s.run(world, 14.0)
        self.assertLessEqual(max(far), 1.0 + 1e-6)

    def test_a_person_walking_up_is_backed_away_from(self):
        s = Sim(self.cfg)
        cm = costmap(self.cfg)
        for k in range(120):
            s.people = [np.array([5.0 - 0.3 * k * DT, 0.0])]      # from 5 m to 1.4 m
            s.tick(cm)
        self.assertIn("DODGE", s.modes)
        d = float(np.linalg.norm(s.p - s.people[0]))
        self.assertGreater(d, self.cfg.safety.person_keepout_m - 0.25, f"{d:.2f} m from the person")
        self.assertEqual(s.held, 0)

    def test_off_is_off(self):
        cfg = load_config(overrides=["reflex.enabled=false"])
        s = Sim(cfg)
        s.run(lambda t: costmap(cfg, [box(3.0 - 0.3 * t, 0.0)]), 8.0)
        self.assertEqual(set(s.modes), {"IDLE"})


class ForgettingTests(unittest.TestCase):
    """The map with a 360-degree sensor forgets what it no longer sees (mapping.py, enable_forgetting)."""

    def setUp(self):
        from agentic_nav.mapping import VoxelMap
        self.cfg = load_config()
        self.map = VoxelMap(self.cfg.map)
        self.sensor = np.array([0.0, 0.0, 1.5])

    def hit(self, xyz, n=6):
        for _ in range(n):
            self.map.integrate(np.array([xyz], np.float32), np.array([True]), self.sensor, time.time())

    def cell(self, snap, xy):
        return tuple(snap.world_to_cell(np.array(xy, float)))

    def test_without_forgetting_nothing_changes(self):
        self.hit([3.0, 0.0, 1.5])
        self.assertEqual(self.map.forget(now=time.time() + 100.0), 0)
        snap = self.map.snapshot(1.5)
        self.assertTrue(snap.occupied[self.cell(snap, [3.0, 0.0])])
        self.assertIsNone(snap.suspect)

    def test_what_is_not_seen_again_becomes_unconfirmed(self):
        self.map.enable_forgetting(8.0)
        self.hit([3.0, 0.0, 1.5])
        self.hit([0.0, 3.0, 1.5])
        self.assertEqual(self.map.forget(now=time.time() + 4.0), 0)          # not yet
        snap = self.map.snapshot(1.5)
        self.assertTrue(snap.occupied[self.cell(snap, [3.0, 0.0])])
        self.assertFalse(snap.suspect[self.cell(snap, [3.0, 0.0])])
        self.assertEqual(self.map.forget(now=time.time() + 9.0), 2)
        snap = self.map.snapshot(1.5)
        for xy in ([3.0, 0.0], [0.0, 3.0]):
            self.assertFalse(snap.occupied[self.cell(snap, xy)])
            self.assertTrue(snap.suspect[self.cell(snap, xy)], "forgotten cells are marked, not called free")
            self.assertTrue(snap.known[self.cell(snap, xy)])
        self.hit([3.0, 0.0, 1.5], n=1)                                       # seen again: an obstacle at once
        snap = self.map.snapshot(1.5)
        self.assertTrue(snap.occupied[self.cell(snap, [3.0, 0.0])])
        cm = build_costmap(snap, self.cfg.planner)
        self.assertIs(cm.suspect, snap.suspect)

    def test_rays_through_a_forgotten_cell_clear_the_mark(self):
        self.map.enable_forgetting(8.0)
        self.hit([3.0, 0.0, 1.5])
        self.map.forget(now=time.time() + 9.0)
        for _ in range(3):                                                   # the ray now ends behind it
            self.map.integrate(np.array([[6.0, 0.0, 1.5]], np.float32), np.array([False]), self.sensor, time.time())
        snap = self.map.snapshot(1.5)
        self.assertFalse(snap.suspect[self.cell(snap, [3.0, 0.0])])
        self.assertFalse(snap.occupied[self.cell(snap, [3.0, 0.0])])

    def test_the_reflex_does_not_dodge_through_unconfirmed_cells(self):
        cfg = self.cfg
        cm = costmap(cfg, [box(1.0, 0.0)])
        suspect = np.ones_like(cm.unknown, bool)
        cm.suspect = suspect                                                 # everything around is unconfirmed
        s = Sim(cfg)
        s.reflex.c_ref, s.reflex._last_sp, s.reflex._still_since = 3.0, np.zeros(2), 0.0
        for _ in range(20):
            s.tick(cm)
        self.assertLess(np.linalg.norm(s.p), 0.05)
        self.assertIn("no free way", s.reflex.info()["why"])


if __name__ == "__main__":
    unittest.main()
