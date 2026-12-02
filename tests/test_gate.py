"""The merged gate (agentic_nav/safety.py): what it holds, clamps and lets through, whatever asked.

    venv/bin/python -m unittest tests.test_gate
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
from agentic_nav.planner import Setpoint, build_costmap  # noqa: E402
from agentic_nav.safety import SafetyFilter, stopping_distance  # noqa: E402


def costmap(cfg, walls=()):
    """A 20 x 20 m known grid centred on the origin; walls: (x0, x1, y0, y1) occupied rectangles."""
    res, n = 0.1, 200
    occ = np.zeros((n, n), bool)
    for x0, x1, y0, y1 in walls:
        occ[int((x0 + 10) / res):int((x1 + 10) / res), int((y0 + 10) / res):int((y1 + 10) / res)] = True
    snap = GridSnapshot(time.time(), np.array([-10.0, -10.0]), res, occ, np.ones((n, n), bool), (0.5, 2.3))
    return build_costmap(snap, cfg.planner)


def pose(x=0.0, y=0.0, z=1.5, yaw=0.0):
    return Pose(time.time(), np.array([x, y, z]), rpy_to_R(0, 0, yaw))


class GateTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.g = SafetyFilter(self.cfg)
        self.g.set_home((0, 0))
        self.cm = costmap(self.cfg, walls=[(1.6, 1.8, -3, 3)])          # a wall 1.6 m east of the origin

    def apply(self, sp, p=None, **kw):
        args = dict(pose_age=0.02, frame_age=0.05, cm=self.cm, map_age=0.1, airborne=True)
        args.update(kw)
        return self.g.apply(sp, p or pose(), **args)

    def test_every_moving_setpoint_is_checked_whatever_its_label(self):
        # the earlier filter looked only at setpoints labelled FOLLOW: one labelled YAW_FIRST a metre toward
        # the wall passed 0.40 m from it
        for mode in ("FOLLOW", "YAW_FIRST", "HOLD", "ARRIVED"):
            r = self.apply(Setpoint(np.array([1.2, 0.0, 1.5]), 0.0, mode, ""))
            self.assertTrue(r.held, mode)
            self.assertIn("segment clearance", r.reasons[0])
            np.testing.assert_allclose(r.setpoint.xyz[:2], [0, 0], atol=1e-9)
            self.assertEqual(r.setpoint.mode, "HOLD")

    def test_a_setpoint_at_the_vehicle_is_not_a_motion(self):
        # turning in place next to a wall, with a stale camera and no map, is allowed
        r = self.apply(Setpoint(np.array([0.05, 0.0, 1.5]), 1.0, "YAW_FIRST", ""), frame_age=9.0, cm=None,
                       map_age=math.inf)
        self.assertFalse(r.held)
        self.assertEqual(r.setpoint.yaw, 1.0)

    def test_stale_camera_or_map_holds_a_motion(self):
        sp = Setpoint(np.array([-1.0, 0.0, 1.5]), 0.0, "FOLLOW", "")
        self.assertIn("camera stale", self.apply(sp, frame_age=5.0).reasons[0])
        self.assertIn("map stale", self.apply(sp, map_age=5.0).reasons[0])
        self.assertIn("map stale", self.apply(sp, cm=None).reasons[0])
        self.assertFalse(self.apply(sp).held)

    def test_braking_distance_counts_in_the_direction_of_travel(self):
        s = self.cfg.safety
        self.assertAlmostEqual(stopping_distance(0.5, 0.3, 1.5), 0.5 * 0.3 + 0.25 / 3.0)
        brake = stopping_distance(1.0, s.latency_s, s.max_decel_m_s2)            # 0.63 m at 1 m/s
        # toward the wall, ending 0.9 m from it: enough standing still, not at 1 m/s (it would stop 0.27 m from it)
        sp = Setpoint(np.array([0.7, 0.0, 1.5]), 0.0, "FOLLOW", "")
        still = self.apply(sp, speed_m_s=0.0)
        self.assertFalse(still.held)
        self.assertEqual((still.need_m, still.braking_m), (s.min_clearance_m, 0.0))
        fast = self.apply(sp, speed_m_s=1.0)
        self.assertTrue(fast.held)
        self.assertAlmostEqual(fast.braking_m, brake)
        self.assertAlmostEqual(fast.clearance_m, 1.6 - 0.7 - brake, delta=0.11)   # one map cell
        self.assertIn("to stop from 1.0 m/s", fast.reasons[0])
        # along the wall, 0.85 m from it, at 1 m/s: the stopping distance is along the wall, not toward it. (A
        # first version demanded clearance + stopping distance from walls beside the path too: stop-and-go at
        # every doorway, 33 holds in one simulated episode.)
        p = pose(x=0.75, y=-1.0, yaw=math.pi / 2)
        along = self.apply(Setpoint(np.array([0.75, -0.2, 1.5]), math.pi / 2, "FOLLOW", ""), p, speed_m_s=1.0)
        self.assertFalse(along.held, along.reasons)
        self.assertAlmostEqual(along.clearance_m, 0.85, delta=0.11)

    def test_moving_away_from_a_close_obstacle_is_allowed(self):
        p = pose(x=1.2)                                                  # 0.4 m from the wall
        self.assertFalse(self.apply(Setpoint(np.array([0.4, 0.0, 1.5]), 0.0, "FOLLOW", ""), p).held)
        self.assertTrue(self.apply(Setpoint(np.array([1.45, 0.0, 1.5]), 0.0, "FOLLOW", ""), p).held)

    def test_person_keep_out(self):
        self.cfg = load_config(overrides=["safety.person_zone_m=2.0"])  # the keep-out alone (the zone: below)
        self.g = SafetyFilter(self.cfg)
        self.g.set_home((0, 0))
        person = [np.array([-3.0, 0.0])]
        toward = self.apply(Setpoint(np.array([-1.2, 0.0, 1.5]), 0.0, "FOLLOW", ""), people_xy=person)
        self.assertTrue(toward.held)
        self.assertIn("person", toward.reasons[0])
        # a setpoint that stays 2 m away passes; so does backing away from someone who walked up
        self.assertFalse(self.apply(Setpoint(np.array([-0.9, 0.0, 1.5]), 0.0, "FOLLOW", ""), people_xy=person).held)
        close = pose(x=-2.0)
        self.assertFalse(self.apply(Setpoint(np.array([-1.0, 0.0, 1.5]), 0.0, "FOLLOW", ""), close, people_xy=person).held)
        # a setpoint on the far side of a person is a path through them, although its end is farther away
        beside = [np.array([-0.8, 0.3])]
        through = self.apply(Setpoint(np.array([-1.6, 0.0, 1.5]), 0.0, "FOLLOW", ""), people_xy=beside)
        self.assertTrue(through.held)
        self.assertIn("within 0.3 m of a person", through.reasons[0])
        # within the person zone (4 m by default) no step may come closer at all; sideways or away is fine
        self.cfg = load_config()
        self.g = SafetyFilter(self.cfg)
        self.g.set_home((0, 0))
        near = [np.array([-3.0, 0.0])]
        p = pose(x=0.0)
        self.assertIn("no approach within", self.apply(Setpoint(np.array([-0.5, 0.0, 1.5]), 0.0, "FOLLOW", ""), p,
                                                       people_xy=near).reasons[0])
        self.assertFalse(self.apply(Setpoint(np.array([0.0, 0.8, 1.5]), 0.0, "FOLLOW", ""), p, people_xy=near).held)
        self.assertFalse(self.apply(Setpoint(np.array([0.6, 0.0, 1.5]), 0.0, "FOLLOW", ""), p, people_xy=near).held)
        self.assertFalse(self.apply(Setpoint(np.array([-0.5, 0.0, 1.5]), 0.0, "FOLLOW", ""), p,
                                    people_xy=[np.array([-4.6, 0.0])]).held)          # outside the zone
        # at speed the stopping distance counts toward a person too: a step ending 2.1 m short of someone is
        # fine standing still, not at 1 m/s
        cfg = load_config(overrides=["safety.person_zone_m=2.0"])              # the keep-out alone
        g = SafetyFilter(cfg)
        g.set_home((0, 0))
        ahead = [np.array([-3.0, 0.0])]
        sp = Setpoint(np.array([-0.9, 0.0, 1.5]), 0.0, "FOLLOW", "")
        args = dict(pose_age=0.02, frame_age=0.05, cm=self.cm, map_age=0.1, airborne=True, people_xy=ahead)
        self.assertFalse(g.apply(sp, pose(), speed_m_s=0.0, **args).held)
        self.assertTrue(g.apply(sp, pose(), speed_m_s=1.0, **args).held)

    def test_unusable_pose_repeats_the_last_setpoint(self):
        first = self.apply(Setpoint(np.array([-1.0, 0.0, 1.5]), 0.0, "FOLLOW", ""))
        for kw in (dict(pose_age=2.0), dict(pose_ok=(False, "estimator reset"))):
            r = self.apply(Setpoint(np.array([-1.5, 0.5, 1.5]), 0.3, "FOLLOW", ""), **kw)
            self.assertTrue(r.held)
            self.assertIs(r.setpoint, first.setpoint)
        self.assertIn("estimator reset", r.reasons[0])
        self.assertIsNone(SafetyFilter(self.cfg).apply(Setpoint(np.zeros(3), 0.0, "HOLD", ""), None, math.inf, 0, None, 0,
                                                       True).setpoint)

    def test_non_finite_setpoint_never_passes(self):
        r = self.apply(Setpoint(np.array([np.nan, 0.0, 1.5]), 0.0, "FOLLOW", ""))
        self.assertTrue(r.held)
        self.assertIsNone(r.setpoint)
        self.assertEqual(r.reasons, ["setpoint is not finite"])

    def test_leash_fence_and_altitude_clamps(self):
        far = self.apply(Setpoint(np.array([-6.0, 0.0, 1.5]), 0.0, "FOLLOW", ""))
        self.assertIn("leash clamp", far.reasons)
        self.assertAlmostEqual(float(np.linalg.norm(far.setpoint.xyz[:2])), self.cfg.flight.lookahead_m + 0.5, places=6)
        r = self.cfg.geofence.radius_m
        edge = self.apply(Setpoint(np.array([0.0, -(r + 1.0), 1.5]), 0.0, "FOLLOW", ""), pose(y=-(r - 0.2)))
        self.assertIn("geofence radius clamp", edge.reasons)
        self.assertLessEqual(float(np.linalg.norm(edge.setpoint.xyz[:2])), r + 1e-6)
        high = self.apply(Setpoint(np.array([0.0, 0.0, 99.0]), 0.0, "HOLD", ""))
        self.assertEqual(high.setpoint.xyz[2], self.cfg.geofence.max_alt_m)

    # ---- small steps (audit 17 November: within still_radius_m they skipped every check) -----------------
    def test_a_small_step_toward_a_wall_is_checked(self):
        # 0.85 m from the wall's face; 0.14 m toward it leaves 0.71 m, under the 0.75 m clearance
        p = pose(x=0.75)
        r = self.apply(Setpoint(np.array([0.89, 0.0, 1.5]), 0.0, "FOLLOW", ""), p)
        self.assertTrue(r.held, r.reasons)
        self.assertIn("segment clearance", r.reasons[0])
        np.testing.assert_allclose(r.setpoint.xyz[:2], [0.75, 0.0], atol=1e-9)

    def test_a_small_step_toward_a_person_is_checked(self):
        r = self.apply(Setpoint(np.array([0.12, 0.0, 1.5]), 0.0, "FOLLOW", ""), people_xy=[(3.0, 0.0)])
        self.assertTrue(r.held, r.reasons)
        self.assertIn("closer to a person", r.reasons[0])
        away = self.apply(Setpoint(np.array([-0.12, 0.0, 1.5]), 0.0, "FOLLOW", ""), people_xy=[(3.0, 0.0)])
        self.assertFalse(away.held)                                     # backing away stays possible

    def test_small_steps_on_stale_data_do_not_creep(self):
        # the follower's 1 s carrot turns a 0.1 m/s proposal into a 0.1 m step: on a stale camera or map, step after
        # step, that was a slow unchecked drift. Now such a step holds where the vehicle is (and keeps the turn).
        p = np.array([0.0, 0.0])
        for _ in range(20):
            sp = Setpoint(np.array([p[0] + 0.1, p[1], 1.5]), 0.7, "FOLLOW", "")
            r = self.apply(sp, pose(x=p[0], y=p[1]), frame_age=9.0, cm=None, map_age=math.inf)
            p = r.setpoint.xyz[:2].copy()                               # the vehicle goes where it is told
        np.testing.assert_allclose(p, [0.0, 0.0], atol=1e-9)
        self.assertEqual(r.setpoint.yaw, 0.7)
        self.assertFalse(r.held)                                        # a hold, not a refusal

    # ---- clamps (audit 17 November: the fence clamp came after the checks, unchecked and beyond the leash) ----
    def test_the_fence_clamp_is_checked_and_leashed(self):
        r = self.cfg.geofence.radius_m
        leash = self.cfg.flight.lookahead_m + 0.5
        g = SafetyFilter(self.cfg)
        g.set_home((0, 0))
        out = pose(x=r + 2.0)                                           # 2 m outside the fence, holding
        res = g.apply(Setpoint(np.array([r + 2.0, 0.0, 1.5]), 0.0, "HOLD", ""), out, pose_age=0.02, frame_age=0.05,
                      cm=self.cm, map_age=0.1, airborne=True)
        step = float(np.linalg.norm(res.setpoint.xyz[:2] - out.t[:2]))
        self.assertIn("geofence radius clamp", res.reasons)
        self.assertLessEqual(step, leash + 1e-6)                        # was 2 m: the fence edge, past the leash
        self.assertGreater(step, 0.5)                                   # it does head back in
        # and the way back is checked like any step: a person on it holds the vehicle where it is
        res = g.apply(Setpoint(np.array([r + 2.0, 0.0, 1.5]), 0.0, "HOLD", ""), out, pose_age=0.02, frame_age=0.05,
                      cm=self.cm, map_age=0.1, airborne=True, people_xy=[(r + 0.5, 0.0)])
        self.assertTrue(res.held, res.reasons)
        np.testing.assert_allclose(res.setpoint.xyz[:2], out.t[:2], atol=1e-9)

    def test_the_fence_is_anchored_once(self):
        g = SafetyFilter(self.cfg)
        self.assertFalse(g.anchored)
        self.assertTrue(g.set_home((1.0, 2.0)))
        self.assertFalse(g.set_home((30.0, 30.0)))                       # a mission starting elsewhere
        np.testing.assert_allclose(g.home_xy, [1.0, 2.0])
        self.assertTrue(g.set_home((5.0, 5.0), force=True))              # the operator's "home here"
        np.testing.assert_allclose(g.home_xy, [5.0, 5.0])
        g.reframe_home(lambda xy: np.asarray(xy) + [10.0, 0.0])          # an estimator reset moved the frame
        np.testing.assert_allclose(g.home_xy, [15.0, 5.0])
        self.assertIsNone(g.last_sent)


if __name__ == "__main__":
    unittest.main()
