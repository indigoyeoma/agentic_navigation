"""The coast guard (agentic_nav/safety.py: coast_speed, coast_free_distance; stack._coast_limits).

With the velocity interface (the lab console's MAVROS), ArduPilot keeps the last velocity for GUID_TIMEOUT if
commands stop arriving (the stack or MAVROS killed). The stack caps the speed so that this coast, plus the reaction
time and braking, stays short of mapped obstacles, people's keep-out circles and the floor margin.
"""
import sys
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentic_nav.config import load_config  # noqa: E402
from agentic_nav.geometry import Pose  # noqa: E402
from agentic_nav.mapping import GridSnapshot  # noqa: E402
from agentic_nav.planner import Setpoint, build_costmap  # noqa: E402
from agentic_nav.safety import coast_free_distance, coast_speed, stopping_distance  # noqa: E402


def costmap(cfg, walls=()):
    """A 20 x 20 m known grid centred on the origin; walls: (x0, x1, y0, y1) occupied rectangles (as tests/test_gate)."""
    res, n = 0.1, 200
    occ = np.zeros((n, n), bool)
    for x0, x1, y0, y1 in walls:
        occ[int((x0 + 10) / res):int((x1 + 10) / res), int((y0 + 10) / res):int((y1 + 10) / res)] = True
    snap = GridSnapshot(time.time(), np.array([-10.0, -10.0]), res, occ, np.ones((n, n), bool), (0.5, 2.3))
    return build_costmap(snap, cfg.planner)


class CoastSpeedTests(unittest.TestCase):
    def test_inverse_of_coasting_plus_braking(self):
        for free in (0.0, 0.3, 1.0, 2.5, 6.0, 20.0):
            for t in (0.0, 1.3, 3.3):
                v = coast_speed(free, t, 1.5)
                self.assertGreaterEqual(v, 0.0)
                # v * t + v^2 / (2a) == free (the definition)
                self.assertAlmostEqual(v * t + v * v / 3.0, free, places=9)
        self.assertEqual(coast_speed(0.0, 3.3, 1.5), 0.0)
        self.assertEqual(coast_speed(-1.0, 3.3, 1.5), 0.0)
        # no coast: the stopping distance alone, i.e. the inverse of safety.stopping_distance with no latency
        v = coast_speed(1.2, 0.0, 1.5)
        self.assertAlmostEqual(stopping_distance(v, 0.0, 1.5), 1.2, places=9)

    def test_numbers_quoted_in_the_docs(self):
        # GUID_TIMEOUT 3 s + 0.3 s reaction, 1.5 m/s^2: the speeds allowed at a given clear distance
        self.assertAlmostEqual(coast_speed(1.0, 3.3, 1.5), 0.294, places=3)
        self.assertAlmostEqual(coast_speed(3.0, 3.3, 1.5), 0.838, places=3)
        self.assertGreater(coast_speed(6.0, 3.3, 1.5), 1.5)
        # GUID_TIMEOUT 1 s
        self.assertAlmostEqual(coast_speed(1.0, 1.3, 1.5), 0.658, places=3)
        self.assertGreater(coast_speed(3.0, 1.3, 1.5), 1.5)


class FreeDistanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()

    def costmap_with_wall(self, x_wall):
        return costmap(self.cfg, walls=[(x_wall, x_wall + 0.2, -4.0, 4.0)])

    def test_open_space_and_wall_ahead(self):
        self.assertEqual(coast_free_distance(None, (0, 0), (1, 0), 0.75, max_m=12.0), 12.0)
        cm = self.costmap_with_wall(4.0)
        free = coast_free_distance(cm, (0.0, 0.0), (1.0, 0.0), 0.75, max_m=12.0)
        # the straight line may go until 0.75 m from the wall (within the grid's resolution)
        self.assertAlmostEqual(free, 4.0 - 0.75, delta=0.15)
        # flying along the wall (parallel, 3+ m away) is not limited by it
        self.assertEqual(coast_free_distance(cm, (0.0, 0.0), (0.0, 1.0), 0.75, max_m=3.0), 3.0)
        # flying away from it: not limited
        self.assertEqual(coast_free_distance(cm, (0.0, 0.0), (-1.0, 0.0), 0.75, max_m=8.0), 8.0)

    def test_already_close_only_blocks_getting_closer(self):
        cm = self.costmap_with_wall(4.0)
        p = (3.5, 0.0)                                      # 0.5 m from the wall: inside the clearance
        self.assertLess(coast_free_distance(cm, p, (1.0, 0.0), 0.75), 0.1)      # toward it: nothing
        self.assertGreater(coast_free_distance(cm, p, (-1.0, 0.0), 0.75, max_m=5.0), 4.9)   # away: free
        along = coast_free_distance(cm, p, (0.0, 1.0), 0.75, max_m=3.0)       # along it at the same distance
        self.assertGreater(along, 2.9)

    def test_people(self):
        # a person 5 m ahead: the coast may go until 2 m from them (the keep-out)
        free = coast_free_distance(None, (0, 0), (1, 0), 0.75, people_xy=[(5.0, 0.0)], keepout_m=2.0, max_m=12.0)
        self.assertAlmostEqual(free, 3.0, delta=0.03)
        # a person beside the line, 3 m off it: not in the way
        free = coast_free_distance(None, (0, 0), (1, 0), 0.75, people_xy=[(5.0, 3.0)], keepout_m=2.0, max_m=12.0)
        self.assertEqual(free, 12.0)
        # already 1.5 m from someone (inside the keep-out): moving closer is not free, moving away is
        self.assertLess(coast_free_distance(None, (0, 0), (1, 0), 0.75, people_xy=[(1.5, 0.0)], keepout_m=2.0), 0.03)
        self.assertEqual(coast_free_distance(None, (0, 0), (-1, 0), 0.75, people_xy=[(1.5, 0.0)], keepout_m=2.0,
                                             max_m=6.0), 6.0)


class StackCoastLimitsTests(unittest.TestCase):
    """stack._coast_limits with a link that coasts (velocity interface) and one that does not."""

    def make(self, coast):
        from agentic_nav.stack import NavStack
        cfg = load_config()

        class L:
            def coast_s(self):
                return coast
        st = NavStack.__new__(NavStack)          # only the attributes _coast_limits reads
        st.cfg, st.link = cfg, L()
        return st

    def test_limits(self):
        st = self.make(3.0)
        pose = Pose(0.0, np.array([0.0, 0.0, 1.5]), np.eye(3))
        sp = Setpoint(np.array([1.0, 0.0, 1.5]), 0.0, "FOLLOW", "")
        lim = st._coast_limits(pose, sp, None, [(6.0, 0.0)])
        self.assertAlmostEqual(lim["coast_s"], 3.3)
        self.assertAlmostEqual(lim["free_m"], 4.0, delta=0.03)         # until 2 m from the person 6 m ahead
        self.assertAlmostEqual(lim["xy"], coast_speed(lim["free_m"], 3.3, 1.5), delta=0.005)   # free_m is rounded
        # floor: 1.5 m up, floor margin at 0.4 m (min_alt 0.8 - 0.4): 1.1 m of descent
        self.assertAlmostEqual(lim["down"], coast_speed(1.1, 3.3, 1.5), places=9)
        # a setpoint on the vehicle: no horizontal limit needed (nothing to cap)
        lim = st._coast_limits(pose, Setpoint(np.array([0.0, 0.0, 1.5]), 0.0, "HOLD", ""), None, [])
        self.assertNotIn("xy", lim)
        self.assertIn("down", lim)

    def test_no_coast_no_limits(self):
        st = self.make(0.0)
        pose = Pose(0.0, np.array([0.0, 0.0, 1.5]), np.eye(3))
        self.assertIsNone(st._coast_limits(pose, Setpoint(np.array([1.0, 0.0, 1.5]), 0.0, "FOLLOW", ""), None, []))


if __name__ == "__main__":
    unittest.main()
