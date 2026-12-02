"""The parked drone on the bench (agentic_nav/bench.py and VoxelMap.support_mask):

  - the bench pose levelled from the floor: a tilted, raised drone's floor comes out level at z = 0 again
  - BenchLeveler changes the pose only when several fits agree, and not while the camera moves
  - the surface a parked drone stands on is left out of the flight band; things taller than the drone, and things not
    connected to that surface, stay obstacles

    env -u PYTHONPATH venv/bin/python -m unittest -v tests.test_bench"""
import math
import sys
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentic_nav.bench import BenchLeveler, camera_tilt, fit_floor, level_pose  # noqa: E402
from agentic_nav.config import load_config  # noqa: E402
from agentic_nav.fc_link import NullLink  # noqa: E402
from agentic_nav.geometry import CameraModel, Pose, rpy_to_R  # noqa: E402
from agentic_nav.mapping import VoxelMap, depth_to_rays  # noqa: E402
from agentic_nav.planner import build_costmap, reachable_mask  # noqa: E402

K = dict(fx=603.79, fy=603.17, cx=330.25, cy=253.60, width=640, height=480)


def camera(cfg):
    return CameraModel.from_cfg(K, cfg.camera)


def floor_depth(cam, pose, ground_z=0.0):
    """Depth image of an endless flat floor at ground_z seen from pose (no other surface)."""
    vs, us = np.mgrid[0:480, 0:640].astype(np.float32)
    rays = cam.deproject(us.ravel(), vs.ravel(), np.ones(us.size, np.float32))    # optical, z = 1
    R, t = cam.cam_to_world(pose)
    dz = (rays @ R.T)[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (ground_z - t[2]) / dz                                               # depth along optical z
    d = np.where((dz < -1e-6) & (s > 0) & (s < 6.0), s, 0.0).astype(np.float32)
    return d.reshape(480, 640)


class LevelTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.cam = camera(self.cfg)

    def floor_z_after(self, true_pose, assumed_pose):
        depth = floor_depth(self.cam, true_pose)
        r = fit_floor(depth, K, np.random.default_rng(0))
        self.assertIsNotNone(r)
        n, d, inl = r
        self.assertGreater(inl, 0.9)
        new = level_pose(n, -d, self.cam, assumed_pose)
        pts, hit, _ = depth_to_rays(depth, self.cam, new, 8, 0.3, 8.0)
        return new, pts[hit, 2]

    def test_a_tilted_raised_drone_is_levelled(self):
        # the 2026-11-12 bench: camera ~1.01 m up and rolled about -7 deg; configured 0.88 m and level
        true = Pose(time.time(), np.array([0.0, 0.0, 1.06]), rpy_to_R(math.radians(-5.7), math.radians(2.1), math.radians(90)))
        assumed = Pose.from_xyz_yaw(time.time(), (0.0, 0.0, 0.93), math.radians(90))
        pts, hit, _ = depth_to_rays(floor_depth(self.cam, true), self.cam, assumed, 8, 0.3, 8.0)
        self.assertGreater(float(np.abs(pts[hit, 2]).max()), 0.3)          # with the configured pose: floor off by > 0.3 m
        new, z = self.floor_z_after(true, assumed)
        self.assertLess(float(np.abs(z).max()), 0.03)                       # levelled: the floor is flat at 0
        self.assertAlmostEqual(new.yaw, assumed.yaw, places=6)             # the heading is kept
        self.assertTrue(np.allclose(new.t[:2], assumed.t[:2]))
        self.assertAlmostEqual(float(new.t[2]), 1.06, delta=0.01)

    def test_camera_tilt_signs(self):
        # pitched down 5 deg, rolled right side down 4 deg (optical frame)
        pose = Pose(time.time(), np.array([0.0, 0.0, 1.0]), rpy_to_R(math.radians(4.0), math.radians(5.0), 0.0))
        cam0 = CameraModel(K["fx"], K["fy"], K["cx"], K["cy"], 640, 480, (0.0, 0.0, 0.0), 0.0, 0.0, 0.0)
        r = fit_floor(floor_depth(cam0, pose), K, np.random.default_rng(0))
        pitch, roll = camera_tilt(r[0])
        self.assertAlmostEqual(pitch, 5.0, delta=0.3)
        self.assertAlmostEqual(roll, 4.0, delta=0.3)


class LevelerTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.cam = camera(self.cfg)
        self.link = NullLink((0.0, 0.0, 0.93), 90.0)
        self.changes = []
        self.lev = BenchLeveler(self.link, self.cam, 0.0, on_change=lambda p, t: self.changes.append(t))

    def test_applies_once_after_agreeing_fits(self):
        true = Pose(time.time(), np.array([0.0, 0.0, 1.06]), rpy_to_R(math.radians(-5.7), math.radians(2.1), math.radians(90)))
        depth = floor_depth(self.cam, true)
        out = [self.lev.update(depth, K, now=100.0 + 3 * k) for k in range(6)]
        self.assertEqual(out, [False, False, True, False, False, False])  # 3 fits agree -> once; then it matches
        self.assertEqual(len(self.changes), 1)
        self.assertIn("map cleared", self.changes[0])
        self.assertEqual(self.lev.info()["state"], "levelled")
        self.assertAlmostEqual(float(self.link.latest_pose().t[2]), 1.06, delta=0.01)

    def test_a_drone_put_down_on_the_floor(self):
        # 2026-11-12 12:25: the drone moved from the bench to the floor, camera 0.148 m above it
        true = Pose(time.time(), np.array([0.0, 0.0, 0.198]), rpy_to_R(0.0, math.radians(0.6), math.radians(90)))
        depth = floor_depth(self.cam, true)
        self.assertTrue(any(self.lev.update(depth, K, now=100.0 + 3 * k) for k in range(4)))
        self.assertAlmostEqual(float(self.link.latest_pose().t[2]), 0.198, delta=0.01)

    def test_a_level_configured_pose_is_left_alone(self):
        depth = floor_depth(self.cam, self.link.latest_pose())
        self.assertFalse(any(self.lev.update(depth, K, now=100.0 + 3 * k) for k in range(4)))
        self.assertEqual(self.lev.info()["state"], "level")

    def test_a_moving_camera_does_not_change_the_pose(self):
        poses = [Pose(time.time(), np.array([0.0, 0.0, z]), rpy_to_R(math.radians(r), 0.0, math.radians(90)))
                 for z, r in ((1.06, -6.0), (0.80, 0.0), (1.20, 4.0), (0.95, -2.0), (1.10, 6.0))]
        for k, p in enumerate(poses):
            self.assertFalse(self.lev.update(floor_depth(self.cam, p), K, now=100.0 + 3 * k))
        self.assertEqual(self.lev.info()["state"], "moving")
        self.assertAlmostEqual(float(self.link.latest_pose().t[2]), 0.93)

    def test_no_floor_keeps_the_configured_pose(self):
        self.assertFalse(self.lev.update(np.zeros((480, 640), np.float32), K, now=100.0))
        self.assertEqual(self.lev.info()["state"], "no_floor")


class SupportSurfaceTests(unittest.TestCase):
    """The drone parked on a 0.78 m lab bench (2 m x 1.2 m), asked about flying at 1.5 m (band 0.5-2.3 m)."""

    def setUp(self):
        self.cfg = load_config()
        self.map = VoxelMap(self.cfg.map)
        self.map.recenter((0.0, 0.0), force=True)
        self.drone = np.array([0.0, 0.0, 0.93])

    def put(self, x0, x1, y0, y1, z0, z1):
        m = self.map
        i0, i1 = [int(math.floor((v - m.origin[0]) / m.res)) for v in (x0, x1)]
        j0, j1 = [int(math.floor((v - m.origin[1]) / m.res)) for v in (y0, y1)]
        k0, k1 = [int(math.floor((v - m.origin[2]) / m.res)) for v in (z0, z1)]
        m.L[i0:i1 + 1, j0:j1 + 1, k0:k1 + 1] = 2.0
        m.n_integrated += 1

    def test_the_bench_is_left_out_and_the_rest_stays(self):
        self.put(-1.0, 1.0, -0.6, 0.6, 0.70, 0.78)          # the bench top around the drone
        self.put(-1.0, 1.0, -0.6, -0.6, 0.0, 0.78)          # its front panel
        self.put(0.9, 1.0, 0.0, 0.1, 0.78, 1.60)            # a monitor standing on the bench, taller than the drone
        self.put(-0.3, 0.3, 2.2, 2.6, 0.45, 1.10)           # a chair in front of the bench (not touching it)
        self.put(3.0, 4.0, -0.5, 0.5, 0.70, 0.78)           # another table, separate from the bench
        snap = self.map.snapshot(1.5)
        before = build_costmap(snap, self.cfg.planner)
        i, j = snap.world_to_cell(self.drone[:2])
        self.assertTrue(before.lethal[i, j])                 # inside the bench's keep-out ...
        reach = reachable_mask(before, self.drone[:2], self.cfg.planner.escape_radius_m)
        self.assertLess(float((reach & ~before.lethal.astype(bool)).sum()) * 0.01, 1.0)   # ... and trapped
        m = self.map.support_mask(snap, self.drone)
        self.assertIsNotNone(m)
        w = lambda x, y: tuple(snap.world_to_cell((x, y)))  # noqa: E731
        self.assertTrue(m[w(0.5, 0.3)] and m[w(-0.9, -0.5)])          # bench top and its front panel
        self.assertFalse(m[w(0.95, 0.05)])                            # the monitor is taller than the drone
        self.assertFalse(m[w(0.0, 2.4)])                              # the chair
        self.assertFalse(m[w(3.5, 0.0)])                              # the other table
        snap.occupied &= ~m
        after = build_costmap(snap, self.cfg.planner)
        reach = reachable_mask(after, self.drone[:2], self.cfg.planner.escape_radius_m)
        self.assertGreater(float((reach & ~after.lethal.astype(bool)).sum()) * 0.01, 50.0)
        self.assertTrue(after.lethal[w(0.0, 2.4)] and after.lethal[w(3.5, 0.0)] and after.lethal[w(0.95, 0.05)])

    def test_nothing_below_a_drone_on_the_ground(self):
        self.put(1.0, 2.0, 1.0, 2.0, 0.0, 1.0)
        snap = self.map.snapshot(1.5)
        self.assertIsNone(self.map.support_mask(snap, np.array([0.0, 0.0, 0.1])))


if __name__ == "__main__":
    unittest.main()
