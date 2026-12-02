"""Unit tests for the classical layers (no camera, no VLM, no ROS):

    env -u PYTHONPATH venv/bin/python -m pytest -q tests        (or: python -m unittest discover tests)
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
from agentic_nav.fc_link import (NullLink, enu_setpoint_to_ned, ned_pose_to_enu)  # noqa: E402
from agentic_nav.geometry import (CameraModel, Pose, PoseBuffer, R_to_quat, quat_to_R, rpy_to_R,  # noqa: E402
                                 yaw_of_R)
from agentic_nav.mapping import GridSnapshot, VoxelMap, _shift_xy, depth_to_rays  # noqa: E402
from agentic_nav.planner import (HoldTurn, approach_goal, build_costmap, choose_standoff_goal,  # noqa: E402
                                reachable_mask)
from agentic_nav.safety import SafetyFilter  # noqa: E402
from agentic_nav.planner import Setpoint  # noqa: E402

K = dict(fx=603.79, fy=603.17, cx=330.25, cy=253.60, width=640, height=480)


def cam(cfg=None, pitch=0.0):
    return CameraModel(K["fx"], K["fy"], K["cx"], K["cy"], 640, 480, (0.2, 0.0, -0.05), 0.0, pitch, 0.0)


def snap_from(occ, res=0.1, origin=(-10.0, -10.0), known=None):
    occ = np.asarray(occ, bool)
    return GridSnapshot(time.time(), np.array(origin, float), res, occ,
                        np.ones_like(occ) if known is None else known, (0.5, 2.0))


class ConfigTests(unittest.TestCase):
    def test_defaults_load_and_validate(self):
        cfg = load_config()
        self.assertEqual(cfg.link.kind, "none")
        self.assertEqual(cfg.link.mode, "shadow")

    def test_override_and_unknown_key(self):
        cfg = load_config(overrides=["flight.max_speed_m_s=0.8", "link.kind=mavlink", "link.mode=sitl"])
        self.assertAlmostEqual(cfg.flight.max_speed_m_s, 0.8)
        with self.assertRaises(KeyError):
            load_config(overrides=["flight.max_sped=1"])

    def test_unsafe_combinations_rejected(self):
        with self.assertRaises(ValueError):
            load_config(overrides=["link.mode=live"])                    # live needs MAVROS
        with self.assertRaises(ValueError):
            load_config(overrides=["flight.standoff_m=0.5"])             # inside the safety zone
        with self.assertRaises(ValueError):
            load_config(overrides=["flight.altitude_m=10"])              # above the geofence


class GeometryTests(unittest.TestCase):
    def test_quat_roundtrip(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            R = rpy_to_R(*rng.uniform(-math.pi, math.pi, 3))
            self.assertTrue(np.allclose(quat_to_R(R_to_quat(R)), R, atol=1e-9))

    def test_camera_axis_points_forward(self):
        c = cam()
        pose = Pose.from_xyz_yaw(0, [1.0, 2.0, 1.5], math.radians(90))     # facing north
        R, t = c.cam_to_world(pose)
        p = R @ c.deproject(c.cx, c.cy, 3.0) + t                           # 3 m along the optical axis
        self.assertTrue(np.allclose(p, [1.0 + 0.0, 2.0 + 0.2 + 3.0, 1.45], atol=1e-6), p)
        # right of the image = east when facing north
        p2 = R @ c.deproject(c.cx + 100, c.cy, 3.0) + t
        self.assertGreater(p2[0], p[0])
        # project back
        u, v, front = c.world_to_pixel(pose, p2)
        self.assertTrue(front[0])
        self.assertAlmostEqual(u[0], c.cx + 100, places=6)

    def test_pitch_down_tilts_axis_down(self):
        c = cam(pitch=20.0)
        pose = Pose.from_xyz_yaw(0, [0, 0, 2.0], 0.0)
        R, t = c.cam_to_world(pose)
        p = R @ c.deproject(c.cx, c.cy, 2.0) + t
        self.assertAlmostEqual(math.degrees(math.atan2(-(p[2] - t[2]), p[0] - t[0])), 20.0, places=5)

    def test_pose_buffer_interpolates(self):
        b = PoseBuffer()
        b.add(Pose.from_xyz_yaw(10.0, [0, 0, 0], 0.0))
        b.add(Pose.from_xyz_yaw(11.0, [1, 0, 0], math.radians(90)))
        p, gap = b.at(10.5)
        self.assertEqual(gap, 0.0)
        self.assertTrue(np.allclose(p.t, [0.5, 0, 0]))
        self.assertAlmostEqual(math.degrees(p.yaw), 45.0, places=6)
        p, gap = b.at(12.0)
        self.assertAlmostEqual(gap, 1.0)

    def test_ned_enu_conversions(self):
        # NED yaw 0 = facing north -> ENU yaw +90 deg; NED (x=1 north, y=2 east, z=-3 up 3)
        p, R = ned_pose_to_enu((1.0, 2.0, -3.0), 0.0, 0.0, 0.0)
        self.assertTrue(np.allclose(p, [2.0, 1.0, 3.0]))
        self.assertAlmostEqual(math.degrees(yaw_of_R(R)), 90.0, places=6)
        self.assertTrue(np.allclose(R @ [0, 0, 1], [0, 0, 1]))            # body up stays up
        # ENU setpoint -> NED and back
        (n, e, d), yaw_ned = enu_setpoint_to_ned((5.0, -2.0, 1.5), math.radians(0))   # facing east
        self.assertEqual((n, e, d), (-2.0, 5.0, -1.5))
        self.assertAlmostEqual(math.degrees(yaw_ned), 90.0)
        # a pitched/rolled attitude still maps body FLU z to world ENU z' consistently
        p, R = ned_pose_to_enu((0, 0, 0), 0.1, -0.2, 1.0)
        self.assertTrue(np.allclose(R.T @ R, np.eye(3), atol=1e-9))
        self.assertAlmostEqual(np.linalg.det(R), 1.0)


class MappingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.cam = cam()

    def test_wall_marked_floor_ignored_space_cleared(self):
        m = VoxelMap(self.cfg.map)
        pose = Pose.from_xyz_yaw(0, [0, 0, 1.5], 0.0)                      # facing east
        h, w = 480, 640
        R, t = self.cam.cam_to_world(pose)
        # synthetic scene: floor z=0 everywhere, a wall at x=5 (world). Ray-cast it per pixel.
        vs, us = np.mgrid[0:h, 0:w]
        d = np.stack([(us - K["cx"]) / K["fx"], (vs - K["cy"]) / K["fy"], np.ones_like(us, float)], -1) @ R.T
        t_floor = np.where(d[..., 2] < -1e-6, -t[2] / d[..., 2], np.inf)
        t_wall = np.where(d[..., 0] > 1e-6, (5.0 - t[0]) / d[..., 0], np.inf)
        depth = np.minimum(t_floor, t_wall).astype(np.float32)          # t is optical depth (z-component = 1)
        depth[~np.isfinite(depth) | (depth > 20)] = 0
        for _ in range(5):
            pts, hit, o = depth_to_rays(depth, self.cam, pose, 4, 0.3, 8.0)
            m.integrate(pts, hit, o, time.time())
        s = m.snapshot(1.5)
        occ = s.cell_to_world(np.argwhere(s.occupied))
        self.assertGreater(len(occ), 20)
        self.assertTrue(np.all(np.abs(occ[:, 0] - 5.0) < 0.25), "only the wall is an obstacle (not the floor)")
        free_ij = s.world_to_cell([2.5, 0.0])
        self.assertTrue(s.known[free_ij[0], free_ij[1]])
        self.assertFalse(s.occupied[free_ij[0], free_ij[1]])

    def test_shift_keeps_world_alignment(self):
        L = np.zeros((10, 10, 2), np.float32)
        L[5, 5, 0] = 1
        out = _shift_xy(L, 2, -1)            # new origin = old + (2, -1) cells
        self.assertEqual(out[3, 6, 0], 1)
        self.assertEqual(out.sum(), 1)
        self.assertEqual(_shift_xy(L, 20, 0).sum(), 0)

    def test_recenter(self):
        m = VoxelMap(self.cfg.map)
        m.L[200, 200, 20] = 3.0                 # cell at world (0.05, 0.05, ...)
        self.assertFalse(m.recenter([3.0, 0.0]))
        self.assertTrue(m.recenter([15.0, 0.0]))
        idx = np.argwhere(m.L > 0)[0]
        world = m.origin + (idx + 0.5) * m.res
        self.assertTrue(np.allclose(world[:2], [0.05, 0.05], atol=1e-6))


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()

    def wall_with_gap(self):
        occ = np.zeros((200, 200), bool)
        occ[100, :] = True                       # wall along y at x index 100 (world x = 0.05)
        occ[100, 90:110] = False                 # 2 m gap around world y = 0
        return snap_from(occ)

    # The 2-D A* route planner was removed on 30 November 2026 (SUPER, in Track Fly, plans every way). Its tests
    # (path through a gap, no shortcut through the keep-out, escape from inside it, no corner cutting, numba equal
    # to the Python reference) went with it; what remains is the map query that replaced it: reachable_mask.
    def test_the_free_region_goes_through_a_gap_and_not_through_a_wall(self):
        cm = build_costmap(self.wall_with_gap(), self.cfg.planner)
        m = reachable_mask(cm, [-5.0, 6.0], self.cfg.planner.escape_radius_m)
        goal = cm.snap.world_to_cell([5.0, 6.0])
        self.assertTrue(m[goal[0], goal[1]])
        occ = np.zeros((200, 200), bool)
        occ[100, :] = True
        cm = build_costmap(snap_from(occ), self.cfg.planner)
        m = reachable_mask(cm, [-5.0, 0.0], self.cfg.planner.escape_radius_m)
        goal = cm.snap.world_to_cell([5.0, 0.0])
        self.assertFalse(m[goal[0], goal[1]])

    def test_a_start_inside_the_keep_out_can_leave_it(self):
        occ = np.zeros((200, 200), bool)
        occ[103, 90:111] = True                  # wall 0.3 m east of the start: start is forbidden
        cm = build_costmap(snap_from(occ), self.cfg.planner)
        self.assertTrue(cm.lethal[tuple(cm.snap.world_to_cell([0.05, 0.05]))])
        m = reachable_mask(cm, [0.05, 0.05], self.cfg.planner.escape_radius_m)
        goal = cm.snap.world_to_cell([-3.0, 0.0])
        self.assertTrue(m[goal[0], goal[1]])

    def test_standoff_goal(self):
        occ = np.zeros((200, 200), bool)
        occ[148:152, 98:102] = True              # target object around world (5, 0)
        cm = build_costmap(snap_from(occ), self.cfg.planner)
        g = choose_standoff_goal(cm, [5.0, 0.0], [0.0, 0.0], 2.0)
        self.assertIsNotNone(g)
        self.assertAlmostEqual(float(np.linalg.norm(g - [5.0, 0.0])), 2.0, delta=0.05)
        self.assertLess(g[0], 5.0)               # on the drone's side

    def test_hover_point_in_a_closed_pocket_is_not_chosen(self):
        """The 2026-11-10 bench failure: the hover spot nearest the drone lay in a pocket no path reaches, although
        reachable spots existed on the same rings."""
        occ = np.zeros((200, 200), bool)
        occ[158:162, 98:102] = True                       # the target around world (6, 0)
        occ[120, 85:116] = occ[150, 85:116] = True        # a closed box x 2..5, y -1.5..1.5 between the drone and it:
        occ[120:151, 85] = occ[120:151, 115] = True       # its free middle holds the ring spot nearest the drone (4, 0)
        cm = build_costmap(snap_from(occ), self.cfg.planner)
        drone, target = [0.0, 0.0], [6.0, 0.0]
        naive = choose_standoff_goal(cm, target, drone, 2.0)
        self.assertLess(float(np.linalg.norm(naive - [4.0, 0.0])), 0.15)
        reach = reachable_mask(cm, drone, self.cfg.planner.escape_radius_m)
        self.assertFalse(reach[tuple(cm.snap.world_to_cell(naive))])          # what the old choice led to
        g, how = approach_goal(cm, self.cfg.planner, target, drone, 2.0)
        self.assertEqual(how, "standoff")
        self.assertTrue(reach[tuple(cm.snap.world_to_cell(g))], g)
        self.assertLessEqual(float(np.linalg.norm(g - target)), 2.0 + 1.5 + 0.05)

    def test_farther_hover_point_when_the_rings_are_cut_off(self):
        occ = np.zeros((200, 200), bool)
        occ[148:152, 98:102] = True                       # target at (5, 0)
        for a in np.radians(np.arange(0, 360, 0.5)):      # a closed fence 3.8 m around it: every ring spot 2.0-3.5 m
            i, j = (np.array([5.0, 0.0]) + 3.8 * np.array([math.cos(a), math.sin(a)]) + 10.0) / 0.1   # is inside
            occ[int(i), int(j)] = True
        cm = build_costmap(snap_from(occ), self.cfg.planner)
        g, how = approach_goal(cm, self.cfg.planner, [5.0, 0.0], [-3.0, 0.0], 2.0)
        self.assertEqual(how, "farther")
        reach = reachable_mask(cm, [-3.0, 0.0], self.cfg.planner.escape_radius_m)
        self.assertTrue(reach[tuple(cm.snap.world_to_cell(g))])
        d = float(np.linalg.norm(g - [5.0, 0.0]))
        self.assertGreater(d, 3.8 + 0.9 - 0.1)            # just outside the fence's keep-out ...
        self.assertLess(d, 8.0 - 0.3 + 1e-6)              # ... and closer than the drone is now

    def test_a_boxed_in_drone_gets_no_hover_point(self):
        occ = np.zeros((200, 200), bool)
        occ[90:111, 90] = occ[90:111, 110] = occ[90, 90:111] = occ[110, 90:111] = True   # box around (0, 0)
        cm = build_costmap(snap_from(occ), self.cfg.planner)
        self.assertEqual(approach_goal(cm, self.cfg.planner, [0.0, 4.0], [0.0, 0.0], 2.0), (None, "none"))

    def test_seen_hover_points_are_preferred(self):
        occ = np.zeros((200, 200), bool)
        occ[148:152, 98:102] = True                       # target at (5, 0)
        occ[128:135, 70:130] = True                       # a desk in front of it (x 2.8..3.5): front rings blocked
        known = np.zeros_like(occ)
        known[:150, :] = True                             # the camera saw up to the target, nothing behind it
        cm = build_costmap(snap_from(occ, known=known), self.cfg.planner)
        g, how = approach_goal(cm, self.cfg.planner, [5.0, 0.0], [0.0, 0.0], 2.0)
        self.assertIsNotNone(g)
        ij = cm.snap.world_to_cell(g)
        self.assertTrue(known[ij[0], ij[1]], g)            # beside the target, not behind it in unseen space

    def test_hold_and_turn_in_place_is_rate_limited(self):
        f = HoldTurn(self.cfg.flight)
        sp = f.turn_to(0.0, 1.5, 0.1, [1.0, 2.0], math.radians(90))
        self.assertEqual(sp.mode, "YAW_FIRST")
        self.assertTrue(np.allclose(sp.xyz, [1.0, 2.0, 1.5]))
        self.assertAlmostEqual(math.degrees(sp.yaw), 90 - self.cfg.flight.max_yaw_rate_deg_s * 0.1, places=5)
        self.assertEqual(f.hold(1.5, "x").mode, "HOLD")


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.sf = SafetyFilter(self.cfg)
        self.sf.set_home([0, 0])
        occ = np.zeros((200, 200), bool)
        occ[110, 95:105] = True                  # obstacle at world x = 1.05, y ~ 0
        self.cm = build_costmap(snap_from(occ), self.cfg.planner)

    def test_geofence_and_altitude_clamp(self):
        pose = Pose.from_xyz_yaw(time.time(), [11.5, 0, 1.5], 0.0)
        sp = Setpoint(np.array([12.5, 0.0, 9.0]), 0.0, "FOLLOW")
        free = build_costmap(snap_from(np.zeros((400, 400), bool), origin=(-20, -20)), self.cfg.planner)
        r = self.sf.apply(sp, pose, 0.0, 0.0, free, 0.0, airborne=True)
        self.assertLessEqual(np.linalg.norm(r.setpoint.xyz[:2]), self.cfg.geofence.radius_m + 1e-9)
        self.assertEqual(r.setpoint.xyz[2], self.cfg.geofence.max_alt_m)

    def test_stale_pose_repeats_last(self):
        pose = Pose.from_xyz_yaw(time.time(), [0, 0, 1.5], 0.0)
        sp = Setpoint(np.array([-0.5, 0.0, 1.5]), 0.0, "FOLLOW")
        first = self.sf.apply(sp, pose, 0.0, 0.0, self.cm, 0.0, True)
        r = self.sf.apply(Setpoint(np.array([-1.0, 0, 1.5]), 0.0, "FOLLOW"), pose, 2.0, 0.0, self.cm, 0.0, True)
        self.assertTrue(r.held)
        self.assertTrue(np.allclose(r.setpoint.xyz, first.setpoint.xyz))

    def test_brakes_before_obstacle_but_allows_escape(self):
        pose = Pose.from_xyz_yaw(time.time(), [-1.0, 0, 1.5], 0.0)
        r = self.sf.apply(Setpoint(np.array([0.2, 0.0, 1.5]), 0.0, "FOLLOW"), pose, 0.0, 0.0, self.cm, 0.0, True)
        self.assertFalse(r.held, r.reasons)                        # ends 0.8 m from it: allowed
        r = self.sf.apply(Setpoint(np.array([0.6, 0.0, 1.5]), 0.0, "FOLLOW"), pose, 0.0, 0.0, self.cm, 0.0, True)
        self.assertTrue(r.held)                                    # would end 0.45 m from it
        self.assertTrue(np.allclose(r.setpoint.xyz[:2], [-1.0, 0.0]))
        near = Pose.from_xyz_yaw(time.time(), [0.7, 0, 1.5], 0.0)    # already too close: moving away is fine
        r = self.sf.apply(Setpoint(np.array([0.0, 0.0, 1.5]), 0.0, "FOLLOW"), near, 0.0, 0.0, self.cm, 0.0, True)
        self.assertFalse(r.held, r.reasons)

    def test_stale_camera_or_map_brakes_only_when_moving(self):
        pose = Pose.from_xyz_yaw(time.time(), [-3.0, 0, 1.5], 0.0)
        r = self.sf.apply(Setpoint(np.array([-2.5, 0.0, 1.5]), 0.0, "FOLLOW"), pose, 0.0, 5.0, self.cm, 0.0, True)
        self.assertTrue(r.held)
        r = self.sf.apply(Setpoint(np.array([-3.0, 0.0, 1.5]), 0.5, "YAW_FIRST"), pose, 0.0, 5.0, self.cm, 0.0, True)
        self.assertFalse(r.held)


class LinkTests(unittest.TestCase):
    def test_null_link_never_commands(self):
        l = NullLink()
        self.assertFalse(l.send_setpoint([0, 0, 1], 0.0))
        self.assertFalse(l.takeoff(1.0)[0])
        p, gap = l.pose_at(time.time() - 5)
        self.assertEqual(gap, 0.0)


class CalibrationTests(unittest.TestCase):
    def test_floor_fit_recovers_height_pitch_roll(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("calib", ROOT / "scripts" / "calibrate_floor.py")
        calib = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(calib)
        cam_m = CameraModel(K["fx"], K["fy"], K["cx"], K["cy"], 640, 480, (0, 0, 0), 3.0, 10.0, 0.0)
        pose = Pose.from_xyz_yaw(0, [0, 0, 0.9], 0.0)
        R, t = cam_m.cam_to_world(pose)
        # the floor z = 0 seen from 0.9 m by a camera rolled 3 deg and pitched 10 deg down: depth along the optical
        # axis of each pixel's ray (it was rendered by the removed Python simulator; the same plane, computed)
        vs, us = np.mgrid[0:480, 0:640].astype(float)
        rays = np.stack([(us - K["cx"]) / K["fx"], (vs - K["cy"]) / K["fy"], np.ones_like(us)], axis=-1)
        down = -(rays @ R.T)[..., 2]
        depth = np.where(down > 1e-3, t[2] / np.maximum(down, 1e-3), 0.0)
        depth[depth > 10.0] = 0.0
        depth = depth.astype(np.float32)
        n, d, inl = calib.fit_floor(depth, K, np.random.default_rng(0))
        self.assertAlmostEqual(abs(d), 0.9, delta=0.02)
        self.assertAlmostEqual(math.degrees(math.atan2(n[2], n[1])), 10.0, delta=0.5)
        self.assertAlmostEqual(math.degrees(math.atan2(n[0], n[1])), 3.0, delta=0.5)

    def test_noisy_far_floor_beats_a_tilted_surface(self):
        """Level camera 0.88 m up: the floor is only seen beyond ~2.3 m with stereo noise growing with depth,
        and a tilted surface (a ramp-like object) fills part of the lower view. The fit must find the floor
        (it found a 49 deg plane on the bench before the tolerance and tilt limits, 2026-11-05)."""
        import importlib.util
        spec = importlib.util.spec_from_file_location("calib", ROOT / "scripts" / "calibrate_floor.py")
        calib = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(calib)
        rng = np.random.default_rng(1)
        h, w = 480, 640
        vs, us = np.mgrid[0:h, 0:w].astype(float)
        ray_y = (vs - K["cy"]) / K["fy"]                         # optical frame, level camera
        depth = np.where(ray_y > 1e-3, 0.88 / np.maximum(ray_y, 1e-3), 0.0)
        depth += depth ** 2 * 0.006 * rng.standard_normal(depth.shape)           # ~2.4 cm at 2 m, 10 cm at 4 m
        tilted = (us > 320) & (vs > 300)                         # a surface tilted 45 deg toward the camera
        depth[tilted] = 1.6 + (vs[tilted] - 300) * 0.004
        depth[(depth < 0.3) | (depth > 6.0)] = 0.0
        n, d, inl = calib.fit_floor(depth.astype(np.float32), K, np.random.default_rng(0))
        self.assertAlmostEqual(abs(d), 0.88, delta=0.04)
        self.assertLess(abs(math.degrees(math.atan2(n[2], n[1]))), 1.5)


if __name__ == "__main__":
    unittest.main()
