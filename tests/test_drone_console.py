"""The drone-console integration (DRONE_CONSOLE.md), without ROS:

    venv/bin/python -m unittest -v tests.test_drone_console

console recordings (MCAP + CDR), depth alignment, the MID-360 (parsing, rays, mount, ground guard), the lidar
config, the drone-console preflight verdicts, and the stack with a LiDAR. The real recording
~/console/data/bags/test_1 is used when present, read only; the console itself is never written."""
import ctypes
import ctypes.util
import json
import math
import os
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentic_nav import drone_console as dc  # noqa: E402
from agentic_nav.config import load_config  # noqa: E402
from agentic_nav.console_bag import (MAGIC, BagError, DepthAligner, bag_files, bag_topics, decode_camera_info,  # noqa: E402
                                    decode_image, decode_pointcloud2, decode_pose_stamped, image_array, iter_messages,
                                    layout, static_transform)
from agentic_nav.geometry import Pose, rpy_to_R  # noqa: E402
from agentic_nav.lidar import (GroundCheck, ImuGravity, LidarMount, best_ground_plane, fit_ground_plane,  # noqa: E402
                              lidar_rays, mount_tilt_from_up, parse_cloud)

REAL_BAG = Path.home() / "console" / "data" / "bags" / "test_1"
REAL_MID360 = ROOT / "tests" / "data" / "mid360_bench_20261110.npz"   # the X6 on the lab bench, 8 scans + its IMU


# ------------------------------------------------------------------ writers for synthetic data
class CdrW:
    """Minimal little-endian CDR writer (the inverse of console_bag.Cdr) for test messages."""

    def __init__(self):
        self.b = bytearray(b"\x00\x01\x00\x00")

    def _al(self, n):
        self.b += b"\x00" * ((-(len(self.b) - 4)) % n)

    def p(self, fmt, v):
        self._al(struct.calcsize("<" + fmt))
        self.b += struct.pack("<" + fmt, v)
        return self

    def arr(self, fmt, vals):
        self._al(struct.calcsize("<" + fmt))
        self.b += struct.pack(f"<{len(vals)}{fmt}", *vals)
        return self

    def s(self, text):
        raw = text.encode() + b"\0"
        self.p("I", len(raw))
        self.b += raw
        return self

    def octets(self, data):
        self.p("I", len(data))
        self.b += bytes(data)
        return self

    def header(self, stamp, frame):
        sec = int(math.floor(stamp))
        return self.p("i", sec).p("I", int(round((stamp - sec) * 1e9))).s(frame)


def image_msg(stamp, frame, arr, encoding):
    h, w = arr.shape[:2]
    step = arr.strides[0]
    return bytes(CdrW().header(stamp, frame).p("I", h).p("I", w).s(encoding).p("B", 0).p("I", step)
                 .octets(np.ascontiguousarray(arr).tobytes()).b)


LIVOX_FIELDS = [("x", 0, 7, 1), ("y", 4, 7, 1), ("z", 8, 7, 1), ("intensity", 12, 7, 1), ("tag", 16, 2, 1),
                ("line", 17, 2, 1), ("timestamp", 18, 8, 1)]


def livox_bytes(xyz):
    rec = np.zeros(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("i", "<f4"), ("tag", "u1"),
                                    ("line", "u1"), ("t", "<f8")])
    rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    return rec.tobytes()


def cloud_msg(stamp, frame, xyz):
    w = CdrW().header(stamp, frame).p("I", 1).p("I", len(xyz)).p("I", len(LIVOX_FIELDS))
    for name, off, dt, cnt in LIVOX_FIELDS:
        w.s(name).p("I", off).p("B", dt).p("I", cnt)
    return bytes(w.p("B", 0).p("I", 26).p("I", 26 * len(xyz)).octets(livox_bytes(xyz)).p("B", 1).b)


def _rec(op, body):
    return struct.pack("<BQ", op, len(body)) + body


def _str(t):
    return struct.pack("<I", len(t.encode())) + t.encode()


def write_mcap(path, msgs, compression=""):
    schemas, chans, recs = {}, {}, []
    for topic, kind, _, _ in msgs:
        if kind not in schemas:
            schemas[kind] = len(schemas) + 1
            recs.append(_rec(3, struct.pack("<H", schemas[kind]) + _str(kind) + _str("ros2msg") + struct.pack("<I", 0)))
        if topic not in chans:
            chans[topic] = len(chans) + 1
            recs.append(_rec(4, struct.pack("<HH", chans[topic], schemas[kind]) + _str(topic) + _str("cdr")
                             + struct.pack("<I", 0)))
    recs += [_rec(5, struct.pack("<HIQQ", chans[t], i, log, log) + d) for i, (t, _, log, d) in enumerate(msgs)]
    payload = b"".join(recs)
    if compression == "zstd":
        lib = ctypes.CDLL(ctypes.util.find_library("zstd"))
        lib.ZSTD_compressBound.restype = ctypes.c_size_t
        lib.ZSTD_compress.restype = ctypes.c_size_t
        lib.ZSTD_compress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int]
        cap = lib.ZSTD_compressBound(ctypes.c_size_t(len(payload)))
        buf = ctypes.create_string_buffer(cap)
        size = lib.ZSTD_compress(buf, cap, payload, len(payload), 3)    # before reading buf.raw
        stored = buf.raw[:size]
    else:
        stored = payload
    chunk = struct.pack("<QQQI", 0, 0, len(payload), 0) + _str(compression) + struct.pack("<Q", len(stored)) + stored
    Path(path).write_bytes(MAGIC + _rec(1, _str("ros2") + _str("test")) + _rec(6, chunk)
                           + _rec(15, struct.pack("<I", 0)) + MAGIC)


# ======================================================================================== recordings
class RecordingTests(unittest.TestCase):
    def test_mcap_reads_messages_in_order_with_and_without_compression(self):
        msgs = [("/mavros/livox/lidar", "sensor_msgs/msg/PointCloud2", 10 + i, b"\x00\x01\x00\x00" + bytes([i])) for i in range(3)]
        msgs.append(("/mavros/realsense/imu", "sensor_msgs/msg/Imu", 20, b"\x00\x01\x00\x00imu"))
        kinds = [""] + (["zstd"] if ctypes.util.find_library("zstd") else [])
        with tempfile.TemporaryDirectory() as d:
            for kind in kinds:
                p = Path(d) / f"r_{kind or 'plain'}.mcap"
                write_mcap(p, msgs, kind)
                got = [(m.topic, m.log_time_ns, m.data) for m in iter_messages(p)]
                self.assertEqual(got, [(t, log, data) for t, _, log, data in msgs])
                self.assertEqual([m.topic for m in iter_messages(p, topics=["/mavros/realsense/imu"])],
                                 ["/mavros/realsense/imu"])

    def test_split_files_play_in_order_and_bad_files_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            for i in (10, 2, 0):
                write_mcap(Path(d) / f"rec_{i}.mcap", [("/t", "std_msgs/msg/String", i, b"\x00\x01\x00\x00")])
            self.assertEqual([f.name for f in bag_files(d)], ["rec_0.mcap", "rec_2.mcap", "rec_10.mcap"])
            self.assertEqual(bag_topics(d), {"/t": "std_msgs/msg/String"})
            (Path(d) / "x.mcap").write_bytes(b"not mcap")
            with self.assertRaises(BagError):
                list(iter_messages(Path(d) / "x.mcap"))

    def test_cdr_messages_decode(self):
        rgb = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
        m = decode_image(image_msg(12.5, "cam", rgb, "rgb8"))
        self.assertEqual((m["stamp"], m["frame"], m["width"], m["height"]), (12.5, "cam", 6, 4))
        np.testing.assert_array_equal(image_array(m), rgb)
        np.testing.assert_array_equal(image_array(decode_image(image_msg(1.0, "c", rgb[..., ::-1].copy(), "bgr8"))), rgb)
        depth = np.array([[0, 1500], [3000, 65535]], np.uint16)
        np.testing.assert_allclose(image_array(decode_image(image_msg(1.0, "d", depth, "16UC1"))), depth * 0.001)
        xyz = np.array([[1, 2, 3], [-4, 5.5, -6]], np.float32)
        pc = decode_pointcloud2(cloud_msg(7.25, "livox_frame", xyz))
        self.assertEqual((pc["frame"], pc["point_step"], pc["width"]), ("livox_frame", 26, 2))
        np.testing.assert_allclose(parse_cloud(pc["fields"], pc["height"], pc["width"], pc["point_step"], pc["row_step"],
                                               pc["data"]), xyz)
        info = bytes(CdrW().header(1.0, "o").p("I", 480).p("I", 640).s("plumb_bob").p("I", 5).arr("d", [0.1] * 5)
                     .arr("d", list(range(9))).arr("d", [1.0] * 9).arr("d", [2.0] * 12).b)
        ci = decode_camera_info(info)
        self.assertEqual((ci["width"], ci["height"], ci["k"][4], ci["p"][11]), (640, 480, 4.0, 2.0))
        pose = bytes(CdrW().header(3.0, "map").arr("d", [1.0, 2.0, 3.0]).arr("d", [0.0, 0.0, 0.0, 1.0]).b)
        self.assertEqual(decode_pose_stamped(pose)["xyz"], (1.0, 2.0, 3.0))

    def test_layout_prefers_aligned_depth(self):
        ns = "/mavros/realsense"
        L = layout({f"{ns}/color/image_raw": "", f"{ns}/depth/image_rect_raw": "", "/mavros/livox/lidar": ""})
        self.assertEqual((L.depth_kind, L.lidar, L.pose), ("unaligned", "/mavros/livox/lidar", None))
        L = layout({f"{ns}/color/image_raw/compressed": "", f"{ns}/aligned_depth_to_color/image_raw/compressedDepth": "",
                    f"{ns}/depth/image_rect_raw": "", "/mavros/local_position/pose": ""})
        self.assertEqual((L.color_kind, L.depth_kind, L.pose is not None), ("compressed", "aligned_compressed", True))


class AlignmentTests(unittest.TestCase):
    K = [400.0, 0, 320, 0, 400.0, 240, 0, 0, 1]

    def test_identity_keeps_a_plane_and_a_baseline_shifts_by_disparity(self):
        depth = np.full((480, 640), 2.0, np.float32)
        out = DepthAligner(self.K, self.K, np.eye(3), np.zeros(3), (640, 480)).align(depth)
        self.assertTrue(np.allclose(out[1:-1, 1:-1], 2.0))
        near = np.zeros((480, 640), np.float32)
        near[200:240, 300:340] = 1.0                                # a 1 m square, nothing else
        moved = DepthAligner(self.K, self.K, np.eye(3), np.array([0.05, 0.0, 0.0]), (640, 480)).align(near)
        cols = np.where(moved.max(axis=0) > 0)[0]
        self.assertAlmostEqual(cols.min() - 300, 400 * 0.05 / 1.0, delta=1.0)    # disparity fx * b / z = 20 px

    def test_nearest_surface_wins(self):
        depth = np.full((480, 640), 5.0, np.float32)
        depth[100:150, 100:150] = 1.0
        out = DepthAligner(self.K, self.K, np.eye(3), np.zeros(3), (640, 480)).align(depth)
        self.assertTrue(np.allclose(out[110:140, 110:140], 1.0))

    def test_static_transform_chain(self):
        tfs = [("link", "color_frame", (0.0, 0.015, 0.0), (0, 0, 0, 1)), ("color_frame", "color_opt", (0, 0, 0), (-.5, .5, -.5, .5)),
               ("link", "depth_frame", (0.0, 0.0, 0.0), (0, 0, 0, 1)), ("depth_frame", "depth_opt", (0, 0, 0), (-.5, .5, -.5, .5))]
        R, t = static_transform(tfs, "color_opt", "depth_opt")
        np.testing.assert_allclose(R, np.eye(3), atol=1e-12)
        # the depth origin seen from a colour camera 15 mm to its left (+y FLU): +15 mm along optical x (right)
        np.testing.assert_allclose(t, [0.015, 0.0, 0.0], atol=1e-12)
        with self.assertRaises(BagError):
            static_transform(tfs + [("other", "z", (0, 0, 0), (0, 0, 0, 1))], "color_opt", "z")


# ============================================================================================ LiDAR
def ground_cloud(height, R_lidar_in_level, n=4000, seed=1, clutter=True):
    """Points of flat ground `height` below a LiDAR whose orientation in a level world is R (sensor frame)."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-10, 10, (n, 2))
    pw = np.column_stack([xy, np.full(n, -height)]) + rng.normal(0, 0.01, (n, 3)) * [0, 0, 1]
    if clutter:
        wall = np.column_stack([np.full(800, 4.0), rng.uniform(-4, 4, 800), rng.uniform(-height, 2.0, 800)])
        pw = np.vstack([pw, wall])
    return (pw @ R_lidar_in_level).astype(np.float32)               # R^T p, row form


class LidarTests(unittest.TestCase):
    def test_parse_handles_the_livox_layout_and_rejects_bad_ones(self):
        xyz = np.random.default_rng(0).normal(size=(50, 3)).astype(np.float32)
        data = livox_bytes(xyz)
        np.testing.assert_allclose(parse_cloud(LIVOX_FIELDS, 1, 50, 26, 26 * 50, data), xyz)
        np.testing.assert_allclose(parse_cloud(LIVOX_FIELDS, 1, 50, 26, 999999, data), xyz)  # stale row_step, dense
        with self.assertRaises(ValueError):
            parse_cloud([("x", 0, 7, 1)], 1, 50, 26, 26 * 50, data)
        bad = livox_bytes(np.array([[np.nan, 0, 0], [1, 1, 1]], np.float32))
        self.assertEqual(len(parse_cloud(LIVOX_FIELDS, 1, 2, 26, 52, bad)), 1)

    def test_rays_apply_pose_and_an_upside_down_mount(self):
        cfg = load_config(overrides=["lidar.mount_roll_deg=180", "lidar.mount_pitch_deg=0", "lidar.mount_yaw_deg=0",
                                     "lidar.mount_xyz=[0.1,0,-0.2]"]).lidar
        mount = LidarMount.from_cfg(cfg)
        pose = Pose(0.0, np.array([5.0, 1.0, 3.0]), rpy_to_R(0, 0, math.pi / 2))
        xyz = np.array([[2.0, 0.0, 1.0], [0.3, 0, 0], [30.0, 0.0, 0.0]], np.float32)   # 1 m "up" for an inverted LiDAR
        pts, hit, origin = lidar_rays(xyz, pose, mount, min_range=0.6, max_range=20.0)
        np.testing.assert_allclose(origin, [5.0, 1.1, 2.8], atol=1e-9)
        self.assertEqual(len(pts), 2)                                # the 0.3 m point is the airframe
        np.testing.assert_allclose(pts[0], [5.0, 3.1, 1.8], atol=1e-5)  # forward = north, inverted: up -> down
        self.assertEqual(hit.tolist(), [True, False])
        self.assertAlmostEqual(float(np.linalg.norm(pts[1] - origin)), 20.0, places=4)  # cut at max range

    def test_tilt_solver_inverts_the_mount(self):
        rng = np.random.default_rng(3)
        for _ in range(300):
            roll, pitch, yaw = (math.radians(a) for a in (rng.uniform(-179, 179), rng.uniform(-60, 60), rng.uniform(-180, 180)))
            up_sensor = rpy_to_R(roll, pitch, yaw).T @ [0, 0, 1]
            p, r = mount_tilt_from_up(up_sensor, yaw_rad=yaw)
            self.assertAlmostEqual(p, pitch, places=9)
            self.assertAlmostEqual(r, roll, places=9)

    def test_ground_check_accepts_the_true_mount_and_catches_wrong_ones(self):
        true_R = rpy_to_R(math.pi, math.radians(2), 0)                  # hung upside down, 2 deg pitch
        cloud = ground_cloud(0.5, true_R)
        level = Pose(0.0, np.zeros(3), np.eye(3))
        cfg = load_config().lidar
        for roll, pitch, want, text in ((180, 2, "ok", "ground level"), (0, 0, "fail", "ABOVE"),
                                        (180, 20, "fail", "tilted")):
            cfg.mount_roll_deg, cfg.mount_pitch_deg = roll, pitch
            g = GroundCheck(LidarMount.from_cfg(cfg), tol_deg=8.0, roll_deg=roll)
            self.assertEqual(g.update(cloud, level, now=1.0), want, g.reason)
            self.assertIn(text, g.reason)
        plane = best_ground_plane(cloud, [(0, 0, 1), (0, 0, -1)])
        p, r = mount_tilt_from_up(plane.normal)
        self.assertAlmostEqual(abs(math.degrees(r)), 180, delta=0.5)
        self.assertAlmostEqual(math.degrees(p), 2, delta=0.5)
        self.assertAlmostEqual(plane.height, 0.5, delta=0.02)

    def test_config_defaults_overrides_and_validation(self):
        cfg = load_config()
        self.assertFalse(cfg.lidar.enabled)
        self.assertEqual(cfg.lidar.topic, "/mavros/livox/lidar")
        self.assertEqual(cfg.lidar.imu_topic, "/mavros/livox/imu")
        self.assertGreater(abs(cfg.lidar.mount_roll_deg), 170)          # measured: upside down and turned sideways
        self.assertAlmostEqual(cfg.lidar.mount_yaw_deg, 90.0)
        cfg = load_config(overrides=["lidar.enabled=true", "lidar.mount_roll_deg=-179.5"])
        self.assertTrue(cfg.lidar.enabled)
        for bad in ("lidar.mount_roll_deg=200", "lidar.max_range_m=0.1", "lidar.integrate_hz=0", "lidar.mount_xyz=[0,0,9]"):
            with self.assertRaises(ValueError, msg=bad):
                load_config(overrides=[bad])
        # by design the defaults live in code: a running stack that re-reads default.yaml never meets a new key
        self.assertNotIn("\nlidar:", (ROOT / "config" / "default.yaml").read_text())

    def test_imu_gravity_reports_up_only_when_steady(self):
        def fed(accel, gyro=(0.0, 0.0, 0.0), n=60, end=100.0):
            g = ImuGravity(window_s=0.5, max_age_s=0.5)
            for i in range(n):
                g.offer(accel, gyro, now=end - (n - 1 - i) / 200.0)
            return g
        up, state = fed((0.0, 0.0, -1.0)).gravity(now=100.0)                 # the MID-360 reports g
        self.assertEqual(state, "steady")
        np.testing.assert_allclose(up, [0, 0, -1])
        up, state = fed((0.0, 0.0, 9.80665)).gravity(now=100.0)              # a driver in m/s^2 reads the same
        self.assertEqual(state, "steady")
        np.testing.assert_allclose(up, [0, 0, 1])
        self.assertEqual(fed((0.0, 0.0, 1.3)).gravity(now=100.0), (None, "moving"))             # accelerating
        self.assertEqual(fed((0.0, 0.0, 1.0), gyro=(0.0, 0.0, 0.6)).gravity(now=100.0), (None, "moving"))  # turning
        self.assertEqual(fed((0.0, 0.0, 1.0), n=5).gravity(now=100.0), (None, "none"))          # too few samples
        self.assertEqual(fed((0.0, 0.0, 1.0)).gravity(now=101.0), (None, "none"))               # the IMU went silent
        self.assertEqual(ImuGravity().gravity(), (None, "none"))

    def test_ground_check_holds_its_verdict_while_the_imu_shows_motion(self):
        cloud = ground_cloud(0.5, rpy_to_R(math.pi, 0, 0))
        level = Pose(0.0, np.zeros(3), np.eye(3))
        g = GroundCheck(LidarMount(rpy_to_R(math.pi, 0, 0), np.zeros(3)), every_s=0.0)
        self.assertEqual(g.update(cloud, level, now=1.0, gravity=(None, "moving")), "unverified")
        self.assertIn("steady", g.reason)
        self.assertEqual(g.update(cloud, level, now=2.0, gravity=(np.array([0.0, 0.0, -1.0]), "steady")), "ok")
        self.assertEqual(g.method, "gravity")
        self.assertEqual(g.update(cloud, level, now=3.0, gravity=(None, "moving")), "ok")      # kept, not re-judged
        self.assertEqual(g.update(cloud, level, now=4.0, gravity=(None, "none")), "ok")        # no IMU: the ground
        self.assertEqual(g.method, "ground")

    def test_the_ground_is_the_lowest_surface_not_a_bench_above_it(self):
        rng = np.random.default_rng(5)
        up = (0.0, 0.0, 1.0)
        floor = np.column_stack([rng.uniform(-6, 6, (1500, 2)), np.full(1500, -1.0)])         # 1 m below the sensor
        bench = np.column_stack([rng.uniform(-1.5, 1.5, (3000, 2)), np.full(3000, -0.2)])     # more points, but higher
        plane = fit_ground_plane(np.vstack([floor, bench]), up)
        self.assertAlmostEqual(plane.height, 1.0, delta=0.02)


@unittest.skipUnless(REAL_MID360.is_file(), "the real MID-360 samples are missing")
class RealMid360Tests(unittest.TestCase):
    """Scans and IMU recorded from the MID-360 on the X6 (upside down, parked on the bench, 2026-11-10). Synthetic
    clouds cannot catch what these do: a horizontal slice through real walls looks like level ground."""
    MEASURED = dict(roll=-178.9, pitch=-0.08, yaw=90.0)

    @classmethod
    def setUpClass(cls):
        z = np.load(REAL_MID360)
        cls.clouds = [z[k] for k in sorted(k for k in z.files if k.startswith("cloud"))]
        cls.imu = z["imu"]
        up = cls.imu[:, :3].mean(axis=0)
        cls.gravity = (up / np.linalg.norm(up), "steady")
        cls.level = Pose(0.0, np.array([0.0, 0.0, 0.93]), np.eye(3))

    def verdicts(self, roll, pitch, yaw, gravity):
        mount = LidarMount(rpy_to_R(math.radians(roll), math.radians(pitch), math.radians(yaw)), np.zeros(3))
        out = []
        for i, xyz in enumerate(self.clouds):
            g = GroundCheck(mount, every_s=0.0, roll_deg=roll)
            out.append(g.update(xyz, self.level, now=float(i), gravity=gravity))
        return out

    def test_real_clouds_have_no_return_shots_that_never_become_rays(self):
        for xyz in self.clouds:
            none = np.all(xyz == 0, axis=1)
            self.assertGreater(none.mean(), 0.4)                    # about half of the shots return nothing here
            pts, hit, origin = lidar_rays(xyz, self.level, LidarMount(np.eye(3), np.zeros(3)), min_range=0.6, max_range=20.0)
            self.assertFalse(np.any(np.all(pts == origin, axis=1)))
            self.assertLess(len(pts), np.count_nonzero(~none))

    def test_the_imu_rejects_the_old_default_and_accepts_the_measured_mount(self):
        self.assertEqual(set(self.verdicts(0.0, 0.0, 0.0, self.gravity)), {"fail"})
        self.assertEqual(set(self.verdicts(self.MEASURED["roll"], self.MEASURED["pitch"], 90.0, self.gravity)), {"ok"})
        self.assertEqual(set(self.verdicts(self.MEASURED["roll"], 20.0, 90.0, self.gravity)), {"fail"})

    def test_without_an_imu_the_ground_plane_does_not_accept_the_wrong_way_up(self):
        self.assertNotIn("ok", self.verdicts(0.0, 0.0, 0.0, None))                # a wall slice is not the ground
        good = self.verdicts(self.MEASURED["roll"], self.MEASURED["pitch"], 90.0, None)
        self.assertGreaterEqual(good.count("ok"), 6)
        self.assertNotIn("fail", good)

    def test_the_ground_found_is_the_lab_floor_under_the_bench(self):
        heights = []
        for x in self.clouds:
            try:
                heights.append(fit_ground_plane(x, self.gravity[0]).height)
            except ValueError:                                                    # a scan with too little floor in view
                pass
        self.assertGreaterEqual(len(heights), 6)
        self.assertAlmostEqual(float(np.median(heights)), 0.84, delta=0.03)       # not the bench 0.11 m below the LiDAR

    def test_imu_tilt_is_the_measured_mount(self):
        up = self.imu[:, :3].mean(axis=0)
        pitch, roll = mount_tilt_from_up(up / np.linalg.norm(up), yaw_rad=math.radians(90.0))
        self.assertAlmostEqual(math.degrees(pitch), self.MEASURED["pitch"], delta=0.15)
        self.assertAlmostEqual(math.degrees(roll), self.MEASURED["roll"], delta=0.15)


# ==================================================================================== drone console
def facts(**kw):
    f = {"kind": "lab", "console_dir": "/x", "present": True, "mavros_plugins": ["sys_status", "local_position", "setpoint_velocity"],
         "sensors": {"lidar_ips": ["192.168.1.189"], "lidar_host_ip": "192.168.1.89"}, "fcus": ["usb-CubePilot_CubeOrange+_1-if00"],
         "processes": {"drivers": {"MAVROS": 1, "RealSense": 1, "Livox": 1}, "fcu_url": "/dev/serial/by-id/x:115200",
                       "jazzy": True},
         "lidar_network": (True, "up"), "rmem_max": 212992}
    f.update(kw)
    return f


def graph(**pubs):
    p = {k: 0 for k in dc.TOPICS}
    p.update(state=1, pose=1, color=1, lidar=1)
    p.update(pubs)
    return {"publishers": p, "subscribers": {k: 0 for k in dc.TOPICS}, "position_setpoint_publishers": [],
            "velocity_setpoint_publishers": ["_NODE_NAMESPACE_UNKNOWN_/_NODE_NAME_UNKNOWN_"]}


def rows_by_name(rows):
    return {r["name"]: r for r in rows}


def v2_facts(**kw):
    f = facts(kind="v2", processes={"drivers": {"MAVROS": 1, "USB camera": 1, "LiDAR": 1}, "fcu_url": None, "jazzy": False,
                                    "lab": False})
    f.update(kw)
    return f


class ConsoleV2Tests(unittest.TestCase):
    """Console v2 is the drone console unless the lab console is asked for."""

    def test_console_v2_is_the_default_and_lab_only_when_asked(self):
        old = os.environ.pop("HN_DRONE_CONSOLE", None)
        try:
            self.assertEqual(dc.console_kind(), "v2")
            self.assertEqual(dc.console_dir().name, "console_v2")
            self.assertEqual(dc.topic("color"), "/camera/usb/image_raw")
            self.assertEqual(dc.topic("state", "/x/"), "/x/state")
            self.assertIn("setpoint_velocity", dc.mavros_plugins())       # console_v2/config/mavros_params.yaml
            self.assertEqual(dc.gather_facts()["kind"], "v2")
            os.environ["HN_DRONE_CONSOLE"] = "lab"
            self.assertEqual(dc.topic("lidar"), "/mavros/livox/lidar")
            self.assertEqual(dc.gather_facts()["kind"], "lab")
            os.environ["HN_DRONE_CONSOLE"] = "v3"
            with self.assertRaises(ValueError):
                dc.console_kind()
        finally:
            os.environ.pop("HN_DRONE_CONSOLE", None)
            if old is not None:
                os.environ["HN_DRONE_CONSOLE"] = old

    def test_rows_name_console_v2_and_never_the_lab_console(self):
        g = graph()
        g["subscribers"]["velocity_setpoint"] = 1
        g["velocity_setpoint_publishers"] = []
        rows = dc.evaluate(v2_facts(), g, link_mode="live")
        r = rows_by_name(rows)
        self.assertIn("console v2, running: MAVROS, USB camera, LiDAR", r["Drone console"]["value"])
        self.assertIn("console v2's MAVROS", r["MAVROS"]["value"])
        self.assertEqual((r["Live setpoint path"]["status"], r["Console LiDAR"]["status"]), ("ok", "ok"))
        text = " ".join(x["value"] + x["hint"] for x in rows)
        for gone in ("8080", "Start MAVROS", "drive pad", "lab console"):
            self.assertNotIn(gone, text)
        self.assertEqual(dc.summary_pill(rows), ("console v2: MAVROS ✓ · LiDAR ✓", "ok"))

    def test_what_is_missing_is_said(self):
        r = rows_by_name(dc.evaluate(v2_facts(processes={"drivers": {}}), graph(state=0, lidar=0), link_kind="mavros"))
        self.assertEqual(r["MAVROS"]["status"], "fail")
        self.assertIn("console_v2.sh start", r["MAVROS"]["hint"])
        r = rows_by_name(dc.evaluate(v2_facts(), graph(), lidar_enabled=True))    # --lidar reads raw scans: not there
        self.assertEqual(r["Raw LiDAR cloud"]["status"], "fail")
        r = rows_by_name(dc.evaluate(v2_facts(), graph(), link_mode="live"))       # v2 has no pad: somebody else commands
        self.assertEqual(r["Other velocity commander"]["status"], "warn")
        f = facts(processes={"drivers": {"MAVROS": 1}, "fcu_url": None, "jazzy": False, "lab": False})
        r = rows_by_name(dc.evaluate(f, graph()))                                  # --lab while it is off
        self.assertIn("not running", r["Drone console"]["value"])
        self.assertIn("console v2's MAVROS", r["MAVROS"]["value"])
        f = v2_facts()
        f["processes"]["lab"] = True
        self.assertEqual(rows_by_name(dc.evaluate(f, graph()))["Lab console"]["status"], "warn")


class DroneConsoleTests(unittest.TestCase):
    def test_console_mavros_without_setpoint_position(self):
        # the console's MAVROS as it is: setpoint_velocity subscribed, no setpoint_position -> live sends velocities
        g = graph()
        g["subscribers"]["velocity_setpoint"] = 1
        for mode in ("shadow", "live"):
            r = rows_by_name(dc.evaluate(facts(), g, link_mode=mode))
            self.assertEqual(r["Live setpoint path"]["status"], "ok")
            self.assertIn("agentic_nav sends velocities", r["Live setpoint path"]["value"])
        self.assertEqual(r["MAVROS"]["status"], "ok")
        self.assertIn("this Jetson", r["MAVROS"]["value"])
        self.assertIn("satellite", r["GPS detail"]["value"])
        # a MAVROS that takes neither: nobody would take live setpoints
        r = rows_by_name(dc.evaluate(facts(), graph(), link_mode="shadow"))
        self.assertEqual(r["Live setpoint path"]["status"], "info")
        self.assertIn("would reach nobody", r["Live setpoint path"]["value"])
        live = rows_by_name(dc.evaluate(facts(), graph(), link_mode="live"))
        self.assertEqual(live["Live setpoint path"]["status"], "fail")
        g = graph()
        g["subscribers"]["position_setpoint"] = 1
        r = rows_by_name(dc.evaluate(facts(), g))["Live setpoint path"]
        self.assertEqual(r["status"], "ok")
        self.assertIn("positions", r["value"])

    def test_flight_controller_on_usb_but_mavros_not_started(self):
        f = facts(processes={"drivers": {"RealSense": 1}, "fcu_url": None, "jazzy": True})
        r = rows_by_name(dc.evaluate(f, graph(state=0, pose=0), link_kind="mavros"))
        self.assertEqual(r["MAVROS"]["status"], "fail")
        self.assertIn("Start MAVROS", r["MAVROS"]["hint"])
        self.assertEqual(rows_by_name(dc.evaluate(f, graph(state=0), link_kind="none"))["MAVROS"]["status"], "info")
        none = dc.evaluate(facts(present=False, processes={"drivers": {}}), {}, link_kind="none")
        self.assertEqual(len(none), 1)
        self.assertIn("not found", none[0]["value"])

    def test_other_commanders_lidar_and_udp(self):
        g = graph(velocity_setpoint=1, position_setpoint=1)
        g["position_setpoint_publishers"] = ["/some_other_node"]
        r = rows_by_name(dc.evaluate(facts(), g, link_mode="live", lidar_enabled=True))
        self.assertEqual(r["Other commanders"]["status"], "fail")
        self.assertEqual(r["Console drive pad"]["status"], "warn")
        self.assertIn("another ROS 2 distribution", r["Console drive pad"]["value"])
        g = graph(velocity_setpoint=1)
        g["velocity_setpoint_publishers"] = ["/agentic_nav"]                  # agentic_nav live, no console node
        self.assertNotIn("Console drive pad", rows_by_name(dc.evaluate(facts(), g, link_mode="live")))
        self.assertEqual(r["Console LiDAR"]["status"], "ok")
        self.assertEqual(r["UDP buffers"]["status"], "info")             # 10 Hz clouds survive 208 KB (measured)
        r = rows_by_name(dc.evaluate(facts(lidar_network=(False, "no interface on the Livox subnet")), graph(lidar=0),
                                     lidar_enabled=True))
        self.assertEqual(r["Console LiDAR"]["status"], "fail")
        self.assertIn("Livox subnet", r["Console LiDAR"]["hint"])
        text, cls = dc.summary_pill(dc.evaluate(facts(), graph()))
        self.assertIn("MAVROS ✓", text)

    def test_reads_the_console_configuration_without_writing(self):
        with tempfile.TemporaryDirectory() as d:
            cdir = Path(d)
            (cdir / dc.MAVROS_PARAMS).parent.mkdir(parents=True)
            (cdir / dc.MAVROS_PARAMS).write_text("/**:\n  ros__parameters:\n    plugin_allowlist: [sys_status, command]\n")
            (cdir / dc.DEVICE_CONFIG).parent.mkdir(parents=True)
            (cdir / dc.DEVICE_CONFIG).write_text(json.dumps({"active_robot": "x6", "robots": {"x6": {
                "lidars": [{"ip": "192.168.1.189", "enabled": True}],
                "platform": {"livox_host_ip": "192.168.1.89", "lidar_enable": True,
                             "realsense": {"realsense": {"color_profile": "640x480x15", "align_depth": True}}}}}}))
            before = {p: p.stat().st_mtime_ns for p in cdir.rglob("*") if p.is_file()}
            self.assertEqual(dc.mavros_plugins(cdir, "lab"), ["sys_status", "command"])
            s = dc.sensor_config(cdir, "lab")
            self.assertEqual((s["lidar_ips"], s["color_profile"]), (["192.168.1.189"], "640x480x15"))
            self.assertEqual({p: p.stat().st_mtime_ns for p in cdir.rglob("*") if p.is_file()}, before)
            self.assertIsNone(dc.mavros_plugins(cdir / "missing", "lab"))
        self.assertEqual(dc.lidar_network(s, {"192.168.1.89": "eth0"})[0], True)
        self.assertEqual(dc.lidar_network(s, {"192.168.0.227": "wlan0"})[0], False)
        self.assertIsInstance(dc.console_processes()["drivers"], dict)


# ==================================================================================== the stack
class _StillSource:
    """A camera that sees flat ground 1 m ahead-and-below and nothing else."""
    name = "test"

    def __init__(self):
        self.K = {"fx": 300.0, "fy": 300.0, "cx": 80.0, "cy": 60.0, "width": 160, "height": 120}
        self.n = 0

    def wait_newer(self, seq, timeout=1.0):
        time.sleep(0.05)
        from agentic_nav.camera import Frame
        self.n += 1
        return Frame(np.zeros((120, 160, 3), np.uint8), np.zeros((120, 160), np.float32), time.time(), self.n, self.K)

    def latest(self):
        return None

    def info(self):
        return {"source": self.name, "state": "ready", "fps": 20.0}


class StackLidarTests(unittest.TestCase):
    def test_lidar_rays_reach_the_map_only_with_a_verified_mount(self):
        from agentic_nav.fc_link import NullLink
        from agentic_nav.lidar import BagLidarSource
        from agentic_nav.stack import NavStack
        true_R = rpy_to_R(math.pi, 0, 0)
        cloud = ground_cloud(1.0, true_R)                            # LiDAR 1 m above flat ground, upside down
        post = np.array([[3.0, y, z] for y in np.linspace(-0.3, 0.3, 7) for z in np.linspace(-0.8, 0.8, 9)])
        cloud = np.vstack([cloud, (post @ true_R).astype(np.float32)])   # a post 3 m ahead, through the flight band
        for roll, integrated in ((180.0, True), (0.0, False)):
            cfg = load_config(overrides=["lidar.enabled=true", f"lidar.mount_roll_deg={roll}", "lidar.mount_xyz=[0,0,0]",
                                         "lidar.mount_pitch_deg=0", "lidar.mount_yaw_deg=0",
                                         "link.bench_pose_xyz=[0,0,1.0]", "link.bench_yaw_deg=0"])
            lid = BagLidarSource()
            with tempfile.TemporaryDirectory() as d:
                stack = NavStack(cfg, _StillSource(), NullLink(cfg.link.bench_pose_xyz, 0.0), run_root=d, lidar=lid).start()
                try:
                    for _ in range(12):
                        lid._publish(cloud, time.time(), "livox_frame", "header")
                        time.sleep(0.25)
                    pf = rows_by_name(stack.preflight())
                    snap = stack.map.snapshot(1.0)
                    ij = snap.world_to_cell([3.0, 0.0])
                    hit = bool(snap.occupied[ij[0], ij[1]])
                    self.assertEqual(hit, integrated, pf["LiDAR mount"]["value"])
                    self.assertEqual(pf["LiDAR mount"]["status"], "ok" if integrated else "fail")
                    near = snap.world_to_cell([1.0, 1.0])
                    self.assertFalse(snap.occupied[near[0], near[1]])  # the ground never becomes an obstacle
                    self.assertIsNotNone(stack.status()["lidar"])
                finally:
                    stack.stop()

    @unittest.skipUnless(REAL_MID360.is_file(), "the real MID-360 samples are missing")
    def test_the_lidars_imu_decides_on_real_clouds(self):
        """The wrong way up used to pass the ground check on real clouds: the map would have been mirrored."""
        from agentic_nav.fc_link import NullLink
        from agentic_nav.lidar import BagLidarSource
        from agentic_nav.stack import NavStack
        z = np.load(REAL_MID360)
        cloud = z["cloud3"]
        imu = z["imu"]
        for roll, want, note in ((-178.9, "ok", "integrating"), (0.0, "fail", "not integrated")):
            cfg = load_config(overrides=["lidar.enabled=true", f"lidar.mount_roll_deg={roll}", "lidar.mount_pitch_deg=-0.08",
                                         "lidar.mount_yaw_deg=90", "lidar.mount_xyz=[0,0,0]", "link.bench_pose_xyz=[0,0,0.93]",
                                         "link.bench_yaw_deg=0"])
            lid = BagLidarSource()
            lid.imu = ImuGravity()
            with tempfile.TemporaryDirectory() as d:
                stack = NavStack(cfg, _StillSource(), NullLink(cfg.link.bench_pose_xyz, 0.0), run_root=d, lidar=lid).start()
                try:
                    for _ in range(10):
                        for row in imu[:60]:
                            lid.imu.offer(row[:3], row[3:])
                        lid._publish(cloud, time.time(), "livox_frame", "header")
                        time.sleep(0.25)
                    pf = rows_by_name(stack.preflight())
                    self.assertEqual(pf["LiDAR mount"]["status"], want, pf["LiDAR mount"]["value"])
                    self.assertIn("IMU", pf["LiDAR mount"]["value"])
                    status = stack.status()["lidar"]
                    self.assertTrue(status["note"].startswith(note), status["note"])
                    self.assertEqual(status["ground"]["method"], "gravity")
                    self.assertLess(status["points"], 10000)            # the no-return shots are not counted
                finally:
                    stack.stop()


@unittest.skipUnless((REAL_BAG / "metadata.yaml").is_file(), "console recording test_1 not on this computer")
class RealRecordingTests(unittest.TestCase):
    def test_the_recording_plays_aligned_with_lidar_and_is_not_modified(self):
        from agentic_nav.console_bag import ConsoleBagPlayer
        from agentic_nav.lidar import BagLidarSource
        before = {p.name: p.stat().st_mtime_ns for p in REAL_BAG.iterdir()}
        lid = BagLidarSource()
        player = ConsoleBagPlayer(REAL_BAG, speed=2.0, lidar=lid)
        self.assertEqual(player.layout.depth_kind, "unaligned")
        src = player.frames.start()
        try:
            f = src.wait_newer(-1, 5.0)
            self.assertIsNotNone(f)
            self.assertEqual(f.depth.shape, f.color.shape[:2])
            self.assertGreater(float((f.depth > 0).mean()), 0.8)
            t_end = time.time() + 6
            while lid.n == 0 and time.time() < t_end:
                time.sleep(0.05)
            c = lid.latest()
            self.assertEqual((c.frame, len(c.xyz) > 15000), ("livox_frame", True))
            plane = best_ground_plane(c.xyz, [(0, 0, 1), (0, 0, -1)], inlier_m=0.04)
            _, roll = mount_tilt_from_up(plane.normal)
            self.assertGreater(abs(math.degrees(roll)), 170)            # upside down in that recording
            self.assertAlmostEqual(plane.height, 0.116, delta=0.02)
        finally:
            player.stop()
        self.assertEqual({p.name: p.stat().st_mtime_ns for p in REAL_BAG.iterdir()}, before)


if __name__ == "__main__":
    unittest.main()
