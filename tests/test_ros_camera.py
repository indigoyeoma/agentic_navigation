"""RosCameraSource against a fake realsense2_camera node on an isolated ROS domain:

    bash scripts/sitl_mavros_env.sh venv/bin/python -m unittest -v tests.test_ros_camera

Checks colour conversion (bgr8 -> RGB), depth units (16UC1 mm -> m), stamp pairing, downscaling with
scaled intrinsics, and that the source's node has no data publishers."""
import contextlib
import io
import os
import struct
import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import rclpy
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image
except ImportError:  # pragma: no cover
    rclpy = None
import cv2  # noqa: E402

from agentic_nav.camera import ClockWatch, RosCameraSource, StampGuard  # noqa: E402

NS = "/hn_cam_test/realsense"
W, H = 1280, 720
K = (910.0, 0.0, 640.5, 0.0, 908.0, 360.25, 0.0, 0.0, 1.0)


@unittest.skipIf(rclpy is None, "ROS 2 (rclpy) not on PYTHONPATH")
class RosCameraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get("ROS_DOMAIN_ID") in (None, "", "0"):
            raise unittest.SkipTest("set ROS_DOMAIN_ID (not 0): this test publishes camera topics")
        rclpy.init()
        cls.node = rclpy.create_node("fake_realsense")
        cls.pc = cls.node.create_publisher(Image, f"{NS}/color/image_raw", 5)
        cls.pd = cls.node.create_publisher(Image, f"{NS}/aligned_depth_to_color/image_raw", 5)
        cls.pi = cls.node.create_publisher(CameraInfo, f"{NS}/color/camera_info", 5)
        cls.pcc = cls.node.create_publisher(CompressedImage, f"{NS}/color/image_raw/compressed", 5)
        cls.pdc = cls.node.create_publisher(CompressedImage, f"{NS}/aligned_depth_to_color/image_raw/compressedDepth", 5)
        bgr = np.zeros((H, W, 3), np.uint8)
        bgr[:, :, 0] = 200                                    # blue channel: RGB must come out (0, 0, 200)... below
        bgr[:H // 2, :, 2] = 90                               # red in the top half
        cls.bgr = bgr
        depth = np.full((H, W), 2500, np.uint16)              # 2.5 m
        depth[:, : W // 4] = 0                                # invalid strip on the left
        cls.depth = depth
        cls.jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        # image_transport compressedDepth: 12-byte ConfigHeader (format enum + 2 floats), then a 16-bit PNG
        cls.png = struct.pack("<iff", 0, 0.0, 0.0) + cv2.imencode(".png", depth)[1].tobytes()
        cls.stop = threading.Event()
        cls.th = threading.Thread(target=cls._publish_loop, daemon=True)
        cls.th.start()

    @classmethod
    def _publish_loop(cls):
        while not cls.stop.is_set():
            now = time.time()
            stamp = rclpy.time.Time(seconds=now).to_msg()
            c = Image(height=H, width=W, encoding="bgr8", step=W * 3, data=cls.bgr.tobytes())
            d = Image(height=H, width=W, encoding="16UC1", step=W * 2, data=cls.depth.tobytes())
            i = CameraInfo(height=H, width=W, k=list(K))
            cc = CompressedImage(format="bgr8; jpeg compressed bgr8", data=cls.jpg)
            dc = CompressedImage(format="16UC1; compressedDepth png", data=cls.png)
            for m in (c, d, i, cc, dc):
                m.header.stamp = stamp
                m.header.frame_id = "camera_color_optical_frame"
            cls.pi.publish(i)
            cls.pd.publish(d)                                 # depth before colour: pairing must not care
            cls.pc.publish(c)
            cls.pdc.publish(dc)
            cls.pcc.publish(cc)
            time.sleep(1 / 15)

    @classmethod
    def tearDownClass(cls):
        cls.stop.set()
        cls.th.join(timeout=2)
        cls.node.destroy_node()
        rclpy.shutdown()

    def check(self, transport, tol):
        src = RosCameraSource(f"{NS}/color/image_raw", f"{NS}/aligned_depth_to_color/image_raw",
                              f"{NS}/color/camera_info", width=640, transport=transport).start(timeout=15)
        try:
            time.sleep(3.0)
            f = src.latest()
            self.assertEqual(f.color.shape, (360, 640, 3))                     # 1280x720 scaled to 640 wide
            self.assertEqual(f.depth.shape, (360, 640))
            np.testing.assert_allclose(f.color[10, 400], [90, 0, 200], atol=tol)    # RGB from bgr8, top half
            np.testing.assert_allclose(f.color[300, 400], [0, 0, 200], atol=tol)
            self.assertAlmostEqual(float(f.depth[200, 400]), 2.5, places=5)
            self.assertEqual(float(f.depth[200, 50]), 0.0)                      # invalid stays invalid
            self.assertAlmostEqual(src.K["fx"], 455.0)
            self.assertAlmostEqual(src.K["cx"], (640.5 + 0.5) * 0.5 - 0.5)
            self.assertLess(abs(f.stamp - time.time()), 1.0, "stamps are the driver's capture time (host clock)")
            self.assertGreater(src.measured_fps, 10.0, src.info())
            self.assertGreater(src.counts["paired"], 20)
            # subscriber-only: no data topics; rclpy's own /parameter_events channel cannot be turned off in
            # Humble (silent here: no parameter ever changes)
            pubs = [t for t, _ in src.node.get_publisher_names_and_types_by_node("agentic_nav_camera", "/")]
            self.assertEqual([t for t in pubs if t != "/parameter_events"], [], pubs)
        finally:
            src.stop()

    def test_raw_topics(self):
        self.check("raw", 0)

    def test_compressed_topics(self):
        self.check("compressed", 4)                                           # JPEG colour, lossless PNG depth

    def test_missing_topics_fail_clearly(self):
        with self.assertRaises(RuntimeError) as cm:
            RosCameraSource("/nobody/color", "/nobody/depth", "/nobody/info").start(timeout=2)
        self.assertIn("no RGB-D frames", str(cm.exception))
        self.assertIn("nothing under /nobody/ has a publisher", str(cm.exception))


class StampGuardTests(unittest.TestCase):
    """No ROS needed: the capture-time rule for driver stamps after system clock steps."""

    def test_good_stamps_are_kept(self):
        g = StampGuard()
        for k in range(100):
            arrival = 1000.0 + k / 15
            self.assertEqual(g.capture_time(arrival - 0.106, arrival), arrival - 0.106)
        self.assertEqual(g.replaced, 0)
        self.assertAlmostEqual(g.typical_s(), 0.106, places=6)

    def test_stamps_after_a_clock_step_are_replaced(self):
        g = StampGuard()
        t = 1000.0
        for _ in range(60):                                   # steady 106 ms
            t += 1 / 15
            g.capture_time(t - 0.106, t)
        for step in (-0.6, -0.3, +0.4, +2.0):                 # the clock stepped: driver stamps ahead/behind
            t += 1 / 15
            got = g.capture_time(t - 0.106 - step, t, clock_stepped=True)   # step < 0: stamp in the future
            self.assertAlmostEqual(got, t - 0.106, places=6, msg=f"step {step}")
            self.assertTrue(g.replacing)
            self.assertAlmostEqual(g.offset_s, -step, places=6)
        t += 1 / 15
        self.assertEqual(g.capture_time(t - 0.11, t), t - 0.11)     # converged again: the driver's stamp is used
        self.assertFalse(g.replacing)
        self.assertEqual(g.replaced, 4)

    def test_late_delivery_keeps_the_driver_stamp(self):
        g = StampGuard()
        t = 1000.0
        for _ in range(60):
            t += 1 / 15
            g.capture_time(t - 0.106, t)
        t += 1 / 15
        self.assertEqual(g.capture_time(t - 0.35, t), t - 0.35)    # this process was busy: no clock step seen
        self.assertEqual((g.late, g.replaced), (1, 0))
        t += 1 / 15
        self.assertAlmostEqual(g.capture_time(t + 0.5, t), t - 0.106)     # a stamp in the future: always replaced
        self.assertEqual(g.replaced, 1)

    def test_future_stamp_from_the_start(self):
        g = StampGuard()
        self.assertAlmostEqual(g.capture_time(1000.4, 1000.0), 1000.0 - g.nominal)   # never a stamp in the future

    def test_clock_watch(self):
        w = ClockWatch()
        self.assertIsNone(w.check())
        self.assertFalse(w.stepped_within(300))
        w._off -= 0.5                                         # as if time.time() had jumped forward by 0.5 s
        self.assertAlmostEqual(w.check(), 0.5, places=2)
        self.assertEqual(len(w.steps), 1)
        self.assertTrue(w.stepped_within(300))
        self.assertIsNone(w.check())


HNS = "/hn_cam_health/realsense"


@unittest.skipIf(rclpy is None, "ROS 2 (rclpy) not on PYTHONPATH")
class RosCameraHealthTests(unittest.TestCase):
    """A fake RealSense that can pause, lose its colour publisher (the console's RealSense did, outdoors on
    2026-11-12, when its RGB USB stream stalled) and stamp frames in the future (after a system clock step)."""

    @classmethod
    def setUpClass(cls):
        if os.environ.get("ROS_DOMAIN_ID") in (None, "", "0"):
            raise unittest.SkipTest("set ROS_DOMAIN_ID (not 0): this test publishes camera topics")
        if not rclpy.ok():
            rclpy.init()
        cls.node = rclpy.create_node("fake_realsense_health")
        cls.lock = threading.Lock()
        cls.ctl = {"publish": True, "offset": 0.0}
        cls.pcc = cls._color_pub()
        cls.pdc = cls.node.create_publisher(CompressedImage, f"{HNS}/aligned_depth_to_color/image_raw/compressedDepth", 5)
        cls.pi = cls.node.create_publisher(CameraInfo, f"{HNS}/color/camera_info", 5)
        bgr = np.full((480, 640, 3), 120, np.uint8)
        cls.jpg = cv2.imencode(".jpg", bgr)[1].tobytes()
        cls.png = struct.pack("<iff", 0, 0.0, 0.0) + cv2.imencode(".png", np.full((480, 640), 1500, np.uint16))[1].tobytes()
        cls.stop = threading.Event()
        cls.th = threading.Thread(target=cls._loop, daemon=True)
        cls.th.start()

    @classmethod
    def _color_pub(cls):
        return cls.node.create_publisher(CompressedImage, f"{HNS}/color/image_raw/compressed", 5)

    @classmethod
    def _loop(cls):
        while not cls.stop.is_set():
            with cls.lock:
                if cls.ctl["publish"]:
                    stamp = rclpy.time.Time(seconds=time.time() - 0.1 - cls.ctl["offset"]).to_msg()
                    i = CameraInfo(height=480, width=640, k=[600.0, 0.0, 319.5, 0.0, 600.0, 239.5, 0.0, 0.0, 1.0])
                    cc = CompressedImage(format="bgr8; jpeg compressed bgr8", data=cls.jpg)
                    dc = CompressedImage(format="16UC1; compressedDepth png", data=cls.png)
                    for m in (i, cc, dc):
                        m.header.stamp = stamp
                    cls.pi.publish(i)
                    cls.pdc.publish(dc)
                    if cls.pcc is not None:
                        cls.pcc.publish(cc)
            time.sleep(1 / 15)

    @classmethod
    def tearDownClass(cls):
        cls.stop.set()
        cls.th.join(timeout=2)
        cls.node.destroy_node()
        rclpy.shutdown()

    def setUp(self):
        with self.lock:
            self.ctl.update(publish=True, offset=0.0)
            if self.pcc is None:
                type(self).pcc = self._color_pub()

    def source(self, **kw):
        return RosCameraSource(f"{HNS}/color/image_raw", f"{HNS}/aligned_depth_to_color/image_raw",
                               f"{HNS}/color/camera_info", stall_s=1.0, **kw)

    def wait_for(self, cond, timeout, msg=""):
        t_end = time.time() + timeout
        while time.time() < t_end:
            if cond():
                return
            time.sleep(0.1)
        self.fail(msg)

    def test_stall_and_recovery(self):
        out = io.StringIO()
        src = self.source().start(timeout=10)
        try:
            with contextlib.redirect_stdout(out):
                self.wait_for(lambda: src.measured_fps > 5, 5, "fps")
                with self.lock:
                    self.ctl["publish"] = False                       # the topics stay, the frames stop
                self.wait_for(lambda: src.state == "stalled" and src.error, 5, f"no stall: {src.info()}")
                info = src.info()
                self.assertEqual(info["fps"], 0.0)
                self.assertIn("no frames for", info["error"])
                self.assertIn("have publishers but no frames arrive", info["error"])
                self.assertIn("Stop sensors, then Start sensors", info["error"])
                time.sleep(2.0)
                with self.lock:
                    self.ctl["publish"] = True
                self.wait_for(lambda: src.state == "ready", 5, f"no recovery: {src.info()}")
                self.wait_for(lambda: src.measured_fps > 5, 5, f"fps after the stall: {src.info()}")
            info = src.info()
            self.assertIsNone(info["error"])
            self.assertEqual(info["stalls"], 1)
            self.assertGreater(info["longest_stall_s"], 2.5)
            log = out.getvalue()
            self.assertIn("camera: no frames for", log)
            self.assertIn("camera: frames again after", log)
        finally:
            src.stop()

    def test_colour_publisher_gone(self):
        src = self.source().start(timeout=10)
        try:
            with self.lock:
                self.node.destroy_publisher(self.pcc)                  # what realsense2_camera did outdoors
                type(self).pcc = None
            self.wait_for(lambda: src.state == "stalled" and "colour stream has stopped" in (src.error or ""), 8,
                          f"diagnosis: {src.info()}")
            self.assertIn("aligned depth still has one", src.error)
            with self.lock:
                type(self).pcc = self._color_pub()
            self.wait_for(lambda: src.state == "ready", 8, f"no recovery: {src.info()}")
        finally:
            src.stop()

    def test_start_waits_and_reports_then_succeeds(self):
        with self.lock:
            self.ctl["publish"] = False
        out = io.StringIO()
        threading.Timer(6.0, lambda: self.ctl.update(publish=True)).start()
        with contextlib.redirect_stdout(out):
            src = self.source().start(timeout=15, progress_s=2.0)
        try:
            self.assertIsNotNone(src.latest())
            self.assertIn("camera: waiting for frames (2 s of 15 s)", out.getvalue())
            self.assertIn("have publishers but no frames arrive", out.getvalue())
        finally:
            src.stop()

    def test_start_fails_with_the_diagnosis(self):
        with self.lock:
            self.ctl["publish"] = False
        with self.assertRaises(RuntimeError) as cm:
            self.source().start(timeout=4)
        msg = str(cm.exception)
        self.assertIn("no RGB-D frames", msg)
        self.assertIn("have publishers but no frames arrive", msg)

    def test_future_stamps_are_replaced(self):
        src = self.source().start(timeout=10)
        try:
            time.sleep(1.5)
            self.assertEqual(src.guard.replaced, 0, src.info())        # normal stamps are the driver's
            with self.lock:
                self.ctl["offset"] = -0.5                              # stamps 0.4 s in the future of arrival
            time.sleep(1.5)
            f = src.latest()
            self.assertGreater(src.guard.replaced, 5, src.info())
            self.assertLessEqual(f.stamp, time.time(), "a frame stamped in the future")
            self.assertLess(time.time() - f.stamp, 0.6)
            self.assertTrue(src.info()["stamps"]["replacing"])
        finally:
            src.stop()


if __name__ == "__main__":
    unittest.main()
