"""The drone-console integration against real ROS 2 messages and graph, on an isolated ROS domain:

    bash scripts/sitl_mavros_env.sh venv/bin/python -m unittest -v tests.test_ros_drone_console

* console_bag's CDR decoders give what rclpy itself deserializes (Image, CompressedImage, CameraInfo,
  PointCloud2, PoseStamped, Imu)
* DroneConsoleMonitor reads publisher/subscriber counts from the graph (a stand-in MAVROS that does or does not
  subscribe to setpoint_position, a stand-in drive pad), and its own node publishes nothing
* RosLidarSource receives a Livox-layout cloud, keeps header stamps on the host clock and falls back to the
  arrival time for a sensor clock"""
import os
import sys
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import rclpy
    from rclpy.serialization import serialize_message
except ImportError:  # pragma: no cover
    rclpy = None

NS = "/hn_dc_test"


@unittest.skipIf(rclpy is None, "ROS 2 (rclpy) not on PYTHONPATH")
class RosDroneConsoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get("ROS_DOMAIN_ID") in (None, "", "0"):
            raise unittest.SkipTest("set ROS_DOMAIN_ID (not 0): this test publishes stand-in MAVROS topics")
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.try_shutdown()

    def test_decoders_match_rclpy(self):
        from geometry_msgs.msg import PoseStamped
        from sensor_msgs.msg import CameraInfo, CompressedImage, Image, Imu, PointCloud2, PointField

        from agentic_nav.console_bag import (decode_camera_info, decode_compressed, decode_image, decode_imu,
                                            decode_pointcloud2, decode_pose_stamped)
        img = Image()
        img.header.stamp.sec, img.header.stamp.nanosec, img.header.frame_id = 1793896463, 213301751, "realsense_color_optical_frame"
        img.height, img.width, img.encoding, img.step = 2, 3, "rgb8", 9
        img.data = bytes(range(18))
        d = decode_image(serialize_message(img))
        self.assertEqual((d["width"], d["height"], d["encoding"], d["step"], bytes(d["data"])), (3, 2, "rgb8", 9, bytes(range(18))))
        self.assertAlmostEqual(d["stamp"], 1793896463.213301751, places=6)
        ci = CameraInfo()
        ci.header.frame_id, ci.width, ci.height, ci.distortion_model = "o", 640, 480, "plumb_bob"
        ci.d = [0.1, -0.2, 0.0, 0.0, 0.01]
        ci.k = [603.79, 0.0, 330.25, 0.0, 603.17, 253.6, 0.0, 0.0, 1.0]
        c = decode_camera_info(serialize_message(ci))
        self.assertEqual((c["width"], c["height"], c["d"], c["k"]), (640, 480, list(ci.d), list(ci.k)))
        cm = CompressedImage()
        cm.format, cm.data = "rgb8; jpeg compressed bgr8", b"\xff\xd8abc"
        self.assertEqual(bytes(decode_compressed(serialize_message(cm))["data"]), b"\xff\xd8abc")
        pc = PointCloud2()
        pc.header.frame_id, pc.height, pc.width, pc.point_step, pc.row_step = "livox_frame", 1, 2, 26, 52
        pc.fields = [PointField(name=n, offset=o, datatype=t, count=1) for n, o, t in
                     (("x", 0, 7), ("y", 4, 7), ("z", 8, 7), ("intensity", 12, 7), ("tag", 16, 2), ("line", 17, 2), ("timestamp", 18, 8))]
        pc.data = bytes(range(52))
        p = decode_pointcloud2(serialize_message(pc))
        self.assertEqual([f[:3] for f in p["fields"]][:3], [("x", 0, 7), ("y", 4, 7), ("z", 8, 7)])
        self.assertEqual((p["point_step"], p["row_step"], bytes(p["data"])), (26, 52, bytes(range(52))))
        ps = PoseStamped()
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = 1.5, -2.0, 3.25
        ps.pose.orientation.z, ps.pose.orientation.w = 0.6, 0.8
        q = decode_pose_stamped(serialize_message(ps))
        self.assertEqual((q["xyz"], q["quat_xyzw"]), ((1.5, -2.0, 3.25), (0.0, 0.0, 0.6, 0.8)))
        imu = Imu()
        imu.linear_acceleration.y, imu.angular_velocity.z = -9.73, 0.01
        u = decode_imu(serialize_message(imu))
        self.assertEqual((u["accel"][1], u["gyro"][2]), (-9.73, 0.01))

    def test_monitor_reads_the_graph_and_publishes_nothing(self):
        from geometry_msgs.msg import PoseStamped, Twist
        from mavros_msgs.msg import State

        from agentic_nav import drone_console as dc
        fake = rclpy.create_node("stand_in_mavros")
        fake.create_publisher(State, f"{NS}/state", 1)
        fake.create_publisher(PoseStamped, f"{NS}/local_position/pose", 1)
        pad = fake.create_publisher(Twist, f"{NS}/setpoint_velocity/cmd_vel_unstamped", 1)  # noqa: F841
        mon = dc.DroneConsoleMonitor(NS, period_s=30.0).start()
        try:
            facts = {"kind": "lab", "present": True, "console_dir": "/x", "mavros_plugins": ["sys_status"], "sensors": {},
                     "fcus": [], "processes": {"drivers": {}}, "lidar_network": (None, ""), "rmem_max": None}
            mon.facts = facts
            g = {}
            for _ in range(40):                                   # discovery takes a moment
                g = mon.poll_graph()
                if g["publishers"]["state"] and g["publishers"]["velocity_setpoint"]:
                    break
                time.sleep(0.1)
            mon.graph = g
            rows = {r["name"]: r for r in mon.rows(link_kind="mavros", link_mode="shadow")}
            self.assertEqual(rows["MAVROS"]["status"], "ok")
            self.assertIn("not the console's", rows["MAVROS"]["value"])
            self.assertIn("reach nobody", rows["Live setpoint path"]["value"])
            self.assertIn("/stand_in_mavros", rows["Console drive pad"]["value"])
            fake.create_subscription(PoseStamped, f"{NS}/setpoint_position/local", lambda m: None, 1)
            for _ in range(40):
                g = mon.poll_graph()
                if g["subscribers"]["position_setpoint"]:
                    break
                time.sleep(0.1)
            mon.graph = g
            rows = {r["name"]: r for r in mon.rows(link_kind="mavros", link_mode="live")}
            self.assertEqual(rows["Live setpoint path"]["status"], "ok")
            pubs = mon.node.get_publisher_names_and_types_by_node(mon.node.get_name(), mon.node.get_namespace())
            self.assertEqual([n for n, _ in pubs if n not in ("/parameter_events", "/rosout")], [])
        finally:
            mon.stop()
            fake.destroy_node()

    def test_lidar_source_keeps_host_stamps_and_detects_a_sensor_clock(self):
        from sensor_msgs.msg import PointCloud2, PointField

        from agentic_nav.lidar import RosLidarSource
        src = RosLidarSource(f"{NS}/livox/lidar").start()
        pubn = rclpy.create_node("stand_in_livox")
        pub = pubn.create_publisher(PointCloud2, f"{NS}/livox/lidar", 5)
        try:
            xyz = np.array([[1.0, 2.0, -0.5], [3.0, -1.0, 0.25]], np.float32)
            rec = np.zeros(2, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("i", "<f4"), ("tag", "u1"), ("line", "u1"), ("t", "<f8")])
            rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]

            def send(stamp):
                m = PointCloud2()
                m.header.frame_id, m.height, m.width, m.point_step, m.row_step = "livox_frame", 1, 2, 26, 52
                m.header.stamp.sec, m.header.stamp.nanosec = int(stamp), int((stamp % 1) * 1e9)
                m.fields = [PointField(name=n, offset=o, datatype=t, count=1) for n, o, t in
                            (("x", 0, 7), ("y", 4, 7), ("z", 8, 7), ("intensity", 12, 7), ("tag", 16, 2), ("line", 17, 2), ("timestamp", 18, 8))]
                m.data = rec.tobytes()
                pub.publish(m)

            for stamp, clock in ((None, "header"), (12.0, "arrival")):      # 12 s: a sensor that booted 12 s ago
                n0 = src.n
                for _ in range(60):
                    send(time.time() - 0.1 if stamp is None else stamp)
                    rclpy.spin_once(pubn, timeout_sec=0.05)
                    if src.n > n0:
                        break
                c = src.latest()
                self.assertGreater(src.n, n0)
                np.testing.assert_allclose(c.xyz, xyz)
                self.assertEqual((c.frame, c.clock), ("livox_frame", clock))
                self.assertLess(abs(c.stamp - time.time()), 1.0)
        finally:
            src.stop()
            pubn.destroy_node()

    def test_lidar_source_reads_the_livox_imu(self):
        from sensor_msgs.msg import Imu

        from agentic_nav.lidar import RosLidarSource
        src = RosLidarSource(f"{NS}/livox_imu_test/lidar", imu_topic=f"{NS}/livox/imu").start()
        pubn = rclpy.create_node("stand_in_livox_imu")
        pub = pubn.create_publisher(Imu, f"{NS}/livox/imu", 50)
        try:
            self.assertEqual(src.gravity(), (None, "none"))
            m = Imu()
            m.header.frame_id = "livox_frame"
            m.linear_acceleration.z = -1.0                  # upside down, in g, as the MID-360 reports it
            t_end = time.time() + 8.0
            state = "none"
            while time.time() < t_end and state != "steady":
                pub.publish(m)
                rclpy.spin_once(pubn, timeout_sec=0.004)
                up, state = src.gravity()
            self.assertEqual(state, "steady")
            np.testing.assert_allclose(up, [0.0, 0.0, -1.0], atol=1e-6)
            self.assertEqual(src.info()["imu"]["state"], "steady")
        finally:
            src.stop()
            pubn.destroy_node()


if __name__ == "__main__":
    unittest.main()
