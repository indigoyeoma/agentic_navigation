"""MavrosLink against a fake MAVROS (ROS 2 Humble), isolated from the lab network:

    ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1 PYTHONPATH=/opt/ros/humble/lib/python3.10/site-packages:/opt/ros/humble/local/lib/python3.10/dist-packages \\
        venv/bin/python -m unittest tests.test_mavros_link

(scripts/run_tests.sh sets this up.) Checks pose conversion, shadow publishing and that live
publishing stays blocked unless every gate passes."""
import math
import os
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.qos import qos_profile_sensor_data
except ImportError:  # pragma: no cover
    rclpy = None
try:
    from mavros_msgs.msg import ExtendedState, State
except ImportError:  # pragma: no cover
    State = ExtendedState = None

from agentic_nav.fc_link import LIVE_ENV, MavrosLink  # noqa: E402

NS = "/hn_test/mavros"


@unittest.skipIf(rclpy is None, "ROS 2 (rclpy) not on PYTHONPATH")
class MavrosLinkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get("ROS_DOMAIN_ID") in (None, "", "0"):
            raise unittest.SkipTest("set ROS_DOMAIN_ID (not 0) so the test never talks to the drone's ROS graph")
        rclpy.init()
        cls.node = rclpy.create_node("fake_mavros")
        cls.pub = cls.node.create_publisher(PoseStamped, f"{NS}/local_position/pose", qos_profile_sensor_data)
        cls.got = []
        cls.node.create_subscription(PoseStamped, "/agentic_nav/setpoint_proposed", lambda m: cls.got.append(m), 10)
        cls.live_got = []
        cls.node.create_subscription(PoseStamped, f"{NS}/setpoint_position/local", lambda m: cls.live_got.append(m), 10)
        cls.pub_state = cls.node.create_publisher(State, f"{NS}/state", 10) if State is not None else None
        cls.pub_ext = (cls.node.create_publisher(ExtendedState, f"{NS}/extended_state", qos_profile_sensor_data)
                       if ExtendedState is not None else None)

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    def setUp(self):
        self.got.clear()                     # messages from an earlier test must not leak into this one
        self.live_got.clear()

    def spin(self, s):
        t_end = time.time() + s
        while time.time() < t_end:
            rclpy.spin_once(self.node, timeout_sec=0.02)

    def publish_pose(self, x, y, z, yaw):
        m = PoseStamped()
        m.header.frame_id = "map"
        m.pose.position.x, m.pose.position.y, m.pose.position.z = float(x), float(y), float(z)
        m.pose.orientation.w, m.pose.orientation.z = math.cos(yaw / 2), math.sin(yaw / 2)
        self.pub.publish(m)

    def test_pose_shadow_and_gates(self):
        link = MavrosLink(NS, mode="shadow").start()
        try:
            for _ in range(40):
                self.publish_pose(1.0, 2.0, 1.5, math.radians(30))
                self.spin(0.05)
                if link.latest_pose() is not None:
                    break
            p = link.latest_pose()
            self.assertIsNotNone(p, "no pose received from the fake MAVROS")
            self.assertTrue(abs(p.t[0] - 1.0) < 1e-6 and abs(p.t[2] - 1.5) < 1e-6)
            self.assertAlmostEqual(math.degrees(p.yaw), 30.0, places=4)
            ok, why = link.command_gate()
            self.assertFalse(ok)
            self.assertIn("shadow", why)
            from agentic_nav.planner import Setpoint
            import numpy as np
            sp = Setpoint(np.array([1.5, 2.0, 1.5]), 0.5, "FOLLOW")
            self.assertFalse(link.send_setpoint(sp.xyz, sp.yaw))
            for _ in range(20):
                link.publish_shadow(sp, np.array([[1.0, 2.0], [1.5, 2.0]]))
                self.spin(0.05)
                if self.got:
                    break
            self.assertTrue(self.got, "shadow proposal not received on /agentic_nav/setpoint_proposed")
            self.assertAlmostEqual(self.got[-1].pose.position.x, 1.5)
            self.assertFalse(self.live_got, "nothing may reach setpoint_position/local in shadow mode")
        finally:
            link.stop()

    def test_live_needs_every_gate(self):
        os.environ.pop(LIVE_ENV, None)
        link = MavrosLink(NS, mode="live", allow_live=True).start()
        try:
            ok, why = link.command_gate()
            self.assertFalse(ok)
            self.assertIn(LIVE_ENV, why)
        finally:
            link.stop()
        os.environ[LIVE_ENV] = "1"
        try:
            link = MavrosLink(NS, mode="live", allow_live=True).start()
            self.publish_pose(0, 0, 1.5, 0.0)
            self.spin(0.3)
            ok, why = link.command_gate()
            self.assertFalse(ok)                     # no /mavros/state (or not armed/GUIDED)
            self.assertFalse(link.send_setpoint([0, 0, 1.5], 0.0))
            self.spin(0.3)
            self.assertFalse(self.live_got)
        finally:
            link.stop()
            os.environ.pop(LIVE_ENV, None)

    def feed(self, seconds, pose_hz=30.0, mode="GUIDED", armed=True, connected=True, landed_state=2):
        """Fake MAVROS: poses at pose_hz, /mavros/state and extended_state (2 = in the air) at 5 Hz for `seconds`."""
        t_end, next_state, next_pose = time.time() + seconds, 0.0, 0.0
        while time.time() < t_end:
            now = time.time()
            if now >= next_pose:
                self.publish_pose(0.0, 0.0, 1.5, 0.0)
                next_pose = now + 1.0 / pose_hz
            if now >= next_state:
                st = State()
                st.connected, st.armed, st.mode = connected, armed, mode
                self.pub_state.publish(st)
                ex = ExtendedState()
                ex.landed_state = landed_state
                self.pub_ext.publish(ex)
                next_state = now + 0.2
            rclpy.spin_once(self.node, timeout_sec=0.005)

    @unittest.skipIf(State is None, "mavros_msgs not installed (sudo bash sudo_setup.sh)")
    def test_live_gate_follows_vehicle_state(self):
        """With every gate open a setpoint is published; the pilot's mode, arming and the pose rate close it."""
        os.environ[LIVE_ENV] = "1"
        link = MavrosLink(NS, mode="live", allow_live=True).start()
        try:
            self.feed(2.5)
            ok, why = link.command_gate()
            self.assertTrue(ok, why)
            self.live_got.clear()
            self.assertTrue(link.send_setpoint([1.0, 2.0, 1.5], math.radians(90)))
            self.spin(0.5)
            self.assertTrue(self.live_got, "live setpoint not received on setpoint_position/local")
            m = self.live_got[-1]
            self.assertAlmostEqual(m.pose.position.y, 2.0)
            self.assertAlmostEqual(2 * math.atan2(m.pose.orientation.z, m.pose.orientation.w), math.radians(90), places=5)
            self.feed(1.0, mode="LOITER")
            ok, why = link.command_gate()
            self.assertFalse(ok)
            self.assertIn("LOITER", why)
            self.feed(1.0, armed=False)
            self.assertIn("not armed", link.command_gate()[1])
            self.feed(1.0, landed_state=3)                       # a GUIDED take-off must not be cut short
            self.assertIn("taking off", link.command_gate()[1])
            self.feed(1.0, landed_state=1)
            self.assertIn("on the ground", link.command_gate()[1])
            self.feed(2.5, pose_hz=4.0)
            ok, why = link.command_gate()
            self.assertFalse(ok)
            self.assertIn("pose rate", why)
        finally:
            link.stop()
            os.environ.pop(LIVE_ENV, None)

    @unittest.skipIf(State is None, "mavros_msgs not installed (sudo bash sudo_setup.sh)")
    def test_shadow_gate_preview_and_no_live_publisher(self):
        """Shadow mode: the console's 'if it were live' preview works, but no live publisher exists at all."""
        link = MavrosLink(NS, mode="shadow").start()
        try:
            self.feed(2.5)
            self.assertFalse(link.command_gate()[0])
            ok, why = link.gate_preview()
            self.assertTrue(ok, why)
            self.assertIsNone(link.pub_live)
            topic = f"{NS}/setpoint_position/local"
            t_end = time.time() + 3.0                # let discovery forget nodes of earlier tests
            while self.node.count_publishers(topic) and time.time() < t_end:
                self.spin(0.1)
            self.assertEqual(self.node.count_publishers(topic), 0)
            st = link.state()
            self.assertTrue(st["connected"] and st["armed"] and st["mode"] == "GUIDED")
        finally:
            link.stop()


if __name__ == "__main__":
    unittest.main()
