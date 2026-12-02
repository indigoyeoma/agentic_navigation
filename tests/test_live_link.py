"""Live commanding through MAVROS (agentic_nav/fc_link.py, MavrosLink), against a fake MAVROS on an isolated domain:

    ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1 PYTHONPATH=/opt/ros/humble/... venv/bin/python -m unittest tests.test_live_link
    (scripts/run_tests.sh sets this up)

The fake MAVROS subscribes to the position setpoint topic, the velocity one, both or neither (the lab console's
MAVROS loads only setpoint_velocity), publishes the vehicle state and a 30 Hz pose, and serves
set_message_interval. Checked: which interface the link picks, the velocity it sends for a position setpoint (frame,
caps, yaw-rate sign, the coast guard's limits), the commanding switch, the zero velocity when commanding stops
(switched off, gate closed, control loop silent, no setpoint, stack stopped) but not when another node takes over,
another node's setpoints closing the gate, the stream-rate request (both modes), the shadow preview of what live
would send, and that shadow mode has no publisher under MAVROS.
"""
import math
import os
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import rclpy
    from geometry_msgs.msg import PoseStamped, Twist
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import qos_profile_sensor_data
    from mavros_msgs.msg import ExtendedState, State
    from mavros_msgs.srv import MessageInterval
except ImportError:  # pragma: no cover
    rclpy = None

from agentic_nav.config import LinkCfg  # noqa: E402
from agentic_nav.fc_link import LIVE_ENV, MavrosLink  # noqa: E402

NS = "/live_test/mavros"


@unittest.skipIf(rclpy is None, "ROS 2 (rclpy, mavros_msgs) not on PYTHONPATH")
class LiveLinkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get("ROS_DOMAIN_ID") in (None, "", "0"):
            raise unittest.SkipTest("set ROS_DOMAIN_ID (not 0) so the test never talks to the drone's ROS graph")
        cls.own_context = not rclpy.ok()
        if cls.own_context:
            rclpy.init()
        os.environ[LIVE_ENV] = "1"
        cls.node = rclpy.create_node("fake_mavros_live")
        n = cls.node
        cls.pub_pose = n.create_publisher(PoseStamped, f"{NS}/local_position/pose", qos_profile_sensor_data)
        cls.pub_state = n.create_publisher(State, f"{NS}/state", 10)
        cls.pub_ext = n.create_publisher(ExtendedState, f"{NS}/extended_state", qos_profile_sensor_data)
        cls.pub_pad = n.create_publisher(Twist, f"{NS}/setpoint_velocity/cmd_vel_unstamped", 10)   # the drive pad
        cls.twists, cls.poses_got, cls.requests = [], [], []
        cls.subs = {}
        cls.srv = n.create_service(MessageInterval, f"{NS}/set_message_interval", cls._on_interval)
        cls.state = {"connected": True, "armed": True, "mode": "GUIDED", "landed_state": 2}
        cls.pose = [0.0, 0.0, 1.5, 0.0]
        cls.vel = [0.0, 0.0]                  # the fake vehicle moves at this ENU velocity (m/s)
        cls.ex = SingleThreadedExecutor()
        cls.ex.add_node(n)
        cls.stop_ev = threading.Event()
        cls.th = threading.Thread(target=cls._run, daemon=True)
        cls.th.start()

    @classmethod
    def _on_interval(cls, req, res):
        cls.requests.append((int(req.message_id), float(req.message_rate)))
        res.success = True
        return res

    @classmethod
    def _run(cls):
        t_next = 0.0
        while not cls.stop_ev.is_set():
            cls.ex.spin_once(timeout_sec=0.005)
            now = time.time()
            if now >= t_next:                                # pose at 30 Hz, state at 10 Hz
                t_next = now + 1 / 30
                cls.pose[0] += cls.vel[0] / 30
                cls.pose[1] += cls.vel[1] / 30
                m = PoseStamped()
                m.header.frame_id = "map"
                x, y, z, yaw = cls.pose
                m.pose.position.x, m.pose.position.y, m.pose.position.z = x, y, z
                m.pose.orientation.w, m.pose.orientation.z = math.cos(yaw / 2), math.sin(yaw / 2)
                cls.pub_pose.publish(m)
                s = State()
                s.connected, s.armed, s.mode = cls.state["connected"], cls.state["armed"], cls.state["mode"]
                cls.pub_state.publish(s)
                if cls.state["landed_state"] is not None:
                    e = ExtendedState()
                    e.landed_state = cls.state["landed_state"]
                    cls.pub_ext.publish(e)

    @classmethod
    def tearDownClass(cls):
        cls.stop_ev.set()
        cls.th.join(timeout=2)
        cls.node.destroy_node()
        os.environ.pop(LIVE_ENV, None)
        if cls.own_context and rclpy.ok():
            rclpy.shutdown()                 # the next test module initialises its own context

    # ---- helpers -------------------------------------------------------------------------------
    def setUp(self):
        self.twists.clear()
        self.poses_got.clear()
        self.requests.clear()
        self.state.update(connected=True, armed=True, mode="GUIDED", landed_state=2)
        self.pose[:] = [0.0, 0.0, 1.5, 0.0]
        self.vel[:] = [0.0, 0.0]
        self.links = []

    def tearDown(self):
        for link in self.links:
            link.stop()
        for name in list(self.subs):
            self.node.destroy_subscription(self.subs.pop(name))
        time.sleep(0.3)

    def mavros_loads(self, position=False, velocity=False):
        """The fake MAVROS subscribes to the setpoint topics its plugins would."""
        if position:
            self.subs["pos"] = self.node.create_subscription(PoseStamped, f"{NS}/setpoint_position/local",
                                                             lambda m: self.poses_got.append(m), 10)
        if velocity:
            self.subs["vel"] = self.node.create_subscription(
                Twist, f"{NS}/setpoint_velocity/cmd_vel_unstamped",
                lambda m: self.twists.append((time.time(), m.linear.x, m.linear.y, m.linear.z, m.angular.z)), 10)

    def link(self, mode="live", commanding=True, **cfg):
        lc = LinkCfg(**cfg)
        link = MavrosLink(NS, mode=mode, allow_live=(mode == "live"), lcfg=lc, commanding=commanding).start()
        self.links.append(link)
        return link

    def wait(self, cond, timeout=4.0):
        t_end = time.time() + timeout
        while time.time() < t_end:
            if cond():
                return True
            time.sleep(0.02)
        return False

    def ready(self, link):
        self.assertTrue(self.wait(lambda: link.poses.rate_hz() >= 10 and link.latest_pose() is not None, 5),
                        f"pose rate {link.poses.rate_hz()}")

    # ---- tests ---------------------------------------------------------------------------------
    def test_velocity_interface_when_only_velocity_is_subscribed(self):
        self.mavros_loads(velocity=True)
        link = self.link()
        self.ready(link)
        self.assertTrue(self.wait(lambda: link.send_setpoint((2.0, 0.0, 1.5), 0.0), 4), link.last_gate)
        self.assertEqual(link.interface, "velocity")
        self.assertTrue(self.wait(lambda: len(self.twists) >= 1))
        _t, vx, vy, vz, wz = self.twists[-1]
        self.assertAlmostEqual(vx, 1.5, places=6)                       # 2 m ahead * 1/s, capped at 1.5 m/s
        self.assertAlmostEqual(vy, 0.0, places=6)
        self.assertAlmostEqual(vz, 0.0, places=6)
        self.assertAlmostEqual(wz, 0.0, places=6)
        # a target to the north-west, higher, facing north: ENU world velocity, climb capped, CCW yaw rate positive
        self.twists.clear()
        self.assertTrue(link.send_setpoint((-0.3, 0.4, 2.5), math.pi / 2))
        self.assertTrue(self.wait(lambda: len(self.twists) >= 1))
        _t, vx, vy, vz, wz = self.twists[-1]
        self.assertAlmostEqual(vx, -0.3, places=3)
        self.assertAlmostEqual(vy, 0.4, places=3)
        self.assertAlmostEqual(vz, 0.5, places=6)                       # 1 m up, capped at 0.5 m/s
        self.assertAlmostEqual(wz, math.radians(45), places=6)          # 90 deg left, capped at 45 deg/s
        self.assertEqual(link.info()["command"]["interface"], "velocity")

    def test_position_is_preferred_and_none_closes_the_gate(self):
        link = self.link()
        self.ready(link)
        ok, why = link._vehicle_gate()
        self.assertFalse(ok)
        self.assertIn("loads neither setpoint_position nor setpoint_velocity", why)
        self.mavros_loads(position=True, velocity=True)
        link._iface = (0.0, None, "")                                   # re-read the graph now
        self.assertTrue(self.wait(lambda: link.send_setpoint((1.0, 0.5, 1.5), 0.3), 4), link.last_gate)
        self.assertEqual(link.interface, "position")
        self.assertTrue(self.wait(lambda: len(self.poses_got) >= 1))
        p = self.poses_got[-1].pose
        self.assertAlmostEqual(p.position.x, 1.0)
        self.assertAlmostEqual(p.position.y, 0.5)
        self.assertAlmostEqual(2 * math.atan2(p.orientation.z, p.orientation.w), 0.3, places=6)
        self.assertEqual(self.twists, [])                               # nothing on the velocity topic

    def test_forced_interface(self):
        self.mavros_loads(position=True, velocity=True)
        link = self.link(setpoint_interface="velocity")
        self.ready(link)
        self.assertTrue(self.wait(lambda: link.send_setpoint((0.5, 0.0, 1.5), 0.0), 4), link.last_gate)
        self.assertEqual(link.interface, "velocity")
        only_pos = self.link(setpoint_interface="position")
        self.ready(only_pos)
        self.node.destroy_subscription(self.subs.pop("pos"))
        only_pos._iface = (0.0, None, "")
        time.sleep(0.5)
        ok, why = only_pos._vehicle_gate()
        self.assertFalse(ok)
        self.assertIn("setpoint_position", why)

    def test_commanding_switch_and_the_brake(self):
        self.mavros_loads(velocity=True)
        link = self.link(commanding=False)
        self.ready(link)
        ok = link.send_setpoint((2.0, 0.0, 1.5), 0.0)
        self.assertFalse(ok)
        self.assertIn("commanding is switched off", link.last_gate[1])
        self.assertTrue(link.gate_preview()[0] or "loads neither" in link.gate_preview()[1])
        time.sleep(0.3)
        self.assertEqual(self.twists, [])                               # off: nothing published
        self.assertTrue(link.set_commanding(True))
        self.assertTrue(self.wait(lambda: link.send_setpoint((2.0, 0.0, 1.5), 0.0), 4), link.last_gate)
        self.assertTrue(self.wait(lambda: any(abs(t[1]) > 1 for t in self.twists)))
        n = len(self.twists)
        link.set_commanding(False)                                      # switched off while moving
        self.assertTrue(self.wait(lambda: len(self.twists) >= n + 3, 1.5))
        zeros = [t for t in self.twists[n:] if t[1:] == (0.0, 0.0, 0.0, 0.0)]
        self.assertGreaterEqual(len(zeros), 3)                          # a 0.3 s burst of zero velocity
        self.assertLess(zeros[-1][0] - zeros[0][0], 0.45)

    def test_gate_closing_brakes_and_stop_brakes(self):
        self.mavros_loads(velocity=True)
        link = self.link()
        self.ready(link)
        self.assertTrue(self.wait(lambda: link.send_setpoint((1.0, 1.0, 1.5), 0.0), 4), link.last_gate)
        self.state["mode"] = "LOITER"                                   # the pilot's switch
        self.assertTrue(self.wait(lambda: not link.send_setpoint((1.0, 1.0, 1.5), 0.0), 2))
        self.assertIn("LOITER", link.last_gate[1])
        self.assertTrue(self.wait(lambda: any(t[1:] == (0.0, 0.0, 0.0, 0.0) for t in self.twists), 1))
        self.state["mode"] = "GUIDED"
        self.twists.clear()
        self.assertTrue(self.wait(lambda: link.send_setpoint((1.0, 1.0, 1.5), 0.0), 4), link.last_gate)
        link.stop()                                                     # the stack stops while commanding
        self.links.remove(link)
        self.assertTrue(self.wait(lambda: sum(t[1:] == (0.0, 0.0, 0.0, 0.0) for t in self.twists) >= 3, 1.5))

    # ---- audit 17 November ----------------------------------------------------------------------------------
    def test_an_echo_on_the_position_topic_does_not_change_the_interface(self):
        # any subscriber used to count as MAVROS: `ros2 topic echo .../setpoint_position/local` switched a velocity
        # link to positions nobody reads, and the brake (velocity only) then sent nothing
        self.mavros_loads(velocity=True)
        link = self.link()
        self.ready(link)
        self.assertTrue(self.wait(lambda: link.send_setpoint((1.0, 0.0, 1.5), 0.0), 4), link.last_gate)
        self.assertEqual(link.interface, "velocity")
        echo = rclpy.create_node(f"_ros2cli_{os.getpid()}")              # the name `ros2 topic echo` gives itself
        sub = echo.create_subscription(PoseStamped, f"{NS}/setpoint_position/local", lambda m: None, 10)
        try:
            time.sleep(1.0)
            link._iface = (0.0, None, "")                                # re-read the graph now
            self.assertTrue(link.send_setpoint((1.0, 0.0, 1.5), 0.0), link.last_gate)
            self.assertEqual(link.interface, "velocity")
            self.assertEqual(self.poses_got, [])
        finally:
            echo.destroy_subscription(sub)
            echo.destroy_node()

    def test_an_interface_change_while_commanding_brakes_the_old_one_and_stops(self):
        self.mavros_loads(velocity=True)
        link = self.link()
        self.ready(link)
        self.assertTrue(self.wait(lambda: link.send_setpoint((2.0, 0.0, 1.5), 0.0), 4), link.last_gate)
        self.assertTrue(self.wait(lambda: any(abs(t[1]) > 1 for t in self.twists)))
        n = len(self.twists)
        self.mavros_loads(position=True)                                 # something new now takes positions
        time.sleep(0.8)
        link._iface = (0.0, None, "")
        self.assertFalse(link.send_setpoint((2.0, 0.0, 1.5), 0.0))
        self.assertIn("interface changed", link.last_gate[1])
        self.assertTrue(self.wait(lambda: sum(t[1:] == (0.0, 0.0, 0.0, 0.0) for t in self.twists[n:]) >= 3, 1.5))
        time.sleep(0.2)
        self.assertFalse(link.send_setpoint((2.0, 0.0, 1.5), 0.0))      # stays refused ...
        self.assertEqual(self.poses_got, [])
        link.set_commanding(False)                                       # ... until the operator switches again
        link.set_commanding(True)
        self.assertTrue(self.wait(lambda: link.send_setpoint((2.0, 0.0, 1.5), 0.0), 4), link.last_gate)
        self.assertEqual(link.interface, "position")

    def test_nothing_but_zeros_goes_out_after_commanding_is_switched_off(self):
        # the switch ran on the console's thread while the control loop sent: a command checked just before the
        # switch could go out just after it, unbraked until the next tick
        self.mavros_loads(velocity=True)
        link = self.link()
        self.ready(link)
        self.assertTrue(self.wait(lambda: link.send_setpoint((2.0, 0.0, 1.5), 0.0), 4), link.last_gate)
        published = []                                                   # every twist the link puts out, in order
        publish = link.pub_vel.publish
        link.pub_vel.publish = lambda m: (published.append((m.linear.x, m.linear.y, m.angular.z)), publish(m))
        send = link._send

        def slow_send(xyz, yaw):                                         # a control tick that takes a while
            time.sleep(0.005)
            send(xyz, yaw)

        link._send = slow_send
        stop = threading.Event()

        def control_loop():
            while not stop.is_set():
                link.send_setpoint((2.0, 0.0, 1.5), 0.0)

        th = threading.Thread(target=control_loop, daemon=True)
        th.start()
        try:
            for _ in range(30):
                link.set_commanding(True)
                time.sleep(0.02)
                link.set_commanding(False)
                after = len(published)
                time.sleep(0.02)
                late = [v for v in published[after:] if any(v)]
                self.assertEqual(late, [], "a velocity command went out after the switch was off")
        finally:
            stop.set()
            th.join(timeout=2)

    def test_another_nodes_setpoints_close_the_gate(self):
        self.mavros_loads(velocity=True)
        link = self.link()
        self.ready(link)
        self.assertTrue(self.wait(lambda: link.send_setpoint((1.0, 0.0, 1.5), 0.0), 4), link.last_gate)
        self.assertTrue(self.wait(lambda: link.VEL_TOPIC in link._listeners, 3))
        time.sleep(0.3)
        self.assertIsNone(link.foreign)                                 # its own messages are recognised
        pad = Twist()
        pad.linear.x = 0.3
        self.pub_pad.publish(pad)
        self.assertTrue(self.wait(lambda: link.foreign is not None, 2))
        ok, why = link._vehicle_gate()
        self.assertFalse(ok)
        self.assertIn("another node published", why)
        self.assertLess(link.state()["foreign_setpoint_s_ago"], 2.0)
        self.assertTrue(self.wait(lambda: link._vehicle_gate()[0], 4))  # and opens again 2 s later

    def test_stream_request_in_both_modes_and_shadow_has_no_setpoint_publisher(self):
        shadow = self.link(mode="shadow")
        self.ready(shadow)
        self.assertTrue(self.wait(lambda: len(self.requests) >= 2, 5), self.requests)
        self.assertTrue(self.wait(lambda: len(self.requests) >= 3, 3), self.requests)
        self.assertEqual(sorted(self.requests[:3]), [(30, 30.0), (32, 30.0), (245, 5.0)])     # telemetry only
        self.assertIsNone(shadow.pub_vel)
        self.assertIsNone(shadow.pub_live)
        names = {t for t, _ in shadow.node.get_publisher_names_and_types_by_node("agentic_nav", "/")}
        self.assertFalse(any(t.startswith(NS) for t in names), names)               # nothing under MAVROS at all
        self.assertFalse(shadow.send_setpoint((1.0, 0.0, 1.5), 0.0))
        self.assertFalse(shadow.set_commanding(True))
        self.assertTrue(self.wait(lambda: shadow.info()["command"]["rate_request"]["results"]
                                  == {"LOCAL_POSITION_NED": True, "ATTITUDE": True, "EXTENDED_SYS_STATE": True}, 3),
                        shadow.info()["command"])
        n = len(self.requests)
        time.sleep(1.5)
        self.assertEqual(len(self.requests), n)                         # the pose is at 30 Hz: no repeat
        off = self.link(mode="shadow", request_rates_hz=0.0)
        time.sleep(1.5)
        self.assertEqual(len(self.requests), n)
        self.assertEqual(off.info()["command"]["rate_request"]["tries"], 0)

    def test_shadow_preview_is_what_live_would_send(self):
        self.mavros_loads(velocity=True)
        got = []
        sub = self.node.create_subscription(Twist, "/agentic_nav/cmd_vel_proposed",
                                            lambda m: got.append((m.linear.x, m.linear.y, m.linear.z, m.angular.z)), 10)
        try:
            shadow = self.link(mode="shadow")
            self.ready(shadow)
            from agentic_nav.planner import Setpoint
            import numpy as np
            sp = Setpoint(np.array([0.0, 3.0, 1.5]), math.pi / 2, "FOLLOW", "")
            self.assertTrue(self.wait(lambda: (shadow.publish_shadow(sp, limits={"xy": 0.8, "down": 0.5}) or True)
                                      and shadow.preview is not None and shadow.preview["interface"] == "velocity", 4),
                            shadow.preview)
            pv = shadow.preview
            self.assertAlmostEqual(pv["v_enu"][0], 0.0, places=3)
            self.assertAlmostEqual(pv["v_enu"][1], 0.8, places=3)        # north, capped by the coast guard's 0.8
            self.assertAlmostEqual(pv["yaw_rate_deg_s"], 45.0, places=1)  # 90 deg to the left: CCW, capped at 45
            self.assertTrue(self.wait(lambda: len(got) >= 1, 2))
            self.assertAlmostEqual(got[-1][1], 0.8, places=3)
            self.assertEqual(self.twists, [])                            # MAVROS got nothing
        finally:
            self.node.destroy_subscription(sub)

    def test_limits_cap_speed_and_descent(self):
        self.mavros_loads(velocity=True)
        link = self.link()
        self.ready(link)
        self.assertTrue(self.wait(lambda: link.send_setpoint((3.0, 0.0, 0.5), 0.0,
                                                             limits={"xy": 0.4, "down": 0.2}), 4), link.last_gate)
        self.assertTrue(self.wait(lambda: len(self.twists) >= 1))
        _t, vx, vy, vz, wz = self.twists[-1]
        self.assertAlmostEqual(vx, 0.4, places=6)
        self.assertAlmostEqual(vz, -0.2, places=6)                      # 1 m down wanted, descent capped at 0.2
        self.assertTrue(link.send_setpoint((3.0, 0.0, 2.5), 0.0, limits={"xy": 0.0, "down": 0.0}))
        self.assertTrue(self.wait(lambda: self.twists[-1][1:4] == (0.0, 0.0, 0.5)))   # climbing is never capped

    def test_stall_and_idle_brake_but_foreign_does_not(self):
        self.mavros_loads(velocity=True)
        link = self.link(stall_brake_s=0.5)
        self.ready(link)
        self.assertTrue(self.wait(lambda: link.send_setpoint((1.0, 0.0, 1.5), 0.0), 4), link.last_gate)
        t_last = time.time()
        # the control loop goes silent: zero velocity after stall_brake_s
        self.assertTrue(self.wait(lambda: any(t[1:] == (0.0, 0.0, 0.0, 0.0) for t in self.twists), 2))
        t_zero = next(t[0] for t in self.twists if t[1:] == (0.0, 0.0, 0.0, 0.0))
        self.assertGreater(t_zero - t_last, 0.45)
        self.assertLess(t_zero - t_last, 0.75)
        self.assertEqual(link.counts["stall"], 1)
        # idle (no setpoint this tick) brakes at once
        self.assertTrue(link.send_setpoint((1.0, 0.0, 1.5), 0.0))
        self.twists.clear()
        link.idle()
        self.assertTrue(self.wait(lambda: any(t[1:] == (0.0, 0.0, 0.0, 0.0) for t in self.twists), 0.5))
        # another node takes over: the link stops sending and does not fight it with zeros
        self.assertTrue(link.send_setpoint((1.0, 0.0, 1.5), 0.0))
        self.assertTrue(self.wait(lambda: link.VEL_TOPIC in link._listeners, 3))
        time.sleep(0.2)
        pad = Twist()
        pad.linear.x = 0.25
        self.pub_pad.publish(pad)
        self.assertTrue(self.wait(lambda: link.foreign is not None, 2))
        self.twists.clear()
        self.assertFalse(link.send_setpoint((1.0, 0.0, 1.5), 0.0))
        link.release()                                                  # what the stack does on a takeover
        time.sleep(1.0)
        self.assertEqual([t for t in self.twists if t[1:] == (0.0, 0.0, 0.0, 0.0)], [])
        self.assertEqual(link.counts["stall"], 1)

    def test_direction_guard(self):
        self.mavros_loads(velocity=True)
        good = self.link()
        self.ready(good)
        self.vel[:] = [0.9, 0.0]                                       # it goes east, as told
        t_end = time.time() + 4.0
        while time.time() < t_end:
            p = good.latest_pose()
            self.assertTrue(good.send_setpoint((p.t[0] + 1.0, p.t[1], 1.5), 0.0), good.last_gate)
            time.sleep(0.1)
        self.assertIsNone(good.direction_fault)
        good.stop()
        self.links.remove(good)
        bad = self.link()
        self.ready(bad)
        self.vel[:] = [0.0, 0.9]                                       # told east, it goes north (a body-frame MAVROS)
        refused = None
        t0 = time.time()
        while time.time() - t0 < 6.0 and refused is None:
            p = bad.latest_pose()
            if not bad.send_setpoint((p.t[0] + 1.0, p.t[1], 1.5), 0.0):
                refused = time.time() - t0
            time.sleep(0.1)
        self.assertIsNotNone(refused, "the wrong-way vehicle was never stopped")
        self.assertGreater(refused, 2.5)                                # 1.2 s steady + 1.5 s of disagreement
        self.assertLess(refused, 3.6)
        self.assertIn("wrong way", bad.last_gate[1])
        self.assertIn("LOCAL_NED", bad.direction_fault)
        self.assertTrue(self.wait(lambda: any(t[1:] == (0.0, 0.0, 0.0, 0.0) for t in self.twists), 1.0))
        self.vel[:] = [0.0, 0.0]
        time.sleep(0.5)
        self.assertFalse(bad.send_setpoint((p.t[0] + 1.0, p.t[1], 1.5), 0.0))   # for the rest of the run

    def test_listens_for_other_senders_only_while_mavros_subscribes(self):
        """The lab console's page reads this topic's subscriber count as "MAVROS is subscribed to velocity
        setpoints": with MAVROS down, a live agentic_nav must not make that true."""
        topic = f"{NS}/{MavrosLink.VEL_TOPIC}"
        link = self.link()
        self.ready(link)
        time.sleep(1.5)
        self.assertEqual(link._listeners, {})
        self.assertEqual(self.node.count_subscribers(topic), 0)        # what the console's node would count
        self.mavros_loads(velocity=True)                                # MAVROS (its setpoint_velocity plugin) appears
        self.assertTrue(self.wait(lambda: link.VEL_TOPIC in link._listeners, 3))
        self.assertTrue(self.wait(lambda: self.node.count_subscribers(topic) == 2, 3))
        self.node.destroy_subscription(self.subs.pop("vel"))             # ... and goes away
        self.assertTrue(self.wait(lambda: link.VEL_TOPIC not in link._listeners, 4))
        self.assertTrue(self.wait(lambda: self.node.count_subscribers(topic) == 0, 3))
        shadow = self.link(mode="shadow")
        self.mavros_loads(velocity=True)
        time.sleep(1.5)
        self.assertEqual(shadow._listeners, {})                         # shadow mode never listens there

    def test_landed_state_gate(self):
        """Only in the air: a velocity target would end a GUIDED take-off half way (ArduPilot 4.5.7 has no guard)."""
        self.mavros_loads(velocity=True)
        link = self.link()
        self.ready(link)
        self.assertTrue(self.wait(lambda: link.send_setpoint((1.0, 0.0, 1.5), 0.0), 4), link.last_gate)
        for ls, words in ((3, "taking off"), (1, "on the ground"), (4, "landing")):
            self.state["landed_state"] = ls
            self.assertTrue(self.wait(lambda w=words: not link.send_setpoint((1.0, 0.0, 1.5), 0.0)
                                      and w in link.last_gate[1], 2), (ls, link.last_gate))
            self.assertEqual(link.state()["landed_state"], link.LANDED[ls])
        self.state["landed_state"] = None                                # the stream stops
        self.assertTrue(self.wait(lambda: "no landed state" in link._vehicle_gate()[1], 5), link._vehicle_gate())
        self.state["landed_state"] = 2
        self.assertTrue(self.wait(lambda: link.send_setpoint((1.0, 0.0, 1.5), 0.0), 3), link.last_gate)

    def test_coast_time_follows_the_interface(self):
        self.mavros_loads(velocity=True)
        link = self.link(guided_timeout_s=3.0)
        self.ready(link)
        self.assertTrue(self.wait(lambda: link.coast_s() == 3.0, 3))
        off = self.link(coast_guard=False)
        self.assertEqual(off.coast_s(), 0.0)
        self.mavros_loads(position=True)
        link._iface = (0.0, None, "")
        self.assertTrue(self.wait(lambda: link.coast_s() == 0.0, 3))   # the position interface holds the last target

if __name__ == "__main__":
    unittest.main()
