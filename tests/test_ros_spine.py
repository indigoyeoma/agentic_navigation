"""The spine's ROS node against stand-in Track Fly publishers (ROS 2 Humble), isolated from the lab network:

    ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1 PYTHONPATH=/opt/ros/humble/lib/python3.10/site-packages:... \\
        venv/bin/python -m unittest tests.test_ros_spine          (scripts/run_tests.sh sets this up)

Checks that the topics are read with the QoS Track Fly publishes them with, that poses, scans, the ground,
the person and the follower's proposal arrive as the stack uses them, that an estimator reset reaches the
link's listeners with the frame change, that a stale or foreign pose closes the live gate, and that the one
thing the spine publishes (the selection) has the format Track Fly's tracker accepts.
"""
import json
import math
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
    from geometry_msgs.msg import PointStamped, TwistStamped
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import PointCloud2, PointField
    from std_msgs.msg import String
except ImportError:  # pragma: no cover
    rclpy = None

from agentic_nav.fc_link import LIVE_ENV  # noqa: E402
from agentic_nav.spine import Spine, SpineLidar, SpineLink, world_cloud_rays  # noqa: E402

NS = "/spine_test/track_fly"


def stamp_of(t):
    from builtin_interfaces.msg import Time
    return Time(sec=int(t), nanosec=int((t % 1) * 1e9))


@unittest.skipIf(rclpy is None, "ROS 2 (rclpy) not on PYTHONPATH")
class SpineRosTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get("ROS_DOMAIN_ID") in (None, "", "0"):
            raise unittest.SkipTest("set ROS_DOMAIN_ID (not 0) so the test never talks to the drone's ROS graph")
        if not rclpy.ok():
            rclpy.init()
        n = cls.node = rclpy.create_node("track_fly_stand_in")
        cls.pub = {
            "odom": n.create_publisher(Odometry, f"{NS}/vehicle/odometry", qos_profile_sensor_data),
            "status": n.create_publisher(String, f"{NS}/vehicle/status", 5),
            "lio": n.create_publisher(String, f"{NS}/lio/status", 5),
            "cloud": n.create_publisher(PointCloud2, f"{NS}/lidar/world_cloud", qos_profile_sensor_data),
            "origin": n.create_publisher(PointStamped, f"{NS}/lidar/sensor_origin", qos_profile_sensor_data),
            "ground": n.create_publisher(String, f"{NS}/lidar/ground", 5),
            "target": n.create_publisher(String, f"{NS}/tracker/target", 1),
            "meas": n.create_publisher(String, f"{NS}/mono/measurements", 1),
            "shadow": n.create_publisher(String, f"{NS}/shadow/status", 5),
            "cmd": n.create_publisher(TwistStamped, f"{NS}/shadow/cmd_vel", 10),
        }
        cls.selected = []
        n.create_subscription(String, f"{NS}/select", lambda m: cls.selected.append(json.loads(m.data)), 10)
        cls.spine = Spine(NS, "mono", node_name="agentic_nav_spine_test")
        cls.link = SpineLink(cls.spine, ns="/spine_test/mavros", mode="shadow").start()
        t_end = time.time() + 5.0
        while time.time() < t_end and cls.pub["odom"].get_subscription_count() == 0:
            cls.spin(0.05)

    @classmethod
    def tearDownClass(cls):
        cls.link.stop()
        cls.spine.stop()
        cls.node.destroy_node()

    @classmethod
    def spin(cls, seconds):
        t_end = time.time() + seconds
        while time.time() < t_end:
            rclpy.spin_once(cls.node, timeout_sec=0.01)

    def wait(self, cond, timeout=3.0, each=None):
        t_end = time.time() + timeout
        while time.time() < t_end:
            if each is not None:
                each()
            self.spin(0.03)
            if cond():
                return True
        return False

    # ---- stand-in messages ---------------------------------------------------------------------
    def odom(self, x=1.0, y=2.0, z=1.5, yaw=0.5, frame="track_fly_world", child="base_link", t=None):
        m = Odometry()
        m.header.frame_id, m.child_frame_id = frame, child
        m.header.stamp = stamp_of(time.time() if t is None else t)
        m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z = x, y, z
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.pub["odom"].publish(m)

    def status(self, healthy=True, resets=0, reset=None, source=None, reasons=None, armed=False):
        d = {"schema": "track_fly.vehicle_status.v1", "ok": healthy, "reasons": reasons or [], "armed": armed,
             "mode": "GUIDED", "link": {"connected": True},
             "odometry": {"healthy": healthy, "fresh": True, "reset_count": resets, "last_reset": reset}}
        if source:
            d["source"] = source
        self.pub["status"].publish(String(data=json.dumps(d)))

    def cloud(self, xyz, origin, t):
        m = PointCloud2()
        m.header.frame_id, m.header.stamp = "track_fly_world", stamp_of(t)
        m.height, m.width, m.point_step, m.is_dense = 1, len(xyz), 12, True
        m.fields = [PointField(name=k, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, k in enumerate("xyz")]
        m.row_step = 12 * len(xyz)
        m.data = np.asarray(xyz, "<f4").tobytes()
        o = PointStamped()
        o.header = m.header
        o.point.x, o.point.y, o.point.z = (float(v) for v in origin)
        self.pub["cloud"].publish(m)
        self.pub["origin"].publish(o)

    # ---- tests ---------------------------------------------------------------------------------
    def test_1_validated_odometry_is_the_pose(self):
        self.assertTrue(self.wait(lambda: self.link.latest_pose() is not None, each=self.odom))
        p = self.link.latest_pose()
        np.testing.assert_allclose(p.t, [1.0, 2.0, 1.5])
        self.assertAlmostEqual(p.yaw, 0.5, places=5)
        self.assertLess(abs(time.time() - p.stamp), 0.5)
        n = self.spine.counts["odometry"]
        rejected = self.spine.counts["rejected"]
        for kw in (dict(frame="map"), dict(child="imu"), dict(x=float("nan"))):
            self.odom(**kw)
        self.spin(0.3)
        self.assertEqual(self.spine.counts["odometry"], n)               # wrong frames and NaN never become a pose
        self.assertEqual(self.spine.counts["rejected"], rejected + 3)
        self.assertTrue(self.wait(lambda: self.link.poses.rate_hz() > 5, timeout=4.0, each=self.odom))

    def test_2_health_and_the_live_gate(self):
        self.assertTrue(self.wait(lambda: self.link.pose_health()[0], each=lambda: self.status(True)))
        self.assertEqual(self.link.pose_source(), "autopilot")
        self.assertTrue(self.wait(lambda: not self.link.pose_health()[0],
                                  each=lambda: self.status(False, reasons=["odometry stale (0.8 s)"])))
        self.assertEqual(self.link.pose_health()[1], "odometry stale (0.8 s)")
        self.assertTrue(self.wait(lambda: self.link.pose_source() == "lio", each=lambda: self.status(True, source="lio")))
        os.environ[LIVE_ENV] = "1"
        try:
            live = SpineLink(self.spine, ns="/spine_test/mavros", mode="live", allow_live=True)
            ok, why = live._vehicle_gate()
            self.assertFalse(ok)
            self.assertIn("FAST-LIO2", why)
            self.assertEqual(self.link.state()["pose_source"], "lio")
            # shadow link: proposals are published, nothing is ever sent
            self.assertFalse(self.link.send_setpoint(np.array([1.0, 2.0, 1.5]), 0.0))
            self.assertEqual(self.link.counts["sent"], 0)
        finally:
            del os.environ[LIVE_ENV]
        # no status at all for a while: unhealthy by age
        time.sleep(1.7)
        ok, why = self.link.pose_health()
        self.assertFalse(ok)
        self.assertIn("vehicle status is", why)

    def test_2b_poses_stamped_on_arrival_close_the_live_gate(self):
        # Only late poses for 2 s (a recording's clock) are stamped with their arrival time. That is fine for a
        # replay; live, a lagging Track Fly would look fresh to the gate (audit 17 November): refused there.
        self.assertTrue(self.wait(lambda: self.link.pose_health()[0], each=lambda: (self.status(True), self.odom())))
        self.assertFalse(self.spine.poses_on_arrival_clock())
        t_end = time.time() + 2.6
        while time.time() < t_end:
            self.status(True)
            self.odom(t=time.time() - 0.8)                               # 0.8 s late, every time
            self.spin(0.05)
        self.assertTrue(self.spine.poses_on_arrival_clock())
        self.assertIsNotNone(self.link.latest_pose())                    # still the pose for display and shadow
        os.environ[LIVE_ENV] = "1"
        try:
            live = SpineLink(self.spine, ns="/spine_test/mavros", mode="live", allow_live=True)
            ok, why = live._vehicle_gate()
            self.assertFalse(ok)
            self.assertIn("late", why)
        finally:
            del os.environ[LIVE_ENV]
        self.assertTrue(self.wait(lambda: not self.spine.poses_on_arrival_clock(), each=lambda: self.odom()))

    def test_3_estimator_reset_reaches_the_listeners(self):
        heard = []
        self.assertTrue(self.wait(lambda: self.spine._reset_count == 4, each=lambda: self.status(True, resets=4)))
        self.spin(0.3)
        before = self.link.resets
        self.link.reset_listeners.append(lambda r, s: heard.append((r, s["odometry"]["reset_count"])))
        self.assertTrue(self.wait(lambda: self.link.latest_pose() is not None, each=self.odom))
        reset = {"kind": "position", "pivot": [1.0, 2.0, 1.5], "to": [6.0, 2.0, 1.5], "yaw_rad": 0.0, "stamp_ns": 1}
        self.assertTrue(self.wait(lambda: len(heard) == 1, each=lambda: self.status(True, resets=5, reset=reset)))
        (yaw, pivot, to), count = heard[0]
        self.assertEqual((yaw, count), (0.0, 5))
        np.testing.assert_allclose(to - pivot, [5.0, 0.0, 0.0])
        self.assertEqual(self.link.resets, before + 1)
        self.spin(0.3)
        self.assertEqual(len(heard), 1)                                  # the same count again is not a new reset
        # a reset that does not say how the frame moved: listeners get None
        self.assertTrue(self.wait(lambda: len(heard) == 2, each=lambda: self.status(True, resets=6, reset=None)))
        self.assertIsNone(heard[1][0])
        self.link.reset_listeners.clear()

    def test_4_world_cloud_ground_and_lidar_source(self):
        lidar = SpineLidar(self.spine)
        rng = np.random.default_rng(1)
        xyz = np.c_[rng.uniform(-5, 5, 400), rng.uniform(-5, 5, 400), np.zeros(400)].astype(np.float32)
        t = [time.time()]

        def send():
            t[0] = time.time()
            self.cloud(xyz, (0.5, 0.0, 1.4), t[0])
            self.pub["ground"].publish(String(data=json.dumps({"schema": "track_fly.ground.v1", "z_m": -0.12,
                                                               "stamp_ns": int(t[0] * 1e9), "spread_m": 0.03})))
        got = []
        self.assertTrue(self.wait(lambda: got.append(lidar.wait_newer(-1, 0.01)) or got[-1] is not None, each=send))
        c = got[-1]
        self.assertEqual(c.xyz.shape, (400, 3))
        np.testing.assert_allclose(c.xyz, xyz)
        np.testing.assert_allclose(c.origin, [0.5, 0.0, 1.4])
        self.assertLess(abs(c.stamp - t[0]), 1.0)
        self.assertTrue(lidar.world_frame)
        self.assertEqual(lidar.info()["state"], "ready")
        self.assertAlmostEqual(self.spine.ground_z(), -0.12)
        pts, hit, origin = world_cloud_rays(c, 20.0, 100)
        self.assertEqual((len(pts), bool(hit.all())), (100, True))
        # a cloud in another frame is not a world cloud
        n = self.spine.counts["clouds"]
        m = PointCloud2()
        m.header.frame_id, m.width, m.height, m.point_step = "livox_frame", 1, 1, 12
        m.data = np.zeros(3, "<f4").tobytes()
        self.pub["cloud"].publish(m)
        self.spin(0.3)
        self.assertEqual(self.spine.counts["clouds"], n)

    def test_5_person_measurements_and_follower(self):
        now_ns = time.time_ns()
        target = {"schema": "track_fly.target.v1", "frame": "track_fly_world", "reason": "ok",
                  "measurement_stream_fresh": True,
                  "target": {"frame": "track_fly_world", "stamp_ns": now_ns, "position": [4.0, 1.0, 0.9],
                             "velocity": [0.2, 0.0, 0.0], "position_variance": [0.04, 0.04, 0.01], "track_id": 2,
                             "status": "tracking", "last_observed_ns": now_ns}}
        meas = {"schema": "track_fly.measurements.v1", "stamp_ns": now_ns, "measurements": [
            {"box": [300, 100, 360, 300], "position": [4.0, 1.0, 0.9], "confidence": 0.9, "position_variance": [0.04, 0.04, 0.01],
             "range_source": "lidar"},
            {"box": [100, 120, 140, 280], "position": [6.0, -2.0, 0.9], "confidence": 0.7, "position_variance": [0.3, 0.3, 0.1]}]}
        shadow = {"state": "FOLLOW", "reason": "closing", "world_velocity": [0.0, 0.4, 0.0],
                  "command": {"forward_m_s": 0.4, "left_m_s": 0.0, "up_m_s": 0.0, "yaw_rate_rad_s": 0.1}}

        def send():
            self.pub["target"].publish(String(data=json.dumps(target)))
            self.pub["meas"].publish(String(data=json.dumps(meas)))
            self.pub["shadow"].publish(String(data=json.dumps(shadow)))
        self.assertTrue(self.wait(lambda: self.spine.target() is not None and self.spine.latest_batch() is not None
                                  and self.spine.follower() is not None, each=send))
        self.assertTrue(self.spine.tracker_alive())
        self.assertEqual(self.spine.target().track_id, 2)
        people = self.spine.people_xy()
        self.assertEqual(len(people), 3)                                 # two ranged in the image + the tracked estimate
        np.testing.assert_allclose(sorted(p[0] for p in people), [4.0, 4.0, 6.0])
        f = self.spine.follower()
        self.assertEqual((f.state, f.reason), ("FOLLOW", "closing"))
        np.testing.assert_allclose(f.velocity_w, [0.0, 0.4, 0.0])
        # the 20 Hz body-frame command refreshes the velocity: 0.5 m/s forward at heading 90 deg is 0.5 m/s north
        cmd = TwistStamped()
        cmd.header.frame_id = "base_link"
        cmd.twist.linear.x, cmd.twist.angular.z = 0.5, -0.2
        got = []
        self.assertTrue(self.wait(lambda: got.append(self.spine.follower(yaw=math.pi / 2)) or abs(got[-1].yaw_rate + 0.2) < 1e-9,
                                  each=lambda: self.pub["cmd"].publish(cmd)))
        np.testing.assert_allclose(got[-1].velocity_w, [0.0, 0.5, 0.0], atol=1e-9)
        # the selection, as Track Fly's tracker expects it
        self.assertTrue(self.wait(lambda: len(self.selected) > 0, each=lambda: self.spine.select_person(now_ns, 1)))
        self.assertEqual(self.selected[0], {"schema": "track_fly.selection.v1", "stamp_ns": now_ns, "index": 1})
        # nothing fresh: getters go quiet instead of returning old data
        time.sleep(1.6)
        self.assertIsNone(self.spine.target())
        self.assertIsNone(self.spine.follower())
        self.assertFalse(self.spine.tracker_alive())
        self.assertEqual(self.spine.people_xy(), [])

    def test_6_the_spine_publishes_nothing_but_the_selection_and_the_goal(self):
        """Two outputs, neither a command: who to follow, and the point SUPER is to plan to (Track Fly only proposes;
        this stack's gate and link decide what is sent). Both are JSON strings."""
        names = {t: ty for t, ty in self.spine.node.get_topic_names_and_types()}
        pubs = [t for t in names if t not in ("/parameter_events", "/rosout") and self.spine.node.count_publishers(t) and
                any(i.node_name == "agentic_nav_spine_test" for i in self.spine.node.get_publishers_info_by_topic(t))]
        self.assertEqual(sorted(pubs), sorted([f"{NS}/select", f"{NS}/goal"]))
        self.assertEqual(names[f"{NS}/goal"], ["std_msgs/msg/String"])

    def test_7_a_goal_and_its_cancel_reach_track_fly_in_its_schema(self):
        from std_msgs.msg import String
        got = []
        sub = self.node.create_subscription(String, f"{NS}/goal", lambda m: got.append(json.loads(m.data)), 5)
        try:
            t_end = time.time() + 5
            while time.time() < t_end and len(got) < 2:
                if not got:
                    self.spine.send_goal("g7", [1.0, 2.0, 1.5])
                elif len(got) == 1:
                    self.spine.cancel_goal("g7")
                rclpy.spin_once(self.node, timeout_sec=0.1)
            self.assertGreaterEqual(len(got), 2)
            goal = next(g for g in got if not g.get("cancel"))
            self.assertEqual((goal["schema"], goal["frame"], goal["id"], goal["xyz"]),
                             ("track_fly.goal.v1", "track_fly_world", "g7", [1.0, 2.0, 1.5]))
            self.assertTrue(any(g.get("cancel") and g["id"] == "g7" for g in got))
            stamps = [g["stamp_ns"] for g in got]
            self.assertEqual(stamps, sorted(stamps))
            self.assertEqual(len(set(stamps)), len(stamps))                 # strictly increasing
        finally:
            self.node.destroy_subscription(sub)


if __name__ == "__main__":
    unittest.main()
