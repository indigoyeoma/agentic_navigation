"""The spine's data handling and the follow_person mission (agentic_nav/spine.py, agentic_nav/follow.py).

    venv/bin/python -m unittest tests.test_follow

No ROS here: Track Fly's side is a stand-in object with the Spine's getters (the ROS node itself is tested in
tests/test_ros_spine.py), with a point-mass vehicle and a ray-cast camera (tests/fakes.py) under the real map,
gate and link. Track Fly's follower is that stand-in's proposal: what is tested is how this stack flies a
proposal, not how SUPER plans one (Gazebo, scripts/run_gazebo.sh, runs the real one).
"""
import json
import math
import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentic_nav import follow as F  # noqa: E402
from agentic_nav import spine as S  # noqa: E402
from agentic_nav.config import load_config  # noqa: E402
from agentic_nav.geometry import CameraModel  # noqa: E402
from agentic_nav.mission import TERMINAL, MissionSpec  # noqa: E402
from tests.fakes import BoxScene, PointingModel, PointMassLink, SceneCamera, box, cylinder  # noqa: E402
from agentic_nav.stack import NavStack  # noqa: E402


def target_json(**kw):
    t = {"frame": "track_fly_world", "stamp_ns": 5_000_000_000, "position": [1.0, 2.0, 0.9], "velocity": [0.5, 0.0, 0.0],
         "position_variance": [0.04, 0.09, 0.01], "track_id": 3, "status": "tracking", "last_observed_ns": 4_900_000_000}
    t.update(kw)
    return json.dumps({"schema": "track_fly.target.v1", "frame": "track_fly_world", "reason": "ok",
                       "measurement_stream_fresh": True, "target": t})


class SpineDataTests(unittest.TestCase):
    def test_people_for_the_gate_and_for_the_map(self):
        sp = S.Spine()                                                   # no ROS: the getters on hand-set state
        now = time.time()
        sp._batches.append((1, now, [{"box": [0, 0, 1, 1], "position": [3.0, 0.0, 0.9], "confidence": 0.9,
                                      "sigma_m": 0.2, "range_source": "lidar"},
                                     {"box": [5, 0, 6, 1], "position": None, "confidence": 0.9, "sigma_m": 2.0,
                                      "range_source": ""}]))
        t = S.PersonTarget(now - 0.2, now, np.array([5.0, 1.0, 0.9]), np.array([1.0, 0.0, 0.0]), 0.3, 4, "tracking",
                           now, "ok", True)
        sp._target, sp._target_t = t, now
        people = sp.people_for_map(now, base_m=0.6)
        self.assertEqual(len(people), 2)                                 # the unranged person cannot be placed
        np.testing.assert_allclose(people[0][0], [3.0, 0.0])
        self.assertAlmostEqual(people[0][1], 0.8)
        np.testing.assert_allclose(people[1][0], [5.2, 1.0], atol=1e-6)  # moved on 0.2 s at 1 m/s
        self.assertAlmostEqual(people[1][1], 0.9)
        self.assertEqual(len(sp.people_xy()), 2)
        # lost: no longer used to clear the map, but kept in the gate's keep-out for a while
        sp._target = S.PersonTarget(now, now, t.position, t.velocity, 0.3, 4, "lost", now - 3.0, "lost", False)
        self.assertEqual(len(sp.people_for_map(now)), 1)
        self.assertEqual(len(sp.people_xy(lost_keep_s=10.0)), 2)
        self.assertEqual(len(sp.people_xy(lost_keep_s=2.0)), 1)

    def test_late_poses_are_dropped_not_restamped(self):
        from types import SimpleNamespace as NS
        sp = S.Spine()
        got = []
        sp.on_odometry = got.append

        def odom(stamp, x=0.0):
            st = NS(sec=int(stamp), nanosec=int((stamp % 1) * 1e9))
            return NS(header=NS(frame_id=S.WORLD_FRAME, stamp=st), child_frame_id=S.BODY_FRAME,
                      pose=NS(pose=NS(position=NS(x=x, y=0.0, z=1.5), orientation=NS(x=0.0, y=0.0, z=0.0, w=1.0))))
        now = time.time()
        sp._on_odometry(odom(now - 0.02, 1.0))
        sp._on_odometry(odom(now - 0.9, 0.5))                            # late: dropped
        sp._on_odometry(odom(now + 1.0, 2.0))                            # from the future: dropped
        self.assertEqual([round(p.t[0], 3) for p in got], [1.0])
        self.assertAlmostEqual(got[0].stamp, now - 0.02, places=3)
        self.assertEqual(sp.counts["late"], 2)
        sp._last_pose_ok = time.time() - 3.0                             # nothing plausible for 3 s: a recording
        sp._on_odometry(odom(now - 100.0, 3.0))
        self.assertEqual(len(got), 2)
        self.assertLess(abs(got[1].stamp - time.time()), 0.5)            # arrival time

    def test_target_message(self):
        t = S.parse_target(target_json(), received=10.0)
        self.assertEqual((t.track_id, t.status, t.stream_fresh), (3, "tracking", True))
        np.testing.assert_allclose(t.position, [1.0, 2.0, 0.9])
        self.assertAlmostEqual(t.sigma_m, 0.3)                           # the larger horizontal standard deviation
        self.assertAlmostEqual(t.stamp, 5.0)
        self.assertAlmostEqual(t.last_observed, 4.9)
        for bad in (target_json(frame="map"), target_json(status="dancing"), target_json(position=[1.0, float("nan"), 0]),
                    target_json(position=[1.0, 2.0]), "{", json.dumps({"schema": "track_fly.target.v1", "target": None}),
                    json.dumps({"schema": "other", "target": {}})):
            self.assertIsNone(S.parse_target(bad, 0.0), bad[:60])

    def test_measurement_batch(self):
        msg = json.dumps({"schema": "track_fly.measurements.v1", "stamp_ns": 7, "measurements": [
            {"box": [10, 20, 60, 200], "position": [3.0, 1.0, 0.9], "confidence": 0.8, "position_variance": [0.25, 0.04, 0.0],
             "range_source": "lidar"},
            {"box": [300, 40, 340, 180], "position": None, "confidence": 0.5, "position_variance": None}]})
        stamp, items = S.parse_measurements(msg)
        self.assertEqual(stamp, 7)
        self.assertEqual(items[0]["range_source"], "lidar")
        self.assertAlmostEqual(items[0]["sigma_m"], 0.5)
        self.assertIsNone(items[1]["position"])
        self.assertIsNone(S.parse_measurements('{"stamp_ns": 1}'))
        self.assertIsNone(S.parse_measurements("nonsense"))

    def test_estimator_reset_carries_points_into_the_new_frame(self):
        # Track Fly's adapter reports the jump as: new = to + Rz(yaw) (old - pivot)
        status = {"odometry": {"reset_count": 2, "last_reset": {"kind": "position", "pivot": [1.0, 0.0, 1.5],
                                                                 "to": [4.0, 2.0, 1.7], "yaw_rad": math.pi / 2}}}
        r = S.reset_transform(status)
        np.testing.assert_allclose(S.reframe_xy([1.0, 0.0], r), [4.0, 2.0], atol=1e-9)        # the pivot goes to `to`
        np.testing.assert_allclose(S.reframe_xy([2.0, 0.0], r), [4.0, 3.0], atol=1e-9)        # 1 m east -> 1 m north
        np.testing.assert_allclose(S.reframe_xy([1.0, 0.0, 0.0], r), [4.0, 2.0, 0.2], atol=1e-9)
        for broken in ({}, {"odometry": {}}, {"odometry": {"last_reset": {"pivot": [0, 0, 0], "to": [0, 0, 0]}}},
                       {"odometry": {"last_reset": {"pivot": [0, 0], "to": [0, 0, 0], "yaw_rad": 0.0}}},
                       {"odometry": {"last_reset": {"pivot": [0, 0, 0], "to": [0, float("inf"), 0], "yaw_rad": 0.0}}}):
            self.assertIsNone(S.reset_transform(broken))

    def test_world_cloud_becomes_rays(self):
        origin = np.array([0.0, 0.0, 1.0])
        xyz = np.array([[3.0, 0.0, 1.0], [0.0, 40.0, 1.0], [0.0, 0.0, 1.0], [np.nan, 0.0, 0.0]], np.float32)
        pts, hit, o = S.world_cloud_rays(S.WorldCloud(xyz, origin, 1.0, 0), max_range_m=20.0, max_points=100)
        self.assertEqual(hit.tolist(), [True, False])                    # the point at the origin and the NaN are dropped
        np.testing.assert_allclose(pts[0], [3.0, 0.0, 1.0])
        np.testing.assert_allclose(pts[1], [0.0, 20.0, 1.0], atol=1e-5)  # a far return: free space up to the range
        big = S.WorldCloud(np.random.default_rng(0).normal(0, 5, (5000, 3)).astype(np.float32), origin, 1.0, 1)
        self.assertEqual(len(S.world_cloud_rays(big, 20.0, 800)[0]), 800)

    def test_link_gate_refuses_an_unhealthy_or_foreign_pose(self):
        class FakeSpine:
            node = object()
            status = None

            def vehicle_status(self, max_age_s=1.5):
                return (self.status, 0.1) if self.status is not None else (None, math.inf)

            def info(self):
                return {}

            def poses_on_arrival_clock(self):        # asked by the live gate since 20 November
                return False
        sp = FakeSpine()
        link = S.SpineLink(sp, mode="live", allow_live=True)
        self.assertEqual(link.pose_health(), (False, "no vehicle status from Track Fly"))
        self.assertIn("pose not usable", link._vehicle_gate()[1])
        sp.status = {"odometry": {"healthy": False}, "reasons": ["estimator reset 0.4 s ago"]}
        self.assertEqual(link.pose_health(), (False, "estimator reset 0.4 s ago"))
        sp.status = {"odometry": {"healthy": True}, "source": "lio"}
        ok, why = link._vehicle_gate()
        self.assertFalse(ok)
        self.assertIn("FAST-LIO2", why)
        self.assertEqual(link.pose_source(), "lio")
        sp.status = {"odometry": {"healthy": True}, "source": "bench"}      # the fixed bench pose never commands
        ok, why = link._vehicle_gate()
        self.assertFalse(ok)
        self.assertIn("bench pose", why)
        sp.status = {"odometry": {"healthy": True}, "source": "something new"}   # nor does a source not yet known
        ok, why = link._vehicle_gate()
        self.assertFalse(ok)
        self.assertIn("not the autopilot's", why)
        sp.status = {"odometry": {"healthy": True}}
        self.assertEqual(link.pose_source(), "autopilot")
        self.assertEqual(link.pose_health(), (True, "ok"))
        self.assertFalse(link._vehicle_gate()[0])                        # MAVROS's own gate still applies (no state)
        # a reset: the pose history is dropped and listeners hear about it; a broken listener is contained
        from agentic_nav.geometry import Pose
        link.poses.add(Pose(time.time(), np.zeros(3), np.eye(3)))
        heard = []
        link.reset_listeners += [lambda r, s: heard.append(r), lambda r, s: 1 / 0]
        link._on_spine_reset(None, {"odometry": {"last_reset": {"kind": "yaw"}}})
        self.assertIsNone(link.latest_pose())
        self.assertEqual(heard, [None])
        self.assertEqual((link.resets, link.last_reset["kind"], link.last_reset["known"]), (1, "yaw", False))
        self.assertIn("reset listener", link.error)


class SelectionTests(unittest.TestCase):
    def test_person_phrase(self):
        self.assertEqual(F.person_phrase("in the red jacket"), "person in the red jacket")
        self.assertEqual(F.person_phrase("the man with the backpack"), "man with the backpack")
        self.assertEqual(F.person_phrase("  red   jacket "), "person red jacket")
        self.assertEqual(F.person_phrase("A woman in blue"), "woman in blue")

    def test_box_under_and_iou(self):
        items = [{"box": [0, 0, 200, 400]}, {"box": [50, 100, 120, 300]}, {"box": [300, 0, 400, 100]}]
        self.assertEqual(F.box_under(items, 80, 200), 1)                 # the smaller of two overlapping boxes
        self.assertEqual(F.box_under(items, 10, 10), 0)
        self.assertIsNone(F.box_under(items, 250, 250))
        self.assertAlmostEqual(F.box_iou([0, 0, 10, 10], [5, 0, 15, 10]), 1 / 3)
        self.assertEqual(F.box_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)

    def test_a_person_is_followed_from_the_pointed_image_to_the_newest(self):
        def batch(k, boxes):
            return (k, 0.0, [{"box": b} for b in boxes])
        walker = lambda k: [100 + 6 * k, 100, 160 + 6 * k, 300]          # noqa: E731  moves 6 px per image
        other = [400, 100, 460, 300]
        batches = [batch(k, [other, walker(k)] if k % 2 else [walker(k), other]) for k in range(10)]
        self.assertEqual(F.chain_to_latest(batches, 0, 0, 0.3), 1)       # index changes between images; the person does not
        self.assertEqual(F.chain_to_latest(batches, 0, 1, 0.3), 0)
        # missed for three images in a row: still the same person afterwards
        gap = batches[:4] + [batch(k, [other]) for k in (4, 5, 6)] + [batch(7, [walker(5), other])]
        self.assertEqual(F.chain_to_latest(gap, 0, 0, 0.3), 0)
        # gone for good: the chain ends, nobody is selected by mistake
        gone = batches[:3] + [batch(k, [other]) for k in range(3, 12)]
        self.assertIsNone(F.chain_to_latest(gone, 0, 0, 0.3))

    def test_selection_problems(self):
        good = {"position": [1, 2, 0.9], "confidence": 0.8, "sigma_m": 0.4}
        self.assertIsNone(F.selection_problem(good))
        self.assertIn("no range", F.selection_problem({**good, "position": None}))
        self.assertIn("confidence", F.selection_problem({**good, "confidence": 0.4}))
        self.assertIn("uncertain", F.selection_problem({**good, "sigma_m": 2.0}))


class TrackFlyStandIn:
    """What the mission needs of Track Fly: people measured in every image, a tracker that takes a selection,
    and a follower that proposes a velocity (toward a spot `standoff` m from the person)."""

    def __init__(self, stack, person_xy, standoff=4.0, walk=(0.0, 0.0), reckless=False):
        self.stack, self.standoff, self.walk, self.reckless = stack, standoff, np.asarray(walk, float), reckless
        self.person = np.asarray(person_xy, float)
        self.selected = None
        self.selections = []
        self.silent = False              # the follower stops publishing
        self.lost = False
        self.search_when_lost = False
        self.alive = True
        self._batches = []
        self._t = time.time()
        self._lock = threading.Lock()

    def _step(self):
        now = time.time()
        if self.selected is not None:
            self.person = self.person + self.walk * (now - self._t)
        self._t = now

    def _box(self):
        pose, cam = self.stack.link.latest_pose(), self.stack.cam
        u, v, front = cam.world_to_pixel(pose, np.array([[self.person[0], self.person[1], 1.8],
                                                         [self.person[0], self.person[1], 0.0]]))
        if not front.all():
            return None
        w = abs(v[1] - v[0]) * 0.3
        return [float(u.mean() - w / 2), float(v[0]), float(u.mean() + w / 2), float(v[1])]

    def batches(self):
        with self._lock:
            self._step()
            box = self._box()
            items = [] if box is None else [{"box": box, "position": [*self.person, 0.9], "confidence": 0.85,
                                             "sigma_m": 0.3, "range_source": "lidar"}]
            self._batches.append((time.time_ns(), time.time(), items))
            del self._batches[:-60]
            return list(self._batches)

    def latest_batch(self, max_age_s=1.0):
        return self.batches()[-1]

    def tracker_alive(self, max_age_s=1.5):
        return self.alive

    def select_person(self, stamp_ns, index):
        self.selections.append((stamp_ns, index))
        self.selected = time.time()
        return True

    def target(self, max_age_s=1.0):
        if self.selected is None:
            return None
        self._step()
        now = time.time()
        return S.PersonTarget(now, now, np.array([*self.person, 0.9]), np.array([*self.walk, 0.0]), 0.3, 7,
                              "lost" if self.lost else "tracking", now, "ok", True)

    def people_xy(self, max_age_s=1.0, lost_keep_s=10.0):
        return [self.person.copy()]

    def people_for_map(self, stamp, base_m=0.6, max_age_s=1.0):
        return [] if self.lost else [(self.person.copy(), base_m + 0.3)]

    def follower(self, yaw=None, max_age_s=0.6):
        if self.selected is None or self.silent:
            return None
        if self.lost and self.search_when_lost:      # Track Fly's follower searches (turns) for a lost person
            return S.FollowerProposal(time.time(), "SEARCH", "sweeping around where they left the view",
                                      np.zeros(3), 0.4)
        self._step()
        p = self.stack.link.latest_pose()
        d = self.person - p.t[:2]
        dist = float(np.linalg.norm(d))
        gap = dist - (0.0 if self.reckless else self.standoff)
        v = d / max(dist, 1e-6) * float(np.clip(0.8 * gap, -0.5, 0.5))
        want = math.atan2(d[1], d[0])
        rate = float(np.clip(1.5 * math.atan2(math.sin(want - p.yaw), math.cos(want - p.yaw)), -0.6, 0.6))
        state = "FOLLOW" if abs(gap) > 0.3 else "HOLD"
        return S.FollowerProposal(time.time(), state, f"gap {gap:+.1f} m", np.array([v[0], v[1], 0.0]), rate)

    def ground_z(self, max_age_s=2.0):
        return None

    def lidar_status(self, max_age_s=3.0):
        return None

    def info(self):
        return {"stand_in": True}


class Vehicle:
    """A point-mass vehicle at the origin facing north (what SimVehicle("kinematic") was): link, stop()."""

    def __init__(self):
        self.link = PointMassLink(xyz=(0.0, 0.0, 0.0), yaw_deg=90.0, max_speed=2.0).start()

    def stop(self):
        self.link.stop()


class FollowMissionTests(unittest.TestCase):
    def setUp(self):
        self.world = BoxScene([cylinder("person", (0.0, 7.0, 0.9), 0.25, 1.8, (200, 40, 40)),
                               box("kiosk", (-5.0, 9.0, 1.2), (1.5, 1.5, 2.4), (90, 90, 100))])

    def run_follow(self, target="", seconds=14.0, overrides=(), script=None, **standin):
        cfg = load_config(overrides=["link.kind=mavlink", "link.mode=sitl", "mission.require_goal_approval=false",
                                     "follow.altitude_m=1.7", *overrides])
        veh = Vehicle()
        src = SceneCamera(self.world, veh.link, lambda K: CameraModel.from_cfg(K, cfg.camera), fps=15).start()
        stack = NavStack(cfg, src, veh.link, PointingModel(self.world, CameraModel.from_cfg(src.K, cfg.camera), latency_s=0.3),
                         None, None, run_root=ROOT / "results" / "test_runs", tag="follow_test").start()
        stack.follow_person_offered = True      # not offered in Agentic Navigation (stack.FOLLOW_REFUSED); kept code
        tf = TrackFlyStandIn(stack, (0.0, 7.0), **standin)
        stack.spine = tf
        log = {"min_person_m": math.inf, "states": [], "held": 0, "hold_reasons": set()}
        try:
            m = stack.start_mission(MissionSpec(type="follow_person", target=target, require_approval=False))
            t0 = time.time()
            while time.time() - t0 < seconds and m.state not in TERMINAL:
                p = veh.link.latest_pose()
                if p.t[2] > 0.5:
                    log["min_person_m"] = min(log["min_person_m"], float(np.linalg.norm(p.t[:2] - tf.person)))
                if not log["states"] or log["states"][-1] != m.state:
                    log["states"].append(m.state)
                if script is not None:
                    script(m, tf, time.time() - t0, stack)
                res = stack.last_safety
                if res is not None and res.held:
                    log["hold_reasons"].update(res.reasons)
                time.sleep(0.03)
            log.update(state=m.state, result=m.result, info=m.info(), xy=veh.link.latest_pose().t[:2].copy(),
                       sent=veh.link.counts["sent"],
                       held=stack.safety.n_held, person=tf.person.copy(), selections=list(tf.selections),
                       last_safety=stack.last_safety, action=stack.action)
        finally:
            stack.stop()
            src.stop()
            veh.stop()
        return m, log

    def test_molmo_points_the_tracker_follows_the_gate_flies(self):
        # "the person" 7 m ahead walks east at 0.3 m/s once selected; the follower wants to stay 4 m away
        m, log = self.run_follow(target="in the red jacket", seconds=22.0, walk=(0.3, 0.0))
        self.assertEqual(log["state"], "FOLLOW", (log["states"], log["result"], log["info"]["follow"]))
        self.assertIn("SELECT", log["states"])
        self.assertEqual(len(log["selections"]), 1)                      # one selection, of the newest image's person
        gap = float(np.linalg.norm(log["xy"] - log["person"]))
        self.assertLess(abs(gap - 4.0), 1.0, f"gap {gap:.2f} m")          # it closed from 7 m to the stand-off
        self.assertGreater(log["person"][0], 2.0)                        # the person did walk
        self.assertGreater(log["xy"][0], 0.5)                            # ... and the vehicle went after them
        self.assertGreater(log["min_person_m"], 3.0)
        self.assertGreater(log["sent"], 50)
        f = log["info"]["follow"]
        self.assertEqual(f["track_id"], 7)
        self.assertEqual(f["person"]["status"], "tracking")
        self.assertIn("Molmo2 pointed at", f["select_note"])
        self.assertGreater(f["stats"]["moving_s"], 3.0)

    def test_a_click_selects_and_the_gate_keeps_the_keep_out(self):
        # a follower that would fly into the person: with the person zone set to the keep-out, the gate stops the
        # vehicle at the keep-out distance (the default zone, 4 m: test_a_person_walking_at_the_vehicle...)
        def script(m, tf, t, stack):
            if m.state == "SELECT" and not tf.selections and t > 0.5:
                b = tf.latest_batch()
                if b[2]:
                    x0, y0, x1, y1 = b[2][0]["box"]
                    m.select_at((x0 + x1) / 2, (y0 + y1) / 2)
        m, log = self.run_follow(seconds=24.0, script=script, reckless=True, overrides=["safety.person_zone_m=2.0"])
        self.assertEqual(log["state"], "FOLLOW", (log["states"], log["result"], log["info"]["follow"]))
        keep = load_config().safety.person_keepout_m
        self.assertGreater(log["min_person_m"], keep - 0.25)             # the leash step may end a little inside
        self.assertLess(float(np.linalg.norm(log["xy"] - log["person"])), keep + 1.2)   # it did approach
        self.assertGreater(log["held"], 20)
        self.assertTrue(any("person" in r for r in log["last_safety"].reasons), log["last_safety"].reasons)
        self.assertIn("click", log["info"]["follow"]["select_note"])

    def test_no_proposal_means_hold_and_a_lost_person_ends_the_mission(self):
        marks = {}

        def script(m, tf, t, stack):
            if m.state == "SELECT" and not tf.selections and t > 0.5 and tf.latest_batch()[2]:
                x0, y0, x1, y1 = tf.latest_batch()[2][0]["box"]
                m.select_at((x0 + x1) / 2, (y0 + y1) / 2)
            if m.state == "FOLLOW" and "silent" not in marks and t > 6.0:
                tf.silent = True
                marks["silent"] = (t, stack.link.latest_pose().t[:2].copy())
            if "silent" in marks and "checked" not in marks and t > marks["silent"][0] + 3.0:
                marks["checked"] = (stack.link.latest_pose().t[:2].copy(), stack.last_setpoint.mode, stack.last_setpoint.reason)
                tf.lost = True
        m, log = self.run_follow(seconds=30.0, script=script, overrides=["follow.lost_abort_s=2.0"])
        self.assertIn("checked", marks, log["states"])
        xy_after, mode, reason = marks["checked"]
        self.assertEqual(mode, "HOLD")
        self.assertIn("no fresh proposal", reason)
        self.assertLess(float(np.linalg.norm(xy_after - marks["silent"][1])), 0.6)    # it stopped where it was
        self.assertEqual(log["state"], "ABORTED")
        self.assertIn("lost for 2 s", log["result"]["reason"])

    def test_a_lost_person_inside_the_keep_out_is_backed_away_from(self):
        # the person stands 1.6 m in front of the vehicle and the tracker has lost them; the follower only turns to
        # search. The mission backs away, facing them, until they are outside the keep-out + 0.5 m
        marks = {}

        def script(m, tf, t, stack):
            if m.state == "SELECT" and not tf.selections and t > 0.5 and tf.latest_batch()[2]:
                x0, y0, x1, y1 = tf.latest_batch()[2][0]["box"]
                m.select_at((x0 + x1) / 2, (y0 + y1) / 2)
            if m.state == "FOLLOW" and "lost" not in marks and t > 6.0:
                p = stack.link.latest_pose()
                tf.person = p.t[:2] + 1.6 * np.array([math.cos(p.yaw), math.sin(p.yaw)])
                tf.lost = tf.search_when_lost = True
                marks["lost"] = t
        m, log = self.run_follow(seconds=16.0, script=script)
        self.assertIn("lost", marks, log["states"])
        self.assertEqual(log["state"], "FOLLOW")
        gap = float(np.linalg.norm(log["xy"] - log["person"]))
        keep = load_config().safety.person_keepout_m
        self.assertGreater(gap, keep + 0.3, gap)                         # it backed off from 1.6 m
        self.assertGreater(log["info"]["follow"]["stats"]["close_retreat_s"], 0.2)   # 0.9 m at up to 2 m/s here
        self.assertTrue(any("backing away" in e["msg"] for e in log["info"]["events"]))

    def test_a_person_walking_at_the_vehicle_is_backed_away_from(self):
        # a follower that would fly at the person (reckless): the gate's person zone stops it 4 m out, and when the
        # person then walks at the vehicle at 0.8 m/s the mission backs away faster than they come
        marks = {}

        def script(m, tf, t, stack):
            if m.state == "SELECT" and not tf.selections and t > 0.5 and tf.latest_batch()[2]:
                x0, y0, x1, y1 = tf.latest_batch()[2][0]["box"]
                m.select_at((x0 + x1) / 2, (y0 + y1) / 2)
            if m.state == "FOLLOW" and "walk" not in marks and t > 8.0:
                p = stack.link.latest_pose()
                d = p.t[:2] - tf.person
                marks["walk"] = (t, float(np.linalg.norm(d)))
                tf.walk = 0.8 * d / np.linalg.norm(d)                     # straight at the vehicle
                tf._t = time.time()
            if "walk" in marks and "stop" not in marks and t > marks["walk"][0] + 5.0:
                tf.walk = np.zeros(2)
                marks["stop"] = t
        m, log = self.run_follow(seconds=18.0, script=script, reckless=True)
        self.assertIn("stop", marks, log["states"])
        self.assertEqual(log["state"], "FOLLOW")
        start = marks["walk"][1]
        self.assertGreater(start, 3.5)                                   # the zone held the reckless follower off
        self.assertLess(start, 4.5)
        self.assertGreater(log["min_person_m"], 3.0, log["min_person_m"])  # the person walked 4 m; the vehicle kept away
        self.assertTrue(any("walks toward the vehicle" in e["msg"] for e in log["info"]["events"]))
        self.assertTrue(any("no approach within" in r for r in log["hold_reasons"]), log["hold_reasons"])

    def test_nobody_to_select_times_out_and_follow_needs_the_spine(self):
        def script(m, tf, t, stack):
            tf.person = np.array([0.0, -30.0])                           # behind the camera: no box in any image
        m, log = self.run_follow(target="in a green coat", seconds=12.0, script=script,
                                 overrides=["follow.select_timeout_s=3.0"])
        self.assertEqual(log["state"], "ABORTED")
        self.assertIn("nobody selected within 3 s", log["result"]["reason"])
        self.assertEqual(log["selections"], [])
        cfg = load_config(overrides=["link.kind=mavlink", "link.mode=sitl"])
        veh = Vehicle()
        src = SceneCamera(self.world, veh.link, lambda K: CameraModel.from_cfg(K, cfg.camera), fps=15).start()
        stack = NavStack(cfg, src, veh.link, None, None, None, run_root=ROOT / "results" / "test_runs", tag="t").start()
        try:
            with self.assertRaisesRegex(RuntimeError, "not offered in Agentic Navigation"):
                stack.start_mission(MissionSpec(type="follow_person"))      # the default: refused (YOLO is Track Fly's)
            stack.follow_person_offered = True
            with self.assertRaisesRegex(RuntimeError, "Track Fly's person tracker"):
                stack.start_mission(MissionSpec(type="follow_person"))
        finally:
            stack.stop()
            src.stop()
            veh.stop()


if __name__ == "__main__":
    unittest.main()
