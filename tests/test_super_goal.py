"""agentic_nav/super_goal.py: goals to Track Fly's SUPER follower, its proposal back as setpoints for this stack's
gate (SUPER is the only planner). No ROS: a stand-in spine records the goals and hands out proposals."""
import math
import time
import unittest

import numpy as np

from agentic_nav.config import load_config
from agentic_nav.geometry import Pose
from agentic_nav.mission import Mission, MissionSpec, TickInput
from agentic_nav.safety import SafetyFilter
from agentic_nav.spine import FollowerProposal
from agentic_nav.super_goal import SuperGoalFlier


def cfg(*over):
    return load_config(overrides=["link.kind=spine", *over])


class FakeSpine:
    """Track Fly's side: takes the newest goal (goal_source both), proposes what SUPER would fly."""
    node = object()

    def __init__(self, band=(0.8, 4.0)):
        self.sent, self.cancels = [], []
        self.band = band
        self.state, self.velocity, self.taken = "GOTO", np.array([0.5, 0.0, 0.0]), True
        self.source = "external"

    def send_goal(self, goal_id, xyz, yaw=None):
        self.sent.append((time.time(), goal_id, [float(v) for v in xyz]))
        return True

    def cancel_goal(self, goal_id="*"):
        self.cancels.append(goal_id)
        return True

    def follower(self, yaw=None, max_age_s=0.6):
        if self.state is None:
            return None
        goal = {"id": self.sent[-1][1], "xyz": self.sent[-1][2]} if self.sent and self.taken else None
        return FollowerProposal(time.time(), self.state, "on SUPER's trajectory", self.velocity.copy(), 0.2,
                                goal_source=self.source, external_goal={"goal": goal, "arrived": False},
                                details={}, path_xyz=[[0, 0, 1.5], [1, 0, 1.6], [2, 0, 1.5]],
                                geofence=None if self.band is None else
                                {"center": [0, 0], "radius_m": 30.0, "min_z_m": self.band[0], "max_z_m": self.band[1]})


def tick(pose, dt=0.1):
    return TickInput(time.time(), dt, pose, 0.0, None, 1.0, None, {"armed": True})


def pose_at(x=0.0, y=0.0, z=1.5, yaw=0.0):
    return Pose.from_xyz_yaw(time.time(), (x, y, z), yaw)


class FlierTests(unittest.TestCase):
    def setUp(self):
        self.c = cfg()
        self.spine = FakeSpine()
        self.f = SuperGoalFlier(self.spine, self.c, "t")
        self.f.start([5.0, 0.0, 1.5])

    def test_the_goal_is_sent_with_a_heartbeat(self):
        self.assertEqual(self.spine.sent[-1][1:], ("t-1", [5.0, 0.0, 1.5]))
        n = len(self.spine.sent)
        self.f.step(tick(pose_at()), False, 1.5)
        self.assertEqual(len(self.spine.sent), n)                      # not yet due
        self.f.last_sent -= 1.0 / self.c.super.heartbeat_hz
        self.f.step(tick(pose_at()), False, 1.5)
        self.assertEqual(len(self.spine.sent), n + 1)

    def test_the_proposal_leads_the_setpoint_in_all_three_axes(self):
        """SUPER climbs over something: the vertical velocity reaches the setpoint, not the mission altitude."""
        self.spine.velocity = np.array([0.4, 0.0, 0.3])
        step = self.f.step(tick(pose_at(z=1.8)), False, 1.5)
        self.assertEqual(step.outcome, "flying")
        np.testing.assert_allclose(step.setpoint.xyz, [0.4 * self.c.super.carrot_s, 0.0, 1.8 + 0.3 * self.c.super.carrot_s])
        self.assertEqual(step.plan.reason, "SUPER's trajectory (Track Fly)")
        # and the gate passes that height on unchanged while it is inside this stack's band
        res = SafetyFilter(self.c).apply(step.setpoint, pose_at(z=1.8), 0.0, 0.0, None, 0.0, True)
        self.assertAlmostEqual(float(res.setpoint.xyz[2]), 1.8 + 0.3 * self.c.super.carrot_s)

    def test_a_height_outside_the_band_is_clamped_where_track_fly_was_told_to_stop(self):
        """Track Fly has this stack's band: a carrot above it is clamped by the gate to the same ceiling Track Fly
        and SUPER use, so nothing SUPER planned inside the band is cut."""
        self.spine.velocity = np.array([0.0, 0.0, 0.5])
        step = self.f.step(tick(pose_at(z=3.9)), False, 1.5)
        res = SafetyFilter(self.c).apply(step.setpoint, pose_at(z=3.9), 0.0, 0.0, None, 0.0, True)
        self.assertEqual(float(res.setpoint.xyz[2]), self.c.geofence.max_alt_m)
        self.assertEqual(self.spine.band[1], self.c.geofence.max_alt_m)
        self.assertIn("geofence altitude clamp", res.reasons)

    def test_a_wider_band_on_track_fly_is_refused_not_flattened(self):
        self.spine.band = (0.5, 6.0)                                   # Track Fly's own default: SUPER could plan 5 m
        step = self.f.step(tick(pose_at(z=2.2)), False, 1.5)
        self.assertEqual(step.outcome, "failed")
        self.assertIn("altitude band", step.reason)
        self.assertEqual(step.setpoint.mode, "HOLD")
        self.assertEqual(float(step.setpoint.xyz[2]), 2.2)              # held at its own height, not pushed to 1.5
        self.spine.band = None
        self.assertEqual(self.f.step(tick(pose_at()), False, 1.5).outcome, "holding")

    def test_holds_are_at_the_vehicles_height_and_end_the_move_when_they_last(self):
        self.spine.state = "HOLD"
        step = self.f.step(tick(pose_at(x=1.0, z=2.0)), False, 1.5)
        self.assertEqual((step.outcome, step.setpoint.mode), ("holding", "HOLD"))
        np.testing.assert_allclose(step.setpoint.xyz, [1.0, 0.0, 2.0])
        self.f.hold_since -= self.c.super.blocked_s + 1
        self.assertEqual(self.f.step(tick(pose_at()), False, 1.5).outcome, "blocked")

    def test_no_proposal_or_a_goal_not_taken_holds_then_fails(self):
        self.spine.state = None
        self.assertEqual(self.f.step(tick(pose_at()), False, 1.5).reason,
                         "no fresh proposal from Track Fly's SUPER follower")
        self.spine.state, self.spine.taken = "GOTO", False
        self.assertIn("not taken the goal", self.f.step(tick(pose_at()), False, 1.5).reason)
        self.f.started -= self.c.super.accept_s + 1
        self.assertEqual(self.f.step(tick(pose_at()), False, 1.5).outcome, "failed")

    def test_track_fly_following_a_person_is_not_flown(self):
        self.spine.source = "person"
        step = self.f.step(tick(pose_at()), False, 1.5)
        self.assertEqual(step.setpoint.mode, "HOLD")
        self.assertIn("goal_source:=both", step.reason)

    def test_arrival_is_judged_on_this_stacks_own_pose_in_3d(self):
        self.assertEqual(self.f.step(tick(pose_at(x=4.8, z=1.6)), False, 1.5).outcome, "arrived")
        self.assertNotEqual(self.f.step(tick(pose_at(x=4.8, z=2.2)), False, 1.5).outcome, "arrived")

    def test_on_the_bench_nothing_is_flown_at_another_height(self):
        self.spine.velocity = np.array([0.4, 0.0, 0.3])
        step = self.f.step(tick(pose_at(z=0.1)), True, 1.5)
        self.assertEqual(float(step.setpoint.xyz[2]), 1.5)

    def test_a_frame_reset_sends_the_goal_again_moved(self):
        self.f.reframe(lambda p: np.asarray(p, float) + np.array([1.0, 2.0, 0.0])[:len(p)])
        self.assertEqual(self.spine.sent[-1][1:], ("t-2", [6.0, 2.0, 1.5]))

    def test_cancel(self):
        self.f.cancel()
        self.assertEqual(self.spine.cancels, ["t-1"])
        self.assertFalse(self.f.active)


class _Api:
    link = type("L", (), {"kind": "spine", "mode": "shadow", "can_takeoff": lambda self: False})()

    def __init__(self, spine):
        self.spine = spine

    def log_event(self, e):
        pass

    def set_home(self, xy):
        pass

    def parked(self):
        return False


class MissionTests(unittest.TestCase):
    def test_goto_point_flies_through_super_and_cancels_at_the_end(self):
        spine = FakeSpine()
        m = Mission(MissionSpec(type="goto_point", point_xy=[3.0, 0.0], require_approval=False), cfg(), _Api(spine))
        sp = m.tick(tick(pose_at()))                                    # INIT -> APPROACH
        sp = m.tick(tick(pose_at()))
        self.assertEqual(m.state, "APPROACH")
        self.assertEqual(spine.sent[-1][2], [3.0, 0.0, m.alt])          # x, y and the mission altitude
        self.assertEqual(sp.mode, "FOLLOW")
        self.assertTrue(m.plan.ok)                                       # SUPER's committed path, for the console
        m.tick(tick(pose_at(x=2.9, z=m.alt)))
        self.assertEqual(m.state, "HOLD")
        self.assertEqual(spine.cancels, [m.superflier.prefix + "-1"])

    def test_the_hold_on_arrival_is_where_the_vehicle_is_not_where_the_mission_started(self):
        spine = FakeSpine()
        m = Mission(MissionSpec(type="goto_point", point_xy=[7.0, 0.0], require_approval=False), cfg(), _Api(spine))
        m.tick(tick(pose_at()))
        m.tick(tick(pose_at()))
        m.tick(tick(pose_at(x=3.0, z=1.8)))                             # on the way (SUPER climbed a little)
        sp = m.tick(tick(pose_at(x=6.9, z=m.alt + 0.2)))                # arrived
        self.assertEqual(m.state, "HOLD")
        self.assertLess(abs(float(sp.xyz[0]) - 6.9), 0.01, sp.xyz)     # not back toward x = 0

    def test_an_aborted_mission_cancels_its_goal(self):
        spine = FakeSpine()
        m = Mission(MissionSpec(type="goto_point", point_xy=[3.0, 0.0], require_approval=False), cfg(), _Api(spine))
        m.tick(tick(pose_at()))
        m.tick(tick(pose_at()))
        m.abort("stopped by operator")
        self.assertEqual(len(spine.cancels), 1)

    def test_flying_needs_track_fly(self):
        m = Mission(MissionSpec(type="goto_point", point_xy=[3.0, 0.0], require_approval=False), cfg(), _Api(None))
        m.tick(tick(pose_at()))
        with self.assertRaises(ValueError):                             # the first goal: no spine, no SUPER
            m.tick(tick(pose_at()))


class StackRefusalTests(unittest.TestCase):
    def test_flying_missions_need_track_fly_and_are_never_live(self):
        from agentic_nav import stack as S
        self.assertEqual(set(S.FLYING_MISSIONS), {"goto_object", "goto_point", "instruction", "follow_person", "pilot"})
        self.assertIn("commanding with SUPER has not been approved", S.LIVE_REFUSED)
        self.assertNotIn("backend", load_config().planner.__dict__)


if __name__ == "__main__":
    unittest.main()
