"""agentic_nav/pilot.py: the model looks and writes the next pose; SUPER flies it. No server, no ROS: a scripted
stand-in for the model (the real client's retry logic, with complete() replaced), a stand-in for Track Fly's spine
and a stand-in stack."""
import json
import math
import re
import tempfile
import time
import types
import unittest
from pathlib import Path

import numpy as np

from agentic_nav.config import load_config
from agentic_nav.geometry import Pose
from agentic_nav.mapping import GridSnapshot
from agentic_nav.mission import MissionSpec, TickInput, make_mission
from agentic_nav.pilot import (PilotModel, PilotServerError, PoseCmd, check_move, parse_reply, pose_to_move,
                               render_pilot_map, reply_schema, system_text)
from agentic_nav.planner import build_costmap
from agentic_nav.spine import FollowerProposal


def cfg(*over):
    return load_config(overrides=["link.kind=spine", "pilot.settle_s=0", "pilot.save_trace=false", *over])


_CLOCK = [time.time()]


def pose_at(x=0.0, y=0.0, z=1.5, yaw_deg=0.0, stamp=None):
    """A pose stamped 0.1 s after the one before (a pose stream; the pilot measures stillness from it)."""
    _CLOCK[0] += 0.1
    return Pose.from_xyz_yaw(_CLOCK[0] if stamp is None else stamp, (x, y, z), math.radians(yaw_deg))


def again(p):
    return pose_at(*p.t, math.degrees(p.yaw))


POSE = '{{"thought": "{t}", "drone": {{"x": {x}, "y": {y}, "z": {z}, "yaw": {yaw}}}}}'


def pose_text(x=0.0, y=0.0, z=0.0, yaw=0.0, t="go"):
    return POSE.format(t=t, x=x, y=y, z=z, yaw=yaw)


class FakeSpine:
    node = object()

    def __init__(self):
        self.sent, self.cancels = [], []
        self.state = "GOTO"

    def send_goal(self, goal_id, xyz, yaw=None):
        self.sent.append((goal_id, [round(float(v), 3) for v in xyz], yaw))
        return True

    def cancel_goal(self, goal_id="*"):
        self.cancels.append(goal_id)
        return True

    def follower(self, yaw=None, max_age_s=0.6):
        goal = {"id": self.sent[-1][0], "xyz": self.sent[-1][1]} if self.sent else None
        v = [0.5, 0.0, 0.0] if self.state == "GOTO" else [0.0, 0.0, 0.0]
        return FollowerProposal(time.time(), self.state, "on SUPER's trajectory" if self.state == "GOTO" else "no path",
                                np.array(v), 0.0, goal_source="external", external_goal={"goal": goal},
                                details={}, path_xyz=[], geofence={"min_z_m": 0.8, "max_z_m": 4.0})


class Scripted(PilotModel):
    """The real client (its retry), with the server replaced by a list of replies (str) or exceptions."""

    def __init__(self, replies):
        super().__init__(backend=None, thought_chars=300)
        self.replies = list(replies)
        self.seen = []                                   # the messages of every request

    def complete(self, messages):
        self.seen.append(messages)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r, {"ms": 10, "prompt_tokens": 1200, "completion_tokens": 40}

    def user_texts(self):
        return [next(p["text"] for p in m[1]["content"] if p["type"] == "text") for m in self.seen]


class Api:
    """The stack's side: runs the model call at once and delivers its result to the mission's inbox."""
    link = types.SimpleNamespace(kind="spine", mode="shadow", can_takeoff=lambda: False)

    def __init__(self, model, spine=None, run_dir=None, image_pose=None):
        self.spine = spine or FakeSpine()
        self.run_dir = run_dir
        self.model = model
        self.image_pose = image_pose                     # the vehicle pose at the image's time (None: the frame's)
        self.safety = types.SimpleNamespace(home_xy=None, anchored=False)
        self.last_safety = None
        self.mission = None
        self.events = []

    def log_event(self, e):
        self.events.append(e)

    def set_home(self, xy):
        self.safety.home_xy, self.safety.anchored = np.asarray(xy, float).copy(), True

    def parked(self):
        return False

    def pilot_model(self):
        return self.model

    def pose_for(self, frame):
        return (self.image_pose or frame.pose), 0.0

    def request_call(self, fn, tag, frame, what=""):
        self.mission.deliver(None, fn(None, None))
        return True

    def people_xy(self):
        raise AssertionError("the pilot must not read the simulator's people (ground truth)")


def frame(pose, color=None):
    c = np.full((480, 640, 3), 90, np.uint8) if color is None else color
    return types.SimpleNamespace(color=c, depth=None, stamp=time.time() + 5.0, seq=1, pose=pose)


_EMPTY = []


def empty_map():
    """A mapped, empty flight band around the origin (the pilot waits for a map before its first round)."""
    if not _EMPTY:
        _EMPTY.append(build_costmap(synthetic_snap(n=600), cfg().planner))
    return _EMPTY[0]


NO_MAP = object()


def tick(pose, f=None, cm=None, dt=0.1):
    cm = None if cm is NO_MAP else (cm if cm is not None else empty_map())
    return TickInput(time.time(), dt, pose, 0.0, f if f is not None else frame(pose), 0.0, cm, {"armed": True})


def mission(replies, *over, task="fly forward five metres", run_dir=None, image_pose=None):
    c = cfg(*over)
    model = Scripted(replies)
    api = Api(model, run_dir=run_dir, image_pose=image_pose)
    m = make_mission(MissionSpec(type="pilot", instruction=task), c, api)
    api.mission = m
    return m, api, model


def run_to(m, pose, state, n=8, **kw):
    for _ in range(n):
        if m.state == state:
            return
        pose = again(pose)
        m.tick(tick(pose, **kw))
    raise AssertionError(f"state {m.state}, not {state}; events: {[e['msg'] for e in m.events[-5:]]}")


# ------------------------------------------------------------------------------------------------- parsing
class ParseTests(unittest.TestCase):
    def test_pose(self):
        r = parse_reply('{"thought": "clear ahead", "drone": {"x": 2, "y": -0.5, "z": 0, "yaw": 15}}')
        self.assertIsNone(r.error)
        np.testing.assert_allclose((r.pose.x, r.pose.y, r.pose.z, r.pose.yaw_deg), (2.0, -0.5, 0.0, 15.0))
        self.assertEqual(r.thought, "clear ahead")

    def test_done(self):
        r = parse_reply('{"thought": "there", "done": true, "why": "in front of the person"}')
        self.assertTrue(r.done)
        self.assertEqual(r.why, "in front of the person")

    def test_free_text_before_the_json_and_a_fence(self):
        r = parse_reply('I will go left.\n```json\n{"thought": "x", "drone": {"x": 0, "y": 1}}\n```')
        self.assertIsNone(r.error)
        self.assertEqual((r.pose.y, r.pose.z, r.pose.yaw_deg), (1.0, 0.0, 0.0))

    def test_errors_say_what_is_wrong(self):
        for text, words in (("fly forward", "no JSON"), ('{"thought": "a", "drone": {"x": 1', "cut off"),
                            ('{"thought": "a"}', 'no "drone"'), ('{"drone": {"y": 1}}', '"x" and "y"'),
                            ('{"drone": {"x": "far", "y": 0}}', "number"), ('{"drone": {"x": "nan", "y": 0}}', "finite"),
                            ('{"done": true, "why": "", "drone": {"x": 1, "y": 0}}', "not both"), ("[1, 2]", "one JSON")):
            r = parse_reply(text)
            self.assertIsNotNone(r.error, text)
            self.assertIn(words, r.error, text)

    def test_yaw_is_wrapped(self):
        self.assertAlmostEqual(parse_reply('{"drone": {"x": 0, "y": 0, "z": 0, "yaw": 270}}').pose.yaw_deg, -90.0)

    def test_schema_puts_the_thought_first_and_caps_it(self):
        s = reply_schema(300)
        for alt in s["anyOf"]:
            self.assertEqual(list(alt["properties"])[0], "thought")
            self.assertEqual(alt["properties"]["thought"]["maxLength"], 300)


# ------------------------------------------------------------------------------------------------- pose -> goal
class FrameTests(unittest.TestCase):
    def setUp(self):
        self.pc = cfg().pilot

    def test_forward_and_left_follow_the_heading(self):
        m = pose_to_move(PoseCmd(2.0, 1.0, 0.0, 30.0), [10.0, 5.0, 1.5], math.radians(90), 1.5, self.pc)
        np.testing.assert_allclose(m.xyz, [9.0, 7.0, 1.5], atol=1e-9)        # forward = north, left = west
        self.assertAlmostEqual(math.degrees(m.yaw), 120.0)
        self.assertEqual(m.kind, "move")

    def test_a_long_move_is_shortened_and_says_so(self):
        m = pose_to_move(PoseCmd(6.0, 8.0, 0.0, 0.0), [0, 0, 1.5], 0.0, 1.5, self.pc)
        self.assertAlmostEqual(m.length_m, 3.0)
        self.assertAlmostEqual(m.asked_m, 10.0)
        np.testing.assert_allclose(m.xyz[:2], [1.8, 2.4])
        self.assertIn("shortened from 10.0 m to 3.0 m", m.notes[0])

    def test_z_is_recorded_and_ignored_unless_switched_on(self):
        m = pose_to_move(PoseCmd(1.0, 0.0, 0.8, 0.0), [0, 0, 1.7], 0.0, 1.5, self.pc)
        self.assertEqual(m.xyz[2], 1.5)
        self.assertIn("z +0.8 m ignored", m.notes[0])
        pc = cfg("pilot.use_z=true").pilot
        m = pose_to_move(PoseCmd(1.0, 0.0, 0.8, 0.0), [0, 0, 1.7], 0.0, 1.5, pc)
        self.assertAlmostEqual(m.xyz[2], 2.5)
        m = pose_to_move(PoseCmd(1.0, 0.0, 2.5, 0.0), [0, 0, 1.7], 0.0, 1.5, pc, (0.8, 4.0))
        self.assertAlmostEqual(m.xyz[2], 2.7)                                  # clamped to max_climb_m
        self.assertIn("height change shortened", m.notes[0])
        m = pose_to_move(PoseCmd(1.0, 0.0, -1.0, 0.0), [0, 0, 1.2], 0.0, 1.5, pc, (0.8, 4.0))
        self.assertIn("outside the allowed band", m.refused)

    def test_rotation_only_turns_in_place(self):
        m = pose_to_move(PoseCmd(0.0, 0.0, 0.0, -90.0), [3, 4, 1.5], 0.0, 1.5, self.pc)
        self.assertEqual(m.kind, "turn")
        np.testing.assert_allclose(m.xyz[:2], [3, 4])
        self.assertAlmostEqual(math.degrees(m.yaw), -90.0)
        self.assertEqual(pose_to_move(PoseCmd(0.1, 0.1, 0.0, 0.0), [0, 0, 1.5], 0.0, 1.5, self.pc).kind, "turn")

    def test_fence_and_obstacle_refusals(self):
        m = pose_to_move(PoseCmd(3.0, 0.0, 0.0, 0.0), [12.0, 0, 1.5], 0.0, 1.5, self.pc)
        self.assertIn("outside the geofence", check_move(m, [0, 0], 15.0, 1.0))
        snap = synthetic_snap(pillars=[(3.0, 0.0)])
        cm = build_costmap(snap, cfg().planner)
        m = pose_to_move(PoseCmd(3.0, 0.0, 0.0, 0.0), [0, 0, 1.5], 0.0, 1.5, self.pc)
        self.assertIn("inside an obstacle on the map; goals must be at least 0.9 m from obstacles",
                      check_move(m, [0, 0], 15.0, 1.0, cm, 0.9))
        m = pose_to_move(PoseCmd(2.4, 0.0, 0.0, 0.0), [0, 0, 1.5], 0.0, 1.5, self.pc)     # 0.6 m short of a 0.3 m post
        self.assertIn("only 0.3 m from an obstacle on the map", check_move(m, [0, 0], 15.0, 1.0, cm, 0.9))
        m = pose_to_move(PoseCmd(0.0, 3.0, 0.0, 0.0), [0, 0, 1.5], 0.0, 1.5, self.pc)
        self.assertIsNone(check_move(m, [0, 0], 15.0, 1.0, cm))


def synthetic_snap(pillars=(), res=0.1, n=200):
    occ = np.zeros((n, n), bool)
    ii, jj = np.mgrid[0:n, 0:n]
    x, y = (ii + 0.5) * res - n * res / 2, (jj + 0.5) * res - n * res / 2
    for px, py in pillars:
        occ[np.hypot(x - px, y - py) < 0.3] = True
    return GridSnapshot(time.time(), np.array([-n * res / 2] * 2), res, occ, np.ones((n, n), bool), (1.0, 2.0))


class MapTests(unittest.TestCase):
    def test_heading_up(self):
        """An obstacle 3 m to the vehicle's left is left of the centre whatever the heading."""
        for yaw in (0.0, 1.0, -2.5):
            p = np.array([2.0, -1.0])
            left = p + 3.0 * np.array([-math.sin(yaw), math.cos(yaw)])
            img = render_pilot_map(synthetic_snap([tuple(left)]), p, yaw, px=400, span_m=16.0)
            dark = np.argwhere(img.sum(axis=2) < 100)
            u = dark[:, 1].mean()
            v = dark[:, 0].mean()
            self.assertLess(abs(u - (200 - 3.0 * 25)), 8, yaw)
            self.assertLess(abs(v - 200), 8, yaw)


# ------------------------------------------------------------------------------------------------- the loop
class LoopTests(unittest.TestCase):
    def test_a_round_flies_the_pose_anchored_at_the_image_time(self):
        """The vehicle moved 1 m and turned 90 deg after the image: the goal comes from the image's pose."""
        m, api, model = mission([pose_text(x=2.0, yaw=0)], image_pose=pose_at(0, 0, 1.5, 0))
        now = pose_at(1.0, 0.0, 1.5, 90.0)
        run_to(m, now, "MOVE")
        self.assertEqual(api.spine.sent[-1][1], [2.0, 0.0, m.alt])
        self.assertAlmostEqual(api.spine.sent[-1][2], 0.0)
        self.assertIn("CAMERA", model.seen[0][0]["content"])                 # the system text names both images
        self.assertEqual(sum(p["type"] == "image_url" for p in model.seen[0][1]["content"]), 2)
        m.tick(tick(pose_at(1.95, 0.0, 1.5, 0.0)))                           # arrived
        self.assertEqual(m.state, "OBSERVE")
        self.assertIn("reached: flew", m.last_outcome)
        self.assertEqual(m.rounds[0]["move"]["xyz"], [2.0, 0.0, m.alt])

    def test_rotation_only_turns_in_place_without_a_goal(self):
        m, api, model = mission([pose_text(yaw=90)])
        p = pose_at()
        run_to(m, p, "TURN")
        self.assertEqual(api.spine.sent, [])
        sp = m.tick(tick(p))
        self.assertGreater(sp.yaw, 0.0)                                         # turning left
        self.assertEqual(sp.mode, "YAW_FIRST")
        m.tick(tick(pose_at(yaw_deg=88)))
        self.assertEqual(m.state, "OBSERVE")
        self.assertIn("turned in place, turned 88 deg left", m.last_outcome)

    def test_done_ends_the_mission(self):
        m, api, _ = mission(['{"thought": "I am there", "done": true, "why": "five metres flown"}'],
                            "mission.hold_s=0")
        run_to(m, pose_at(), "DONE")
        self.assertTrue(m.result["ok"])
        self.assertIn("five metres flown", m.result["ended_by"])

    def test_a_malformed_reply_is_retried_once_with_the_error(self):
        m, api, model = mission(["I would fly forward", pose_text(x=1.0)])
        run_to(m, pose_at(), "MOVE")
        self.assertEqual(len(model.seen), 2)
        retry = model.seen[1]
        self.assertEqual(retry[-2], {"role": "assistant", "content": "I would fly forward"})
        self.assertIn("could not be used: no JSON object", retry[-1]["content"])
        self.assertEqual(m.stats["retries"], 1)

    def test_twice_malformed_holds_and_ends(self):
        m, api, model = mission(["no", '{"thought": "x"}'])
        sp = None
        for _ in range(4):
            sp = m.tick(tick(pose_at()))
        self.assertEqual(m.state, "ABORTED")
        self.assertIn("could not be used (after one retry)", m.result["reason"])
        self.assertIn('no "drone"', m.result["reason"])
        self.assertEqual(sp.mode, "HOLD")
        self.assertEqual(api.spine.sent, [])

    def test_server_failure_holds_and_ends(self):
        m, api, _ = mission([PilotServerError("ConnectionError: refused")])
        for _ in range(4):
            sp = m.tick(tick(pose_at()))
        self.assertEqual(m.state, "ABORTED")
        self.assertIn("unreachable", m.result["reason"])
        self.assertEqual(sp.mode, "HOLD")

    def test_refusal_reason_reaches_the_next_prompt(self):
        m, api, model = mission([pose_text(x=3.0), pose_text(yaw=10)], "geofence.radius_m=3.5")
        run_to(m, pose_at(), "TURN")                                            # round 1 refused, round 2 a turn
        self.assertEqual(api.spine.sent, [])
        self.assertIn("last move: refused (not flown): the goal would be 3.0 m from the start, outside the geofence",
                      model.user_texts()[1])
        self.assertIn('-> x +3.0 y +0.0 z +0.0 yaw +0 -> refused', model.user_texts()[1])   # and in the history

    def test_a_shortened_move_is_told(self):
        m, api, model = mission([pose_text(x=9.0), pose_text(yaw=5)])
        run_to(m, pose_at(), "MOVE")
        self.assertEqual(api.spine.sent[-1][1][:2], [3.0, 0.0])
        m.tick(tick(pose_at(2.9)))
        run_to(m, pose_at(2.9), "TURN")
        self.assertIn("shortened from 9.0 m to 3.0 m", model.user_texts()[1])

    def test_a_blocked_move_ends_the_round_with_why(self):
        m, api, model = mission([pose_text(x=2.0), pose_text(yaw=5)], "super.blocked_s=0")
        run_to(m, pose_at(), "MOVE")
        api.spine.state = "HOLD"
        api.last_safety = types.SimpleNamespace(held=True, reasons=["obstacle within 0.75 m"])
        run_to(m, pose_at(0.5), "TURN")
        text = model.user_texts()[1]
        self.assertIn("blocked: flew 0.5 m of 2.0 m, then stopped", text)
        self.assertIn("the safety gate held the drone", text)
        self.assertIn(api.spine.sent[-1][0], api.spine.cancels)

    def test_stop_cancels_the_goal_at_once(self):
        m, api, _ = mission([pose_text(x=2.0)])
        run_to(m, pose_at(), "MOVE")
        m.abort("stopped by operator")
        self.assertEqual(api.spine.cancels, [api.spine.sent[-1][0]])
        self.assertEqual(m.state, "ABORTED")
        self.assertEqual(m.rounds[-1]["outcome"], "mission ended: stopped by operator")

    def test_round_budget(self):
        m, api, model = mission([pose_text(yaw=10), pose_text(yaw=10)], "pilot.max_rounds=2")
        p = pose_at()
        for k in range(30):
            m.tick(tick(pose_at(yaw_deg=10 * len(model.seen))))
            if m.state == "ABORTED":
                break
        self.assertIn("2-round budget", m.result["reason"])
        self.assertEqual(len(model.seen), 2)
        del p

    def test_time_budget(self):
        m, api, model = mission([pose_text(x=2.0)])
        run_to(m, pose_at(), "MOVE")
        m.t_start -= m.p.mission_timeout_s + 1
        m.tick(tick(pose_at(0.5)))
        self.assertEqual(m.state, "ABORTED")
        self.assertIn("time budget", m.result["reason"])
        self.assertTrue(api.spine.cancels)

    def test_the_observation_holds_no_simulator_truth(self):
        """Only this stack's inputs reach the model: the frame, the pose at its time, the map, the fence. Absolute
        world coordinates do not appear; the people the simulator (or Track Fly) knows are never read."""
        with tempfile.TemporaryDirectory() as d:
            c = cfg("pilot.save_trace=true")
            model = Scripted([pose_text(x=1.0), pose_text(x=1.0)])
            api = Api(model, run_dir=d)
            m = make_mission(MissionSpec(type="pilot", instruction="fly to the person"), c, api)
            api.mission = m
            p0 = pose_at(123.45, -67.89, 1.5, 37.0)
            cam = np.random.default_rng(1).integers(0, 255, (480, 640, 3), np.uint8)
            run_to(m, p0, "MOVE", f=frame(p0, cam))
            m.tick(tick(pose_at(124.25, -67.29, 1.5, 37.0)))
            run_to(m, pose_at(124.25, -67.29, 1.5, 37.0), "MOVE", f=frame(pose_at(124.25, -67.29, 1.5, 37.0), cam))
            for msgs in model.seen:
                text = msgs[0]["content"] + "\n" + model.user_texts()[model.seen.index(msgs)]
                for absolute in ("123", "67.", "124", "-67", "37 deg"):
                    self.assertNotIn(absolute, text)
                self.assertNotIn("person is", text)
            # what was sent is kept, byte for byte, with the parsed pose and the world goal
            files = sorted(p.name for p in Path(d, "pilot").iterdir())
            for name in ("round_001_camera.jpg", "round_001_map.jpg", "round_001_prompt.txt", "round_001_raw.txt",
                         "round_001.json", "trace.jsonl", "round_001_pose_on_map.jpg"):
                self.assertIn(name, files)
            rec = json.loads(Path(d, "pilot", "round_001.json").read_text())
            self.assertEqual(rec["pose"], {"x": 1.0, "y": 0.0, "z": 0.0, "yaw": 0.0})
            self.assertIn("reached", rec["outcome"])
            self.assertEqual(rec["model_s"] is not None, True)
            self.assertEqual(Path(d, "pilot", "round_001_camera.jpg").read_bytes()[:2], b"\xff\xd8")

    def test_history_is_bounded(self):
        m, api, model = mission([pose_text(yaw=10)] * 9, "pilot.history_rounds=3")
        for k in range(60):
            m.tick(tick(pose_at(yaw_deg=10 * len(model.seen))))
            if len(model.seen) >= 9:
                break
        last = model.user_texts()[-1]
        self.assertEqual(len(re.findall(r"^\d+\. thought:", last, re.M)), 3)
        self.assertIn("8. thought", last)
        self.assertNotIn("5. thought", last)

    def test_system_text_states_the_z_switch(self):
        c = cfg()
        self.assertIn("write z = 0", system_text(c.pilot, 1.5, 3.0, 15.0))
        self.assertIn("metres up (negative = down)", system_text(cfg("pilot.use_z=true").pilot, 1.5, 3.0, 15.0))

    def test_the_first_round_waits_for_a_map(self):
        m, api, model = mission([pose_text(x=1.0)])
        for _ in range(5):
            m.tick(tick(pose_at(), cm=NO_MAP))
        self.assertEqual((m.state, len(model.seen)), ("OBSERVE", 0))
        m.observe_t -= m.p.observe_timeout_s + 0.1                         # no map for that long: asked anyway
        m.tick(tick(pose_at(), cm=NO_MAP))
        self.assertEqual(len(model.seen), 1)

    def test_needs_the_task(self):
        with self.assertRaises(ValueError):
            make_mission(MissionSpec(type="pilot", instruction=" "), cfg(), Api(Scripted([])))


class ConsoleTests(unittest.TestCase):
    def test_the_round_images_are_served_exactly_as_sent(self):
        from agentic_nav.console import Overlay
        m, api, model = mission([pose_text(x=1.0)])
        run_to(m, pose_at(), "MOVE")
        ov = Overlay(types.SimpleNamespace(mission=m))
        sent = [base64_part(p) for p in model.seen[0][1]["content"] if p["type"] == "image_url"]
        self.assertEqual(ov.pilot_jpeg("1", "camera"), sent[0])
        self.assertEqual(ov.pilot_jpeg("1", "map"), sent[1])
        self.assertEqual(ov.pilot_jpeg("1", "pose")[:2], b"\xff\xd8")
        self.assertIsNone(ov.pilot_jpeg("2", "camera"))
        self.assertIsNone(ov.pilot_jpeg("x", "camera"))
        info = m.info()["pilot"]
        self.assertEqual(info["current"]["round"], 1)                    # flying: the round is not closed yet
        self.assertEqual(info["images"], [1])
        page = (Path(__file__).resolve().parent.parent / "agentic_nav" / "console.html").read_text()
        self.assertIn('id="c-pilot"', page)
        self.assertIn('/api/pilot.jpg?round=', page)


def base64_part(part):
    import base64
    return base64.b64decode(part["image_url"]["url"].split(",", 1)[1])


if __name__ == "__main__":
    unittest.main()
