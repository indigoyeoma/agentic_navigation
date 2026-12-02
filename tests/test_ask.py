"""Operator questions ("Ask Molmo2", agentic_nav/ask.py): navigation questions answered with the exact commands.

  - the parser: which questions are navigation (and their target), which are not
  - commands from a path: turns, legs, climb, facing the target, setpoints and times
  - the depth-map check of the way ahead
  - the VLM worker's priority slot (an operator question never gets "busy")
  - end to end in the simulator (rendered RGB-D + exact-geometry Molmo2 stand-in): route to the red box around the
    wall, a target that is not there, moves, the path check, and "Fly this route" starting the mission on that sighting
  - the console's /api/ask and the merged action log

    env -u PYTHONPATH venv/bin/python -m unittest -v tests.test_ask"""
import http.client
import json
import math
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentic_nav import actions  # noqa: E402
from agentic_nav.ask import (ANALYSIS_TOKENS, Asker, accept_extraction, analysis_prompt, ask_prompt,  # noqa: E402
                            clean_target, corridor_ahead, is_place, no_route_explanation, parse, pointing_phrase,
                            route_commands, whole_sentences)
from agentic_nav.config import load_config  # noqa: E402
from agentic_nav.fc_link import NullLink  # noqa: E402
from agentic_nav.geometry import Pose  # noqa: E402
from agentic_nav.mapping import GridSnapshot  # noqa: E402
from agentic_nav.mission import Mission, MissionSpec, TickInput  # noqa: E402
from agentic_nav.planner import Setpoint, build_costmap  # noqa: E402
from agentic_nav.safety import SafetyResult  # noqa: E402
from agentic_nav.vlm import Sighting, VlmRequest, VlmWorker, strip_point_markup  # noqa: E402


class ParserTests(unittest.TestCase):
    GOTO = [  # question -> (target as named, what Molmo2 is asked to point at)
        ("how to get to the person farthest from me", "person farthest from me", "person farthest from the camera"),
        ("How do I get to the chair optimally?", "chair", "chair"),
        ("what's the best way to reach the red box?", "red box", "red box"),
        ("fly to the exit sign", "exit sign", "exit sign"),
        ("navigate to the door on the left", "door on the left", "door on the left"),
        ("How would you approach the drone on the table?", "drone on the table", "drone on the table"),
        ("take me to the person", "person", "person"),
        ("what is the optimal path to the black backpack", "black backpack", "black backpack"),
        ("can you fly me to the person on my right", "person on my right", "person on the right"),
        ("how would I navigate around the table to the backpack", "backpack", "backpack"),
        ("I want to end up next to the big drone on the table, how?", "big drone on the table", "big drone on the table"),
        ("What commands would you send to get to the chair?", "chair", "chair"),
        ("is the path to the door clear?", "door", "door"),
        ("whats the quickest way over there to that guy", "guy", "guy"),
        ("show me the way to the chair closest to you", "chair closest to you", "chair closest to the camera"),
    ]
    LOCATE = [("where is the person farthest from me", "person farthest from the camera"),
              ("where's the exit sign?", "exit sign"), ("how far is the door from me", "door"),
              ("how far is the door away from me", "door"), ("find the exit sign", "exit sign"),
              ("point to the chair on my left", "chair on the left"), ("can you see a giraffe?", "giraffe")]
    NOT_NAV = ["What is in front of me?", "How many chairs are there?", "What is next to the chair?",
               "Is the chair close to the table?", "what is the best way to describe this room",
               "how do I get to know this area", "describe the route the drone took", "what color is the backpack",
               "show me what's on the table", "describe the scene"]

    def test_navigation_questions_and_their_target(self):
        for q, target, phrase in self.GOTO:
            it = parse(q)
            self.assertEqual((it.kind, it.target, it.phrase), ("goto", target, phrase), q)

    def test_locate_questions(self):
        for q, phrase in self.LOCATE:
            it = parse(q)
            self.assertEqual((it.kind, it.phrase), ("locate", phrase), q)

    def test_other_questions_are_not_navigation(self):
        for q in self.NOT_NAV:
            self.assertEqual(parse(q).kind, "ask", q)

    def test_moves_turns_home_and_path_checks(self):
        cases = {"fly 3 m forward": (3, 0, 0, 0), "fly forward 3 meters": (3, 0, 0, 0),
                 "move 2 meters to the left": (0, 2, 0, 0), "how do I fly 2 m back": (-2, 0, 0, 0),
                 "go up 1 m": (0, 0, 1, 0), "climb 1.5 m": (0, 0, 1.5, 0), "descend 50 cm": (0, 0, -0.5, 0),
                 "turn left 90 degrees": (0, 0, 0, 90), "rotate right by 45°": (0, 0, 0, -45), "turn around": (0, 0, 0, 180),
                 "what happens if I fly 5 m forward?": (5, 0, 0, 0), "fly three feet right": (0, -0.9144, 0, 0)}
        for q, (f, l, u, t) in cases.items():
            it = parse(q)
            self.assertEqual(it.kind, "move", q)
            got = (it.move["forward_m"], it.move["left_m"], it.move["up_m"], it.move["turn_deg"])
            np.testing.assert_allclose(got, (f, l, u, t), atol=1e-6, err_msg=q)
        for q in ("fly home", "how do I get back to the start?", "return to the takeoff point"):
            self.assertEqual(parse(q).kind, "home", q)
        for q in ("Is the path ahead clear?", "any obstacles ahead?", "is it safe to fly forward?", "what's in my way?"):
            self.assertEqual(parse(q).kind, "clear", q)

    def test_unclear_destinations(self):
        self.assertEqual(parse("move to the left").kind, "clarify")             # how far?
        self.assertIn("How far", parse("move to the left").note)
        for q in ("what is the optimal route", "how do I get there?", "how would I do this in navigation", "give me directions"):
            self.assertEqual(parse(q).kind, "extract", q)                          # Molmo2 is asked which object
        self.assertEqual(parse("").kind, "clarify")

    def test_places_and_landing(self):
        it = parse("how do i get behind the table")
        self.assertEqual((it.kind, it.phrase, it.place), ("goto", "space behind the table", True))
        self.assertTrue(is_place("open floor where a drone could land"))
        self.assertTrue(is_place("middle of the room"))
        self.assertFalse(is_place("chair in the corner"))
        self.assertTrue(parse("how do I land next to the table").land)

    def test_helpers(self):
        self.assertEqual(clean_target("the chair optimally?"), "chair")
        self.assertEqual(clean_target("the table and then land"), "table")
        self.assertEqual(pointing_phrase("person nearest me"), "person nearest the camera")
        # Molmo2's reading of a destination is used only if the question names it (it invented "Office")
        self.assertEqual(accept_extraction("backpack", "how would I navigate around the table to the backpack"), "backpack")
        self.assertIsNone(accept_extraction("Office", "what is the optimal route"))
        self.assertIsNone(accept_extraction("none", "how do I get there"))
        self.assertIsNone(accept_extraction("navigation", "how would I do this in navigation"))
        # Molmo2's own counting format is left alone; other questions get the camera as 'me' and a length limit
        self.assertEqual(ask_prompt("How many chairs are there?"), ("How many chairs are there?", 160))
        p, _ = ask_prompt("What is in front of me?")
        self.assertTrue(p.startswith("What is in front of the camera?") and "at most three short sentences" in p)

    def test_followups_and_legs(self):
        from agentic_nav.ask import resolve_followup
        it = resolve_followup("how do I get there?", "chair on the right")
        self.assertEqual((it.kind, it.phrase), ("goto", "chair on the right"))
        self.assertIn("“there” taken as the chair on the right", it.note)
        it = resolve_followup("how far is it", "exit sign")
        self.assertEqual((it.kind, it.phrase), ("locate", "exit sign"))
        self.assertEqual(resolve_followup("fly to it", "red box").phrase, "red box")
        self.assertEqual(resolve_followup("where is that one?", "red box").kind, "locate")
        self.assertIsNone(resolve_followup("what is it?", "red box"))               # not about going there
        self.assertIsNone(resolve_followup("how do I get there?", None))
        it = parse("go to the chair and then the table")
        self.assertEqual(it.target, "chair")
        self.assertIn("first destination", it.note)

    def test_free_questions_that_take_an_object_for_granted(self):
        from agentic_nav.ask import presupposed_subject as ps
        self.assertEqual(ps("What is the person doing?"), "person")
        self.assertEqual(ps("what's the person on the left holding"), "person on the left")
        self.assertEqual(ps("What color is the chair?"), "chair")
        self.assertEqual(ps("is the door open?"), "door")
        self.assertEqual(ps("How tall is the giraffe?"), "giraffe")
        self.assertEqual(ps("what is on the white cabinet"), "white cabinet")
        self.assertEqual(ps("describe the backpack"), "backpack")
        self.assertIsNone(ps("what do you see?"))
        self.assertIsNone(ps("How many chairs are there?"))
        self.assertIsNone(ps("what's the weather like?"))
        self.assertIsNone(ps("describe the scene"))
        self.assertIsNone(ps("what is in front of the drone?"))      # 'the drone' is the camera, not an object to find
        self.assertIsNone(ps("what is the time"))

    def test_yes_no_wording(self):
        from agentic_nav.ask import head_phrase, short_yes_no, yes_no_question
        self.assertEqual(yes_no_question("exit sign"), "Is there an exit sign in this image? Answer yes or no.")
        self.assertEqual(yes_no_question("red box"), "Is there a red box in this image? Answer yes or no.")
        self.assertEqual(short_yes_no("No. There"), "No.")                       # cut at max_tokens=3
        self.assertEqual(short_yes_no(" yes, there is"), "Yes.")
        self.assertEqual(head_phrase("backpack under the table"), "backpack")
        self.assertEqual(head_phrase("person farthest from the camera"), "person")

    def test_point_markup_is_removed_from_answers(self):
        txt = 'Counting the <points coords="1 1 036 667 2 099 606">chairs</points> shows a total of 2.'
        self.assertEqual(strip_point_markup(txt), "Counting the chairs shows a total of 2.")
        self.assertEqual(strip_point_markup('There is <points coords="1 1 030'), "There is")


class ParserCoverageTests(unittest.TestCase):
    """Phrasings found missing on 2026-11-12 (independent and blind question sets): each kind, and what must not
    turn into a navigation request."""

    def kinds(self, cases):
        for q, kind in cases:
            self.assertEqual(parse(q).kind, kind, q)

    def test_home(self):
        self.kinds([("go back to where you started", "home"), ("head back to base", "home"), ("return to launch", "home"),
                    ("RTL", "home"), ("RTH now", "home"), ("can you bring it back to the home position?", "home"),
                    ("fly back to where we took off from, the battery's getting low", "home"),
                    ("ok we're done, take it home", "home"), ("bring it back to the start position", "home"),
                    ("Could you land back at the home position?", "home")])
        self.assertNotEqual(parse("go back to where you started").kind, "goto")      # never 'point at where you started'

    def test_moves(self):
        cases = {"Could you move the drone forward by 1.5 metres?": {"forward_m": 1.5},
                 "lower the drone by 20 centimeters": {"up_m": -0.2},
                 "fwd 3m pls": {"forward_m": 3.0}, "go left 18 inches": {"left_m": 0.4572},
                 "turn left ninety": {"turn_deg": 90.0}, "do a 180": {"turn_deg": 180.0},
                 "rotate ccw 120": {"turn_deg": 120.0}, "rotate cw 30": {"turn_deg": -30.0},
                 "not forward, go backwards 1.5 m": {"forward_m": -1.5},
                 "I need you to rise about a metre so we clear the table": {"up_m": 1.0},
                 "rotate left a quarter turn": {"turn_deg": 90.0}}
        for q, want in cases.items():
            it = parse(q)
            self.assertEqual(it.kind, "move", q)
            for k, v in want.items():
                self.assertAlmostEqual(it.move[k], v, places=3, msg=q)
        it = parse("fly 4 m forward then turn left 90")
        self.assertEqual((it.kind, it.move["forward_m"]), ("move", 4.0))
        self.assertIn("first move", it.note)

    def test_moves_without_an_amount_ask_for_one(self):
        for q in ("fly forward", "descend", "move up a bit", "go higher", "back up a smidge, not too much",
                  "rotate a bit clockwise", "fly closer"):
            it = parse(q)
            self.assertEqual(it.kind, "clarify", q)                 # never a Molmo2 prose answer
            self.assertTrue(it.note, q)

    def test_path_checks(self):
        self.kinds([("what obstacles are in front of me?", "clear"), ("how far can I fly straight ahead?", "clear"),
                    ("path clear?", "clear"), ("before I fly forward 3 m, is the path clear?", "clear"),
                    ("CHECK IF ANYTHING IS DIRECTLY AHEAD", "clear"), ("Is there anything in our flight path right now?", "clear"),
                    ("could you check whether the route straight ahead is free?", "clear"),
                    ("is the path to the door clear?", "goto")])

    def test_locate(self):
        for q, t in (("is the white drone to my left or right?", "white drone"), ("how high up is the exit sign?", "exit sign"),
                     ("how close is the chair on the right?", "chair on the right"), ("which side is the tallest tree on?", "tallest tree"),
                     ("dont fly anywhere, just tell me where the exit sign is", "exit sign"),
                     ("tell me the bearing to the red car", "red car")):
            it = parse(q)
            self.assertEqual((it.kind, it.target), ("locate", t), q)

    def test_goto_anywhere_in_the_sentence(self):
        for q, t in (("how would you most efficiently dodge all obstacles and get to the second monitor on the left side "
                      "of the room", "second monitor on the left side of the room"),
                     ("where should I fly to get to the whiteboard?", "whiteboard"),
                     ("don't go to the chair, go to the whiteboard", "whiteboard"),
                     ("plot a course to the building entrance", "building entrance"),
                     ("fly forward to the door", "door")):
            it = parse(q)
            self.assertEqual((it.kind, it.target), ("goto", t), q)
        it = parse("set down beside the orange boxes")
        self.assertEqual((it.kind, it.target, it.land), ("goto", "orange boxes", True))

    def test_an_extracted_destination_keeps_the_question_qualifier(self):
        from agentic_nav.ask import with_qualifier
        q = "um the second monitor on the left side of the room, what is the optimal way"
        self.assertEqual(with_qualifier("second monitor", q), "second monitor on the left side of the room")
        self.assertEqual(with_qualifier("chair", "take me to the chair, then the table"), "chair")


class ModelReadingTests(unittest.TestCase):
    """The model's slot line, validated: only what the question says gets through."""

    def read(self, q, raw):
        from agentic_nav.ask import intent_from_reading
        return intent_from_reading(q, raw)

    def test_valid_lines(self):
        it = self.read("nudge forward six inches", "move: forward 6 in")
        self.assertEqual(it.kind, "move")
        self.assertAlmostEqual(it.move["forward_m"], 0.1524, places=4)
        self.assertEqual(self.read("ok so um go ahead like 10 feet", "move: forward 10 ft").move["forward_m"], 3.048)
        it = self.read("pls navgate to the green chair asap", "goto: green chair")
        self.assertEqual((it.kind, it.target, it.phrase), ("goto", "green chair", "green chair"))
        self.assertEqual(self.read("anything in front of us?", "clear:").kind, "clear")
        self.assertEqual(self.read("battery low, come back to where you launched", "home:").kind, "home")
        self.assertEqual(self.read("tiptoe over by the bins and put it down", "land: bins").land, True)

    def test_invented_slots_are_dropped(self):
        self.assertIsNone(self.read("go forward a bit", "move: forward 2 m"))            # 2 is not in the question
        self.assertIsNone(self.read("head over there", "goto: there"))                   # a pronoun
        self.assertIsNone(self.read("what is the optimal route?", "goto: office"))       # not words of the question
        self.assertIsNone(self.read("how many chairs are there", "ask:"))                # the rules' answer stands
        self.assertIsNone(self.read("turn 300", "move: turn left 300 deg"))             # beyond a half turn
        self.assertIsNone(self.read("x", "the drone should fly forward"))                # not a slot line
        self.assertEqual(self.read("route?", "clarify:").kind, "clarify")

    def test_attribute_questions_are_not_read_as_commands(self):
        from agentic_nav.ask import is_attribute_question as attr
        for q in ("is the door open or closed", "what kind of tree is the one on the right", "is there a person in the room?",
                  "what is the person doing?"):
            self.assertTrue(attr(q), q)
        for q in ("anything in front of us?", "nudge forward six inches", "where did the ball go"):
            self.assertFalse(attr(q), q)

    def test_the_pipeline_uses_a_valid_reading(self):
        """A question the rules miss, read by the (fake) server as a move: answered from the map, no image prompts."""
        posted = []

        class Resp:
            status_code = 200

            def __init__(self, text):
                self.text = text

            def json(self):
                return {"choices": [{"message": {"content": self.text}}]}

        class Session:
            def post(self, url, json=None, timeout=None):
                posted.append(json)
                return Resp("move: forward 6 in")

        backend = SimpleNamespace(session=Session(), url="http://x", model="Molmo2-ER",
                                  ask=lambda *a, **k: self.fail("no image prompt for a move"))
        a = Asker.__new__(Asker)
        a.cfg = load_config()
        req = SimpleNamespace(frame=SimpleNamespace(color=np.zeros((480, 640, 3), np.uint8), seq=1), pose=None, pose_gap_s=0.0)
        it = parse("nudge forward six inches")
        self.assertEqual(it.kind, "ask")
        out = a._pipeline(1, it, SimpleNamespace(backend=backend), req)
        self.assertEqual(out["reparsed"].kind, "move")
        self.assertAlmostEqual(out["reparsed"].move["forward_m"], 0.1524, places=4)
        self.assertEqual(posted[0]["structured_outputs"]["regex"][:5], "(goto")
        self.assertEqual(out["molmo"][0]["output"], "move: forward 6 in")


class RouteCommandTests(unittest.TestCase):
    def setUp(self):
        self.f = load_config().flight              # 0.5 m/s, 30 deg/s

    def test_l_shaped_path(self):
        # facing north at (0,0), 0.9 m up; path: 4 m north, then 3 m east; flight altitude 1.5; target further east
        st = route_commands((0, 0, 0.9), math.radians(90), [(0, 0), (0, 4), (3, 4)], 1.5, self.f,
                            face_xy=(4, 6), face_label="red box", end_text="Hold")
        self.assertEqual([s["kind"] for s in st], ["climb", "forward", "turn", "forward", "turn", "hold"])
        self.assertEqual(st[0]["text"], "Climb 0.6 m to 1.5 m")
        self.assertEqual(st[1]["text"], "Fly forward 4.0 m")
        self.assertEqual(st[2]["text"], "Turn right 90°")
        self.assertAlmostEqual(st[2]["dur_s"], 3.0, places=1)                   # 90 deg at 30 deg/s
        self.assertAlmostEqual(st[3]["dur_s"], 6.0, places=1)                   # 3 m at 0.5 m/s
        self.assertEqual(st[3]["setpoint"], {"x": 3.0, "y": 4.0, "z": 1.5, "yaw_deg": 0.0})
        self.assertTrue(st[4]["text"].startswith("Turn left 63°") and st[4]["text"].endswith("to face the red box"))
        self.assertAlmostEqual(st[5]["setpoint"]["yaw_deg"], math.degrees(math.atan2(2, 1)), places=0)

    def test_short_legs_are_flown_without_turning(self):
        st = route_commands((0, 0, 1.5), 0.0, [(0, 0), (-0.3, 0.2)], 1.5, self.f)
        self.assertEqual(st[0]["kind"], "move")
        self.assertEqual(st[0]["text"], "Move 0.30 m back, 0.20 m left")
        self.assertEqual(st[0]["setpoint"]["yaw_deg"], 0.0)


class CorridorTests(unittest.TestCase):
    def test_wall_ahead(self):
        cfg = load_config()
        n, res = 100, 0.1
        occ = np.zeros((n, n), bool)
        occ[:, 70] = True                                                       # a wall at y = 2.0 m (origin -5 m)
        known = np.zeros((n, n), bool)
        known[:, :60] = True                                                     # seen up to y = 1.0 m
        snap = GridSnapshot(0.0, np.array([-5.0, -5.0]), res, occ, known, (0.5, 2.3))
        cm = build_costmap(snap, cfg.planner)
        c = corridor_ahead(cm, (0.0, 0.0), math.radians(90), 0.9)
        self.assertAlmostEqual(c["free_m"], 1.1, delta=0.11)                     # 2.0 m wall face - 0.9 m keep-out
        self.assertAlmostEqual(c["unseen_from_m"], 1.0, delta=0.11)
        c = corridor_ahead(cm, (0.0, 0.0), 0.0, 0.9, max_m=4.0)                  # east: nothing in the way
        self.assertEqual(c["free_m"], 4.0)


class AnalysisTests(unittest.TestCase):
    def test_prompt_names_the_target_and_its_side(self):
        self.assertIn("the chair near the left of the image", analysis_prompt("chair", "left"))
        self.assertIn("Describe the chair and", analysis_prompt("chair"))

    def test_a_cut_off_answer_ends_on_a_whole_sentence(self):
        self.assertEqual(whole_sentences("One thing. Two things. And then th"), "One thing. Two things.")
        self.assertEqual(whole_sentences("no sentence end"), "no sentence end")

    def _pipeline(self, backend, verify="Yes.", u=100.0):
        a = Asker.__new__(Asker)
        a.cfg = load_config()
        sighting = SimpleNamespace(points_px=[(u, 50.0)], chosen=0, far_idx=None, text="<points>", model_ms=1.0)
        worker = SimpleNamespace(backend=backend, locate=lambda *args: sighting)
        req = SimpleNamespace(frame=SimpleNamespace(color=np.zeros((480, 640, 3), np.uint8), seq=1), pose=None, pose_gap_s=0.0)
        return a._pipeline(1, parse("how do I get to the chair"), worker, req)

    def test_the_description_is_asked_for_the_side_molmo2_pointed_at(self):
        calls = []

        def ask(image, q, max_tokens=96):
            calls.append((q, max_tokens))
            return {"text": "Yes." if q.startswith("Is there") else "A chair by a desk.", "timing": {"model_ms": 1}}
        out = self._pipeline(SimpleNamespace(ask=ask))
        self.assertEqual(out["analysis"], "A chair by a desk.")
        self.assertIn("near the left of the image", calls[1][0])
        self.assertEqual(calls[1][1], ANALYSIS_TOKENS)

    def test_a_failed_description_does_not_cost_the_route(self):
        def ask(image, q, max_tokens=96):
            if q.startswith("Is there"):
                return {"text": "Yes.", "timing": {"model_ms": 1}}
            raise RuntimeError("server went away")
        out = self._pipeline(SimpleNamespace(ask=ask))
        self.assertIsNone(out["analysis"])
        self.assertEqual(out["verify"], "Yes.")

    def test_a_rejected_target_gets_no_description(self):
        calls = []

        def ask(image, q, max_tokens=96):
            calls.append(q)
            return {"text": "No.", "timing": {"model_ms": 1}}
        out = self._pipeline(SimpleNamespace(ask=ask))
        self.assertEqual(len(calls), 1)
        self.assertNotIn("analysis", out)


class NoRouteExplanationTests(unittest.TestCase):
    def costmap(self, occ):
        cfg = load_config()
        known = np.ones(occ.shape, bool)
        return build_costmap(GridSnapshot(0.0, np.array([-5.0, -5.0]), 0.1, occ, known, (0.5, 2.3)), cfg.planner), cfg.planner

    def test_every_hover_spot_blocked(self):
        occ = np.zeros((100, 100), bool)
        occ[::5, ::5] = True                                                    # obstacles every 0.5 m everywhere
        cm, pc = self.costmap(occ)
        text = no_route_explanation(cm, (0.0, 0.0), 1.5, pc, target_xy=(0.0, 2.0), standoff=2.0)
        self.assertIn("anything from 0.5 to 2.3 m high", text)
        self.assertIn("must stay 0.90 m", text)
        self.assertIn("All 828 hover spots checked 2.0-6.5 m from it", text)

    def test_free_hover_spots_with_no_path(self):
        occ = np.zeros((100, 100), bool)
        occ[40:61, 40] = occ[40:61, 60] = occ[40, 40:61] = occ[60, 40:61] = True   # a closed box around the start
        cm, pc = self.costmap(occ)
        text = no_route_explanation(cm, (0.0, 0.0), 1.5, pc, target_xy=(0.0, 4.0), standoff=2.0)
        self.assertRegex(text, r"\d+ of the 828 hover spots .* are free, but (keep-out zones cut every one of them off|the ones the drone can reach are no closer)")

    def test_a_drone_parked_on_a_bench_is_explained_only_with_the_lidar_on_the_bench(self):
        occ = np.zeros((100, 100), bool)
        occ[52, 50] = True                                                      # 0.2 m from the drone
        cm, pc = self.costmap(occ)
        text = no_route_explanation(cm, (0.0, 0.0), 1.5, pc, bench_lidar=True)
        self.assertIn("inside its keep-out zone", text)
        self.assertIn("surface the parked drone stands on", text)
        self.assertNotIn("parked drone", no_route_explanation(cm, (0.0, 0.0), 1.5, pc, bench_lidar=False))


class _SlowAsk:
    def __init__(self):
        self.calls = []

    def info(self):
        return {"ready": True}

    def ask(self, image, q, max_crops=None, max_tokens=96):
        self.calls.append(q)
        time.sleep(0.25)
        return {"text": f"answer to {q}", "timing": {"model_ms": 250}}


class WorkerPriorityTests(unittest.TestCase):
    def test_operator_question_runs_next_and_mission_waits(self):
        cfg = load_config()
        got = []
        w = VlmWorker(_SlowAsk(), lambda: None, cfg.vlm, cfg.camera, on_result=lambda req, res: got.append(req.target))
        frame = SimpleNamespace(color=np.zeros((4, 4, 3), np.uint8), depth=np.zeros((4, 4), np.float32), seq=1,
                                stamp=time.time())
        req = lambda t, tag="mission": VlmRequest("ask", t, frame, None, 0.0, tag=tag)  # noqa: E731
        try:
            self.assertIs(w.submit(req("m1")), True)
            self.assertIs(w.submit(req("m2")), False)                           # busy: the mission retries later
            self.assertEqual(w.submit(req("op1", "console"), priority=True), "queued")
            self.assertEqual(w.submit(req("op2", "console"), priority=True), "queued")   # replaces op1
            self.assertIs(w.submit(req("m3")), False)                           # an operator question waits
            t_end = time.time() + 5
            while len(got) < 2 and time.time() < t_end:
                time.sleep(0.02)
            time.sleep(0.05)
            self.assertEqual(got, ["m1", "op2"])
            self.assertIs(w.submit(req("m4")), True)
        finally:
            w.stop()


def _box_distance(p, center, size):
    """Horizontal distance from point p to an axis-aligned box footprint."""
    d = np.maximum(np.abs(np.asarray(p[:2]) - np.asarray(center[:2])) - np.asarray(size[:2]) / 2, 0.0)
    return float(np.linalg.norm(d))


class RouteFromMapTests(unittest.TestCase):
    """The way to a goal as the console's answer gives it, from the map alone (Asker._route): the straight line when
    it keeps clear, else the direction and that SUPER plans the way round, nothing when no free space connects.
    (The answers end to end, with the removed Python simulator's rendered world and geometry stand-in for Molmo2,
    were SimulatorAnswerTests until 30 November 2026.)"""

    def route(self, occ, goal):
        from types import SimpleNamespace
        from agentic_nav.ask import Asker
        from agentic_nav.mapping import GridSnapshot
        cfg = load_config()
        cm = build_costmap(GridSnapshot(time.time(), np.array([-6.0, -6.0]), 0.1, occ, np.ones_like(occ), (0.5, 2.3)),
                           cfg.planner)
        asker = Asker.__new__(Asker)
        asker.s, asker.cfg = SimpleNamespace(safety=SimpleNamespace(home_xy=np.zeros(2))), cfg
        rec = {"notes": []}
        pose = Pose.from_xyz_yaw(time.time(), (0.0, 0.0, 1.5), math.radians(90))
        ok = asker._route(rec, cm, pose, np.asarray(goal, float), None, "goal", "Hold position", 1.5)
        return ok, rec

    def test_straight_blocked_and_cut_off(self):
        occ = np.zeros((120, 120), bool)
        ok, rec = self.route(occ, [0.0, 3.0])
        self.assertTrue(ok and rec["plan"]["straight"])
        self.assertIn("forward", [st["kind"] for st in rec["steps"]])
        occ[58:63, 73:78] = True                                       # a post on the straight line
        ok, rec = self.route(occ, [0.0, 3.5])
        self.assertTrue(ok)
        self.assertFalse(rec["plan"]["straight"])
        self.assertNotIn("forward", [st["kind"] for st in rec["steps"]])   # no command through the post
        self.assertTrue(any("SUPER" in n for n in rec["notes"]))
        occ[:, 73:78] = True                                           # a wall across: nothing connects
        ok, rec = self.route(occ, [0.0, 3.5])
        self.assertFalse(ok)
        self.assertFalse(rec["plan"]["ok"])


class MissionSeedTests(unittest.TestCase):
    def test_seed_starts_in_confirm(self):
        from tests.test_flight import _Api
        cfg = load_config()
        pose = Pose.from_xyz_yaw(time.time(), (0.0, 0.0, 1.0), 0.0)
        s = Sighting("chair", 5, time.time(), True, "ok", [(320.0, 240.0)], [3.0], [np.array([3.0, 0.0, 0.5])], chosen=0,
                     camera_xyz=np.array([0.2, 0.0, 0.95]), rays_w=[np.array([1.0, 0.0, 0.0])])
        m = Mission(MissionSpec(type="goto_object", target="chair"), cfg, _Api(), seed=s)
        m.tick(TickInput(time.time(), 0.1, pose, 0.0, None, 1.0, None, {"armed": False}))
        self.assertEqual(m.state, "CONFIRM")
        self.assertIs(m.cands[0], s)
        bad = Sighting("chair", 5, time.time(), False, "no depth", [(320.0, 240.0)], [None], [None])
        m = Mission(MissionSpec(type="goto_object", target="chair"), cfg, _Api(), seed=bad)
        m.tick(TickInput(time.time(), 0.1, pose, 0.0, None, 1.0, None, {"armed": False}))
        self.assertEqual(m.state, "SEARCH")


class ActionLogTests(unittest.TestCase):
    def test_one_row_per_phase_with_clear_verbs(self):
        pose = Pose.from_xyz_yaw(time.time(), (0.0, 0.0, 1.5), math.radians(90))
        log = actions.ActionLog()
        t0 = time.time()
        for k in range(30):                                                      # 30 ticks of one leg: 4.2 -> 1.3 m to go
            fly = Setpoint(np.array([0.0, 1.0, 1.5]), math.radians(90), "FOLLOW", "", remaining_m=4.2 - 0.1 * k)
            a = actions.describe(pose, fly, SafetyResult(fly, False, []), False, NullLink(), state="APPROACH")
            if k == 0:
                self.assertEqual(a["summary"], "Fly to target: fly 1.0 m forward (4.2 m to go)")
            log.offer("APPROACH", dict(a, t=t0 + 0.1 * k))
        hold = Setpoint(np.array([0.0, 0.0, 1.5]), math.radians(90), "HOLD", "aborted")
        b = actions.describe(pose, hold, SafetyResult(hold, False, []), False, NullLink(), state="ABORTED")
        self.assertEqual(b["summary"], "Stopped, holding: stay here")
        for _ in range(500):                                                     # a finished mission: one row, not 500
            log.offer("ABORTED", b)
        rows = log.recent()
        self.assertEqual(len(rows), 2)
        self.assertEqual((rows[0]["n"], rows[1]["n"]), (30, 500))
        self.assertAlmostEqual(rows[0]["t_end"] - rows[0]["t"], 2.9, places=1)
        self.assertEqual(rows[0]["phase"], "Fly to target: 4.2 → 1.3 m to go")   # the finished leg as a whole
        turn = Setpoint(np.array([0.0, 0.0, 1.5]), math.radians(60), "YAW_FIRST", "turning")
        c = actions.describe(pose, turn, SafetyResult(turn, False, []), False, NullLink(), state="SEARCH")
        self.assertEqual(c["summary"], "Search: turn right 30°")
        log.offer("SEARCH", c)
        self.assertEqual(log.recent()[-1]["phase"], "Search: turn right, up to 30°")


class _AskStack:
    """Enough of a stack for the console's /api/ask."""

    def __init__(self):
        self.asked = []
        self.asker = SimpleNamespace(public=lambda i: {"id": i, "status": "ok"} if i == 7 else None)

    def status(self):
        return {"ok": True}

    def preflight(self, system=None):
        return []

    def ask(self, question, **kw):
        self.asked.append((question, kw))
        return {"id": 7, "intent": "goto", "status": "pending"}


class ConsoleAskApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from agentic_nav.console import serve
        cls.stack = _AskStack()
        cls.port = 18095
        cls.httpd = serve(cls.stack, cls.port)

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def req(self, method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        c.request(method, path, body=None if body is None else json.dumps(body),
                  headers={"Content-Type": "application/json"} if body is not None else {})
        r = c.getresponse()
        out = (r.status, json.loads(r.read() or b"{}"))
        c.close()
        return out

    def test_ask(self):
        st, j = self.req("POST", "/api/ask", {"question": "how do I get to the chair?", "standoff_m": 2.5, "altitude_m": "1.2"})
        self.assertEqual((st, j["id"], j["intent"]), (202, 7, "goto"))
        self.assertEqual(self.stack.asked[-1], ("how do I get to the chair?", {"standoff_m": 2.5, "altitude_m": 1.2}))
        self.assertEqual(self.req("POST", "/api/ask", {"question": "x", "speed": 3})[0], 400)
        self.assertEqual(self.req("POST", "/api/ask", {"question": ""})[0], 400)
        self.assertEqual(self.req("POST", "/api/ask", {"question": "x", "altitude_m": "high"})[0], 400)
        self.assertEqual(self.req("GET", "/api/ask?id=7"), (200, {"id": 7, "status": "ok"}))
        self.assertEqual(self.req("GET", "/api/ask?id=8")[0], 404)


if __name__ == "__main__":
    unittest.main()
