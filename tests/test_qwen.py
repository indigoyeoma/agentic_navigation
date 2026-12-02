"""Qwen as the model (agentic_nav/qwen.py): reply parsing, the grammars, and the requests the agent makes,
against a stand-in for the llama.cpp server. The live server is checked by scripts/qwen_check.py.

    venv/bin/python -m unittest tests.test_qwen
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentic_nav.agent.policy import TOOLS, MolmoPolicy, TurnContext  # noqa: E402
from agentic_nav.agent.tools import View  # noqa: E402
from agentic_nav.config import load_config  # noqa: E402
from agentic_nav.qwen import (POINT_GRAMMAR, QwenBackend, QwenPolicy, QwenUnavailable, choice_grammar,  # noqa: E402
                              parse_point)
from agentic_nav.vlm import make_backend, make_policy  # noqa: E402


class Reply:
    def __init__(self, body, status=200):
        self._body, self.status_code, self.text = body, status, json.dumps(body)

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code != 200:
            raise RuntimeError(self.status_code)


class FakeServer:
    """Stands in for requests.Session: answers /v1/models, and each chat request with the next scripted text."""

    def __init__(self, answers=()):
        self.answers, self.bodies = list(answers), []

    def get(self, url, timeout=None):
        return Reply({"data": [{"id": "qwen3.8-27b"}]})

    def post(self, url, json=None, timeout=None):
        self.bodies.append(json)
        text = self.answers.pop(0)
        if isinstance(text, Exception):
            raise text
        return Reply({"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                      "usage": {"prompt_tokens": 380, "completion_tokens": 8},
                      "timings": {"prompt_ms": 2400.0, "predicted_per_token_ms": 128.0}})


def backend(answers=()):
    b = QwenBackend("http://127.0.0.1:1")
    b.session = FakeServer(answers)
    return b


IMG = np.zeros((480, 640, 3), np.uint8)


class ParsingTests(unittest.TestCase):
    def test_points_are_thousandths_of_the_image(self):
        self.assertEqual(parse_point("500,500", 640, 480), (320.0, 240.0))
        self.assertEqual(parse_point(" 0 , 1000 ", 640, 480), (0.0, 479.0))        # kept inside the image
        self.assertEqual(parse_point("1000,0", 640, 480), (639.0, 0.0))

    def test_anything_else_is_no_point(self):
        for text in ("none", "", None, "1001,5", "12", "a,b", "3,4,5", "{\"x\": 1}"):
            self.assertIsNone(parse_point(text, 640, 480), text)

    def test_choice_grammar(self):
        self.assertEqual(choice_grammar(["yes", "no"]), 'root ::= "yes" | "no"\n')
        self.assertIn('"say \\"hi\\""', choice_grammar(['say "hi"']))


class BackendTests(unittest.TestCase):
    def test_point_asks_with_the_grammar_and_returns_pixels(self):
        b = backend(["619,814"])
        r = b.point(IMG, "red box", mode="fast", max_crops=2)
        self.assertEqual(len(r["points"]), 1)
        self.assertAlmostEqual(r["points"][0]["x"], 396.16, places=2)
        self.assertAlmostEqual(r["points"][0]["y"], 390.72, places=2)
        body = b.session.bodies[0]
        self.assertEqual(body["grammar"], POINT_GRAMMAR)
        self.assertEqual(body["temperature"], 0.0)
        kinds = [p["type"] for p in body["messages"][0]["content"]]
        self.assertEqual(kinds, ["image_url", "text"])
        self.assertIn("red box", body["messages"][0]["content"][1]["text"])
        self.assertTrue(body["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_not_seen_is_no_point(self):
        r = backend(["none"]).point(IMG, "purple bicycle")
        self.assertEqual(r["points"], [])
        self.assertEqual(r["text"], "none")

    def test_ask_returns_the_text(self):
        r = backend(["Yes."]).ask(IMG, "Is there a red box in this image?", max_tokens=8)
        self.assertEqual(r["text"], "Yes.")
        self.assertIn("model_ms", r["timing"])

    def test_a_server_that_is_gone_says_so(self):
        b = backend()
        b.session.get = lambda *a, **k: (_ for _ in ()).throw(ConnectionError("refused"))
        self.assertFalse(b.info()["ready"])
        self.assertIn("scripts/qwen_server.sh", b.info()["error"])        # this project's own starter
        with self.assertRaises(QwenUnavailable):
            b.point(IMG, "anything")

    def test_the_config_selects_the_backend(self):
        self.assertEqual(load_config().vlm.backend, "qwen")
        b = make_backend(load_config().vlm)
        self.assertIsInstance(b, QwenBackend)
        self.assertEqual(b.url, "http://127.0.0.1:8082")
        self.assertIsInstance(make_policy(b), QwenPolicy)
        self.assertIsNone(make_policy(None))
        with self.assertRaises(ValueError):
            load_config(overrides=["vlm.backend=other"])


class PolicyTests(unittest.TestCase):
    def ctx(self, **kw):
        views = {k: View(k, IMG, np.zeros((480, 640), np.float32), None, None, 0.0) for k in "AB"}
        base = dict(instruction="Fly to the red box.", image=np.zeros((776, 1440, 3), np.uint8), tiles=["VIEW A", "MAP"],
                    views=views, tools=tuple(t for t in TOOLS if t != "look"), step=1, max_steps=14, done_lines=[],
                    turn_lines=[], n_nodes=1, max_step_m=3.0, words={"A": "ahead", "B": "left"})
        base.update(kw)
        return TurnContext(**base)

    def test_a_turn_is_a_json_tool_choice_then_a_point(self):
        b = backend([json.dumps({"thought": "the red box is ahead", "tool": "move_to", "view": "A", "target": "red box",
                                 "node": 0}), "619,814"])
        turn = QwenPolicy(b).turn(self.ctx())
        self.assertIsNone(turn.error)
        self.assertEqual((turn.tool, turn.view, turn.target), ("move_to", "A", "red box"))
        self.assertEqual(len(turn.points), 1)
        decide, point = b.session.bodies
        schema = decide["response_format"]["json_schema"]["schema"]
        self.assertEqual(schema["properties"]["thought"]["maxLength"], QwenPolicy.THOUGHT_CHARS)
        import base64
        import cv2
        jpg = base64.b64decode(decide["messages"][0]["content"][0]["image_url"]["url"].split(",", 1)[1])
        sent = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(sent.shape[1], QwenPolicy.DECIDE_WIDTH_PX)    # the 1440 px decision image, shrunk
        self.assertNotIn("look", schema["properties"]["tool"]["enum"])
        self.assertNotIn("structured_outputs", decide)                 # vLLM's; the llama.cpp server ignores it
        self.assertEqual(point["grammar"], POINT_GRAMMAR)

    def test_not_seen_in_the_named_view_looks_in_the_others(self):
        b = backend([json.dumps({"thought": "t", "tool": "move_to", "view": "A", "target": "red box", "node": 0}),
                     "none", "100,900"])
        turn = QwenPolicy(b).turn(self.ctx())
        self.assertEqual((turn.view, turn.view_asked), ("B", "A"))
        self.assertEqual(len(turn.points), 1)

    def test_the_stop_check_is_a_yes_no_grammar(self):
        b = backend(["no"])
        r = QwenPolicy(b).check_stop("Fly to the red box.", IMG, 8, [(1, "move_to(A, 'red box'): flew 2.0 m")])
        self.assertFalse(r["yes"])
        self.assertEqual(b.session.bodies[0]["grammar"], 'root ::= "yes" | "no"\n')
        self.assertEqual(b.session.bodies[0]["max_tokens"], 4)

    def test_a_closed_choice_on_text(self):
        b = backend(["goto_object"])
        self.assertEqual(QwenPolicy(b).choose("Which skill?", ["goto_object", "survey"]), "goto_object")
        self.assertIsInstance(b.session.bodies[0]["messages"][0]["content"], str)
        self.assertIsNone(QwenPolicy(backend(["something else"])).choose("Which skill?", ["goto_object", "survey"]))

    def test_qwen_policy_is_a_molmo_policy_to_the_mission(self):
        self.assertTrue(issubclass(QwenPolicy, MolmoPolicy))


if __name__ == "__main__":
    unittest.main()
