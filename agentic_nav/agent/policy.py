"""The model's side of a turn: choose a tool, then point.

AgenticNav's model returns move_to(view, u, v) in one reply. Molmo2-ER is a pointing model: asked to
"Point to the doorway" it marks the pixel in its own notation, at full image resolution, which is what it
was trained for; asked for coordinates inside JSON it is on its own. So a turn is two requests:

  1. decide   one image (views + map [+ recalled view]) and the instruction, the tool list and the history;
              the reply is JSON constrained by the server to {thought, tool, view, target, node} (the thought
              comes first, so the choice is made after the reasoning, and can only be a listed tool);
  2. point    for move_to and query_depth: "Point to the <target>" on the chosen view alone.

The pixel then goes to the deterministic tools. Requests never carry logprobs or repetition penalties (both
have broken the Molmo2 server).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np

from .tools import LOOK_DIRS, VIEW_NAMES

TOOLS = ("move_to", "query_depth", "recall", "look", "stop")
TOOL_HELP = {
    "move_to": ('move_to: fly up to {max_step:.0f} m toward something you can see. Give the view and the target '
                '(what to fly toward: an object, a doorway, a patch of open floor).'),
    "query_depth": ("query_depth: measure how far something you can see is, and whether flying toward it is "
                    "possible. Give the view and the target. Nothing moves."),
    "recall": "recall: look again at a view taken at an earlier place (numbered on the MAP, 1 to {places}). Give the "
              "place number as node, and the view.",
    "look": "look: turn to see another direction. Give view B (left), C (behind) or D (right).",
    "stop": "stop: everything the instruction asks is done and the drone is where it should end (the lines under "
            "'Done so far' say how close the last move brought it).",
}


@dataclass
class TurnContext:
    """Everything one turn needs (built by the mission, read on the model's thread)."""
    instruction: str
    image: np.ndarray                 # the mosaic
    tiles: list                       # its tile labels
    views: dict                       # name -> tools.View (full resolution, for pointing)
    tools: tuple                      # the tools offered this turn
    step: int
    max_steps: int
    done_lines: list                  # earlier steps, one line each
    turn_lines: list                  # this step's tool results so far
    n_nodes: int
    max_step_m: float
    words: dict = field(default_factory=dict)        # view name -> "ahead", "left", ...
    view_crops: int = 8
    point_crops: int = 0
    point_mode: str = "fast"


@dataclass
class Turn:
    tool: str = ""
    view: str = "A"
    target: str = ""
    node: int = 0
    thought: str = ""
    points: list = field(default_factory=list)       # pixels of the chosen view (move_to, query_depth)
    raw: str = ""
    error: str | None = None
    decide_ms: float = 0.0
    point_ms: float = 0.0
    prompt_tokens: int | None = None
    reached_by_place: bool = False                   # the target was found only as "a place to fly to reach it"
    view_asked: str | None = None                    # the view the model named, when the target was found in another

    def as_dict(self):
        return {"tool": self.tool, "view": self.view, "target": self.target, "node": self.node,
                "thought": self.thought, "points": [[round(float(u), 1), round(float(v), 1)] for u, v in self.points],
                "error": self.error, "decide_ms": round(self.decide_ms), "point_ms": round(self.point_ms),
                "reached_by_place": self.reached_by_place, "view_asked": self.view_asked,
                "prompt_tokens": self.prompt_tokens}


NONE_WORDS = ("none", "nothing", "n/a", "na", "null", "-", "no target", "")


def decision_schema(tools, views, n_nodes: int) -> dict:
    # target has a minimum length: with an empty target allowed the model chose move_to without one in 5 of 76
    # turns (2026-11-13). The server enforces minLength (it writes "none" for the tools that take no target).
    return {"type": "object",
            "properties": {"thought": {"type": "string"},
                           "tool": {"type": "string", "enum": list(tools)},
                           "view": {"type": "string", "enum": list(views)},
                           "target": {"type": "string", "minLength": 1, "maxLength": 60},
                           "node": {"type": "integer", "minimum": 0, "maximum": max(1, int(n_nodes))}},
            "required": ["thought", "tool", "view", "target", "node"], "additionalProperties": False}


def build_prompt(ctx: TurnContext) -> str:
    names = [k for k in VIEW_NAMES if k in ctx.views]
    seen = ", ".join(f"VIEW {k} (camera {ctx.words.get(k, 'ahead')})" for k in names)
    lines = [f'You fly a small drone. Follow this instruction: "{ctx.instruction}"', "",
             f"The image shows {seen} and MAP: a top view with the drone as a red arrow pointing where view A looks, "
             "obstacles black, unexplored grey, places already visited as numbered dots."]
    if any(t.startswith("RECALL") for t in ctx.tiles):
        lines.append("It also shows RECALL, the earlier view you asked for.")
    lines += ["", "Choose ONE tool:"]
    lines += ["- " + TOOL_HELP[t].format(max_step=ctx.max_step_m, places=ctx.n_nodes) for t in TOOLS if t in ctx.tools]
    lines += ["", f"Step {ctx.step} of at most {ctx.max_steps}."]
    if ctx.done_lines:
        lines.append("Done so far:")
        lines += [f"{i}. {text}" for i, text in ctx.done_lines]
    if ctx.turn_lines:
        lines.append("In this step you already got:")
        lines += [f"- {text}" for text in ctx.turn_lines]
        lines.append("Do not repeat a call that was refused; choose differently.")
    lines += ["", f'The instruction again: "{ctx.instruction}"',
              'Reply with JSON: "thought" (one short sentence: what you see and what the instruction needs next), '
                  '"tool", "view", "target" (a few words naming what to point at; "none" if the tool takes none), '
                  '"node" (0 if unused).']
    return "\n".join(lines)


def stop_question(instruction: str, done_lines=()) -> str:
    """The closed question of the stop check. Wording measured on 8 labelled situations in the rendered worlds
    (2026-11-13): this one, with the moves listed, on the whole mosaic was right 7 times; without the moves 3;
    on the forward view alone 5. The answer follows the wording of the listed moves closely (agent/mission.py,
    _end_move, keeps to the wording that was measured)."""
    done = "; ".join(text for _i, text in done_lines) or "nothing yet"
    return (f'Task for a drone: "{instruction}"\nMoves made so far: {done}.\nThe image shows the camera views from '
            "where the drone is now. Is the task complete? Answer yes or no.")


def parse_decision(text: str, tools, views) -> Turn:
    """The model's JSON as a Turn; turn.error says what is wrong with it (the reply is then a wasted turn)."""
    turn = Turn(raw=text or "")
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        turn.error = "the reply was not valid JSON (cut off?)"
        return turn
    if not isinstance(data, dict):
        turn.error = "the reply was not a JSON object"
        return turn
    turn.thought = str(data.get("thought") or "").strip()[:300]
    turn.tool = str(data.get("tool") or "")
    turn.view = str(data.get("view") or "A")
    turn.target = " ".join(str(data.get("target") or "").split())[:80]
    try:
        turn.node = int(data.get("node") or 0)
    except (TypeError, ValueError):
        turn.node = 0
    if turn.tool not in tools:
        turn.error = f"{turn.tool!r} is not one of the tools ({', '.join(tools)})"
    elif turn.tool in ("move_to", "query_depth") and (turn.view not in views or turn.target.lower().strip(" .") in NONE_WORDS):
        turn.error = (f"{turn.tool} needs a view that is shown ({', '.join(views)}) and a target: write what to "
                      f"{'fly toward' if turn.tool == 'move_to' else 'measure'} in \"target\"")
    elif turn.tool == "look" and turn.view not in LOOK_DIRS:
        turn.error = "look needs view B (left), C (behind) or D (right)"
    return turn


def point_phrase(target: str) -> str:
    """The target as the object of "Point to the ...": no leading article."""
    t = target.strip().rstrip(".")
    low = t.lower()
    for art in ("the ", "a ", "an "):
        if low.startswith(art):
            return t[len(art):]
    return t


def reach_phrase(target: str) -> str:
    return f"place the drone should fly to in order to reach the {point_phrase(target)}"


class MolmoPolicy:
    """The two requests of a turn against the Molmo2 vLLM server (through the stack's backend object)."""

    def __init__(self, backend, timeout_s: float = 60.0):
        self.backend = backend
        self.timeout_s = timeout_s
        self.n_decide = self.n_point = 0

    # ---- raw requests ------------------------------------------------------------------------
    def _post(self, text: str, image, max_crops: int, max_tokens: int, extra: dict):
        b = self.backend
        part, _ = b._image_part(image, max_crops or None)
        body = {"model": b._model(), "max_tokens": int(max_tokens), "temperature": 0.0,
                "messages": [{"role": "user", "content": [{"type": "text", "text": text}, part]}], **extra}
        t0 = time.perf_counter()
        with b._lock:
            r = b.session.post(b.url + "/v1/chat/completions", json=body, timeout=self.timeout_s)
        ms = (time.perf_counter() - t0) * 1000
        if r.status_code != 200:
            raise RuntimeError(f"vLLM returned HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        choice = data["choices"][0]
        return choice["message"]["content"] or "", ms, (data.get("usage") or {}), choice.get("finish_reason")

    def decide(self, ctx: TurnContext) -> Turn:
        views = [k for k in VIEW_NAMES if k in ctx.views]
        schema = decision_schema(ctx.tools, views if "look" not in ctx.tools else ["A", *LOOK_DIRS], ctx.n_nodes)
        text, ms, usage, finish = self._post(
            build_prompt(ctx), ctx.image, ctx.view_crops, 160,
            {"response_format": {"type": "json_schema", "json_schema": {"name": "tool_call", "schema": schema}}})
        self.n_decide += 1
        turn = parse_decision(text, ctx.tools, views)
        turn.decide_ms, turn.prompt_tokens = ms, usage.get("prompt_tokens")
        return turn

    def point(self, image, target: str, crops: int = 0, mode: str = "fast"):
        r = self.backend.point(image, point_phrase(target), mode=mode, max_crops=crops or None)
        self.n_point += 1
        pts = [(float(p["x"]), float(p["y"])) for p in r.get("points", [])]
        return pts, float((r.get("timing") or {}).get("model_ms") or 0.0)

    # ---- the mission's two entry points -------------------------------------------------------
    def turn(self, ctx: TurnContext) -> Turn:
        turn = self.decide(ctx)
        if turn.error is None and turn.tool in ("move_to", "query_depth"):
            self.ground(ctx, turn)
        return turn

    def ground(self, ctx: TurnContext, turn: Turn) -> Turn:
        """The pixel of the turn's target. Pointing is the authority on where a thing is, not the view the
        tool choice named (made on the small tiles of the mosaic, it names the wrong view often enough):
          1. "Point to the <target>" in the view the model named;
          2. nothing there: the same in the other views, nearest first (the thing is where it is found);
          3. nowhere, and the tool is move_to: "the place the drone should fly to in order to reach the <target>"
             in the named view. Things Molmo2 does not see as such (measured: a doorway it is standing in) it
             still finds as a place to fly to. The mission accepts such a place only as open way."""
        names = [k for k in VIEW_NAMES if k in ctx.views]
        i = names.index(turn.view)
        order = [turn.view] + [names[(i + d) % len(names)] for k in range(1, len(names) // 2 + 1) for d in (k, -k)]
        for name in list(dict.fromkeys(order)):
            pts, ms = self.point(ctx.views[name].color, turn.target, ctx.point_crops, ctx.point_mode)
            turn.point_ms += ms
            if pts:
                if name != turn.view:
                    turn.view_asked, turn.view = turn.view, name
                turn.points = pts
                return turn
        if turn.tool == "move_to":
            turn.points, ms = self.point(ctx.views[turn.view].color, reach_phrase(turn.target), ctx.point_crops,
                                         ctx.point_mode)
            turn.point_ms += ms
            turn.reached_by_place = bool(turn.points)
        return turn

    def choose(self, question: str, options: list, timeout_s: float = 20.0) -> str | None:
        """A closed choice on text alone (no image): one of options, or None."""
        b = self.backend
        body = {"model": b._model(), "max_tokens": 8, "temperature": 0.0,
                "messages": [{"role": "user", "content": question}], "structured_outputs": {"choice": list(options)}}
        with b._lock:
            r = b.session.post(b.url + "/v1/chat/completions", json=body, timeout=timeout_s)
        if r.status_code != 200:
            raise RuntimeError(f"vLLM returned HTTP {r.status_code}: {r.text[:300]}")
        text = (r.json()["choices"][0]["message"]["content"] or "").strip()
        return text if text in options else None

    def check_stop(self, instruction: str, image, crops: int = 8, done_lines=()) -> dict:
        text, ms, _, _ = self._post(stop_question(instruction, done_lines), image, crops, 4,
                                    {"structured_outputs": {"choice": ["yes", "no"]}})
        answer = text.strip().lower()
        return {"yes": answer.startswith("yes"), "answer": answer, "ms": round(ms)}
