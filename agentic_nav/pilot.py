"""pilot: the model flies the drone the way a computer-use agent uses a computer (after PEAR, arXiv 2611.18562).

One model, no tools, no pointing step, no planner of its own. Each round:

    OBSERVE   the vehicle is still; the newest camera image and the vehicle pose AT THAT IMAGE'S TIME are taken,
              and a heading-up top view of this stack's voxel map around the drone is drawn (render_pilot_map)
    THINK     the model gets the two images, a short state text and the earlier rounds as text, reasons, then
              writes the next pose as JSON relative to the drone in those images:
                  {"thought": "...", "drone": {"x": m forward, "y": m left, "z": m up, "yaw": deg left}}
              or  {"thought": "...", "done": true, "why": "..."}
    MOVE      the pose, anchored at the image's pose (not where the vehicle is when the answer arrives), becomes a
              world goal flown by Track Fly's SUPER (super_goal.SuperGoalFlier): every setpoint still passes the
              reflex, this stack's gate and the link. A pose with no horizontal part is a turn in place (TURN).
    -> OBSERVE (the next round starts when the move has ended: arrived, blocked, refused or timed out)

What the model does not own: the step length (clamped to pilot.max_step_m; it is told), the geofence and altitude
band (a goal outside is refused; it is told why), the round and time budgets, every clearance (the gate and the
reflex), and the end on a malformed reply (one retry with the parse error, then hold and end) or an unreachable
server (hold and end). The model is never the safety layer.

Height: pilot.use_z is the one switch. Off (the default): z is parsed, recorded and ignored; the goal height is the
mission altitude. On: the goal height is the image-time height plus z (clamped to pilot.max_climb_m per move and
refused outside the geofence's altitude band). README, "The pilot mission", says what else 3-D needs.

Everything the model was given and wrote is kept, per round, under <run_dir>/pilot/ (the JPEG bytes sent, the
prompt, the raw reply, the parsed pose, the world goal, the outcome, seconds in the model) and in trace.jsonl.
"""
from __future__ import annotations

import base64
import json
import math
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .geometry import wrap_pi
from .mission import TERMINAL, Goal, Mission, MissionSpec

UNKNOWN, FREE, OCCUPIED = (150, 150, 150), (250, 250, 250), (25, 25, 25)


# ---------------------------------------------------------------------------------------------- the reply
@dataclass
class PoseCmd:
    x: float
    y: float
    z: float
    yaw_deg: float

    def as_dict(self):
        return {"x": round(self.x, 3), "y": round(self.y, 3), "z": round(self.z, 3), "yaw": round(self.yaw_deg, 1)}


@dataclass
class Reply:
    thought: str = ""
    pose: PoseCmd | None = None
    done: bool = False
    why: str = ""
    error: str | None = None
    raw: str = ""

    def as_dict(self):
        return {"thought": self.thought, "pose": None if self.pose is None else self.pose.as_dict(),
                "done": self.done, "why": self.why, "error": self.error}


def _num(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        if isinstance(v, str):
            try:
                v = float(v)
            except ValueError:
                raise ValueError(f'"{name}" must be a number, got {v!r}') from None
        else:
            raise ValueError(f'"{name}" must be a number, got {v!r}')
    v = float(v)
    if not math.isfinite(v):
        raise ValueError(f'"{name}" must be a finite number')
    return v


def _json_object(text: str):
    """The JSON object in a reply: the whole text, else the outermost {...} in it (a model writing free text first)."""
    t = (text or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", t).strip()
    try:
        return json.loads(t)
    except (TypeError, ValueError):
        pass
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        raise ValueError("no JSON object in the reply" + (" (it was cut off?)" if i >= 0 else ""))
    try:
        return json.loads(t[i:j + 1])
    except ValueError as exc:
        raise ValueError(f"the JSON in the reply is not valid ({exc.msg} at character {exc.pos})") from None


def parse_reply(text: str) -> Reply:
    """The model's answer as a Reply; reply.error says what is wrong with it (in words the model can act on)."""
    r = Reply(raw=text or "")
    try:
        data = _json_object(text)
    except ValueError as exc:
        r.error = str(exc)
        return r
    if not isinstance(data, dict):
        r.error = "the reply must be one JSON object"
        return r
    r.thought = " ".join(str(data.get("thought") or "").split())
    done, drone = data.get("done"), data.get("drone")
    if done is True and drone is not None:
        r.error = 'write either "drone" (the next pose) or "done": true, not both'
        return r
    if done is True:
        r.done, r.why = True, " ".join(str(data.get("why") or "").split())[:300]
        return r
    if not isinstance(drone, dict):
        r.error = 'the reply has no "drone" pose (an object with x, y, z, yaw) and is not "done": true'
        return r
    try:
        if "x" not in drone or "y" not in drone:
            raise ValueError('the "drone" pose needs at least "x" and "y"')
        x, y = _num(drone["x"], "x"), _num(drone["y"], "y")
        z = _num(drone.get("z", 0.0), "z")
        yaw = _num(drone.get("yaw", 0.0), "yaw")
    except ValueError as exc:
        r.error = str(exc)
        return r
    r.pose = PoseCmd(x, y, z, math.degrees(wrap_pi(math.radians(yaw))))
    return r


def reply_schema(thought_chars: int) -> dict:
    """The answer's form, enforced by the server (llama.cpp turns it into a grammar). The thought comes first."""
    thought = {"type": "string", "maxLength": int(thought_chars)} if thought_chars > 0 else {"type": "string"}
    num = {"type": "number"}
    return {"anyOf": [
        {"type": "object", "properties": {
            "thought": thought,
            "drone": {"type": "object", "properties": {"x": num, "y": num, "z": num, "yaw": num},
                      "required": ["x", "y", "z", "yaw"], "additionalProperties": False}},
         "required": ["thought", "drone"], "additionalProperties": False},
        {"type": "object", "properties": {"thought": thought, "done": {"type": "boolean", "enum": [True]},
                                          "why": {"type": "string", "maxLength": 200}},
         "required": ["thought", "done", "why"], "additionalProperties": False}]}


# ---------------------------------------------------------------------------------------------- pose -> goal
@dataclass
class Move:
    kind: str                       # move | turn
    xyz: np.ndarray                 # world goal (turn: where the vehicle was at the image)
    yaw: float                      # world heading to end with (rad)
    asked_m: float                  # horizontal length the model asked for
    length_m: float                 # ... after the clamp
    dz: float                       # height change used (0 with use_z off)
    notes: list = field(default_factory=list)
    refused: str | None = None

    def as_dict(self):
        return {"kind": self.kind, "xyz": [round(float(v), 3) for v in self.xyz],
                "yaw_deg": round(math.degrees(self.yaw), 1), "asked_m": round(self.asked_m, 2),
                "length_m": round(self.length_m, 2), "dz": round(self.dz, 2), "notes": list(self.notes),
                "refused": self.refused}


def pose_to_move(cmd: PoseCmd, anchor_xyz, anchor_yaw: float, alt: float, pc, fence=None) -> Move:
    """The model's pose (x forward, y left, z up, yaw left; relative to the drone at the image) as a world goal.
    anchor_*: the vehicle pose when the image was taken. alt: the mission altitude (the goal height with use_z off).
    fence: (min_alt_m, max_alt_m) for use_z."""
    a = np.asarray(anchor_xyz, float)
    asked = math.hypot(cmd.x, cmd.y)
    x, y, notes = cmd.x, cmd.y, []
    if asked > pc.max_step_m:
        k = pc.max_step_m / asked
        x, y = x * k, y * k
        notes.append(f"shortened from {asked:.1f} m to {pc.max_step_m:.1f} m (the longest move)")
    c, s = math.cos(anchor_yaw), math.sin(anchor_yaw)
    gx, gy = a[0] + c * x - s * y, a[1] + s * x + c * y
    dz = 0.0
    if pc.use_z:
        dz = float(np.clip(cmd.z, -pc.max_climb_m, pc.max_climb_m))
        if abs(dz) < abs(cmd.z) - 1e-9:
            notes.append(f"height change shortened from {cmd.z:+.1f} m to {dz:+.1f} m")
        z = float(a[2] + dz)
    else:
        z = float(alt)
        if abs(cmd.z) > 0.05:
            notes.append(f"z {cmd.z:+.1f} m ignored (the height is held at {alt:.1f} m)")
    length = math.hypot(x, y)
    turn = length < pc.min_move_m and (not pc.use_z or abs(dz) < pc.min_move_m)
    if turn and asked > 1e-6:
        notes.append(f"{asked:.2f} m is less than the shortest move ({pc.min_move_m:.2f} m): turned in place")
    yaw = wrap_pi(anchor_yaw + math.radians(cmd.yaw_deg))
    m = Move("turn" if turn else "move", np.array([a[0], a[1], z]) if turn else np.array([gx, gy, z]), yaw,
             asked, 0.0 if turn else length, dz, notes)
    if pc.use_z and fence is not None and not turn and not (fence[0] <= z <= fence[1]):
        m.refused = (f"the goal height {z:.1f} m is outside the allowed band {fence[0]:.1f}..{fence[1]:.1f} m")
    return m


def check_move(m: Move, home_xy, fence_radius_m: float, margin_m: float, costmap=None,
               clearance_m: float | None = None) -> str | None:
    """Why the goal is not flown (None: it may be). The geofence, then this stack's map: a goal in the costmap's
    forbidden zone (closer than clearance_m, the planner's robot radius + margin, to a mapped obstacle)."""
    if m.refused or m.kind == "turn":
        return m.refused
    if home_xy is not None:
        r = float(np.linalg.norm(m.xyz[:2] - np.asarray(home_xy, float)))
        if r > fence_radius_m - margin_m:
            return (f"the goal would be {r:.1f} m from the start, outside the geofence (stay within "
                    f"{fence_radius_m - margin_m:.1f} m of the start)")
    if costmap is not None:
        snap = costmap.snap
        ij = snap.world_to_cell(m.xyz[:2][None, :])[0]
        if snap.inside(ij) and costmap.lethal[ij[0], ij[1]]:
            # (the first Gazebo run on the reference scene read a missing attribute here and said "inside an
            # obstacle" for every goal 0.65 m from the block: the model could not tell how much closer was allowed)
            d = float(costmap.dist_m[ij[0], ij[1]])
            need = f"; goals must be at least {clearance_m:.1f} m from obstacles" if clearance_m else ""
            return (f"the goal is {'inside an obstacle' if d <= snap.resolution else f'only {d:.1f} m from an obstacle'}"
                    f" on the map{need}")
    return None


# ---------------------------------------------------------------------------------------------- the map image
def render_pilot_map(snap, xy, yaw: float, px: int = 448, span_m: float = 16.0, home_xy=None,
                     fence_radius_m: float | None = None, trail=()) -> np.ndarray:
    """A heading-up top view (RGB, px x px) of the flight band around the drone: the drone's forward is up and its
    left is left, so "x forward / y left" reads straight off the picture. Black = obstacle, white = seen free, grey =
    not seen; rings every 2 m labelled in metres, the forward (x) and left (y) axes with ticks, the geofence (red
    circle) and where the drone has been (blue). Nothing about where to go. snap: mapping.GridSnapshot or None."""
    k = px / span_m
    c, s = math.cos(yaw), math.sin(yaw)
    cx = cy = px / 2.0
    x0, y0 = float(xy[0]), float(xy[1])

    def to_px(w):
        dx, dy = float(w[0]) - x0, float(w[1]) - y0
        fwd, left = dx * c + dy * s, -dx * s + dy * c
        return int(round(cx - left * k)), int(round(cy - fwd * k))

    if snap is not None:
        grid = np.empty(snap.occupied.shape[::-1] + (3,), np.uint8)
        grid[:] = UNKNOWN
        grid[snap.known.T] = FREE
        grid[snap.occupied.T] = OCCUPIED
        res, (ox, oy) = snap.resolution, snap.origin_xy
        ax, ay = ox + 0.5 * res - x0, oy + 0.5 * res - y0
        M = np.array([[k * s * res, -k * c * res, cx + k * s * ax - k * c * ay],
                      [-k * c * res, -k * s * res, cy - k * c * ax - k * s * ay]], np.float64)
        img = cv2.warpAffine(grid, M, (px, px), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                             borderValue=UNKNOWN)
    else:
        img = np.full((px, px, 3), UNKNOWN, np.uint8)
    obstacle = (img == np.array(OCCUPIED, np.uint8)).all(axis=2)
    ring_col, text_col = (90, 140, 200), (20, 60, 150)
    for r_m in range(2, int(span_m / 2 * 1.42) + 1, 2):
        cv2.circle(img, (int(cx), int(cy)), int(round(r_m * k)), ring_col, 1, cv2.LINE_AA)
    cv2.line(img, (int(cx), 0), (int(cx), px), ring_col, 1)
    cv2.line(img, (0, int(cy)), (px, int(cy)), ring_col, 1)
    if home_xy is not None and fence_radius_m:
        h = to_px(home_xy)
        cv2.circle(img, h, int(round(fence_radius_m * k)), (220, 30, 30), 2, cv2.LINE_AA)
        cv2.drawMarker(img, h, (220, 30, 30), cv2.MARKER_CROSS, 12, 2)
        # labelled: in the first run toward the person the model took the bare cross for the person (1 December)
        if 0 <= h[0] < px and 0 <= h[1] < px:
            cv2.putText(img, "START", (h[0] + 7, h[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 3,
                        cv2.LINE_AA)
            cv2.putText(img, "START", (h[0] + 7, h[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 30, 30), 1,
                        cv2.LINE_AA)
    pts = [to_px(q) for q in trail]
    for a, b in zip(pts, pts[1:]):
        cv2.line(img, a, b, (40, 90, 230), 2, cv2.LINE_AA)
    img[obstacle] = OCCUPIED                      # nothing drawn may hide an obstacle
    tri = np.array([[cx, cy - 12], [cx - 8, cy + 8], [cx + 8, cy + 8]], np.int32)
    cv2.fillPoly(img, [tri], (230, 30, 30), cv2.LINE_AA)
    # the scale on the image's edges (never over the map's middle): x on the left edge, y on the bottom edge
    f = cv2.FONT_HERSHEY_SIMPLEX

    def label(text, u, v, col=text_col):
        (tw, th), _ = cv2.getTextSize(text, f, 0.4, 1)
        u = int(min(max(u, 1), px - tw - 2))
        cv2.rectangle(img, (u - 1, v - th - 2), (u + tw + 1, v + 2), (255, 255, 255), -1)
        cv2.putText(img, text, (u, v), f, 0.4, col, 1, cv2.LINE_AA)
    for r_m in range(-int(span_m / 2) + 2, int(span_m / 2), 2):
        d = int(round(r_m * k))
        label(f"x{r_m:+d}" if r_m else "x 0", 1, int(cy) - d + 4)
        label(f"y{r_m:+d}" if r_m else "y 0", int(cx) - d - 10, px - 4)
    label("FORWARD = +x (up)", int(cx) - 58, 13, (150, 20, 20))
    label("LEFT = +y", 40, int(cy) - 8, (150, 20, 20))
    return img


def draw_written_pose(map_img: np.ndarray, cmd: PoseCmd | None, move: Move | None, span_m: float) -> np.ndarray:
    """For the console and the trace (never sent to the model): the pose the model wrote, on the map it was given."""
    img = map_img.copy()
    px = img.shape[0]
    k = px / span_m
    cx = cy = px / 2.0
    if cmd is None:
        return img
    tip = (int(round(cx - cmd.y * k)), int(round(cy - cmd.x * k)))
    cv2.arrowedLine(img, (int(cx), int(cy)), tip, (255, 140, 0), 2, cv2.LINE_AA, tipLength=0.08)
    if move is not None and move.length_m + 1e-6 < move.asked_m and move.kind == "move":
        q = move.length_m / max(move.asked_m, 1e-9)
        cut = (int(round(cx - cmd.y * q * k)), int(round(cy - cmd.x * q * k)))
        cv2.circle(img, cut, 6, (0, 160, 60), 2, cv2.LINE_AA)
    a = math.radians(cmd.yaw_deg)
    end = (int(round(tip[0] - 18 * math.sin(a))), int(round(tip[1] - 18 * math.cos(a))))
    cv2.line(img, tip, end, (200, 0, 160), 3, cv2.LINE_AA)
    if move is not None and move.refused:
        cv2.drawMarker(img, tip, (220, 0, 0), cv2.MARKER_TILTED_CROSS, 18, 3)
    return img


# ---------------------------------------------------------------------------------------------- the prompt
def system_text(pc, alt: float, max_step_m: float, fence_radius_m: float) -> str:
    if pc.use_z:
        z_line = "z = metres up (negative = down), at most {:.1f} m per move".format(pc.max_climb_m)
    else:
        z_line = f"z = metres up; the height is held at {alt:.1f} m for now, so write z = 0"
    return "\n".join([
        "You are the pilot of a small quadcopter drone. You fly it the way a person plays a video game: you look at "
        "what the drone sees and decide where it goes next.",
        "Each round you get two pictures and some numbers:",
        "- CAMERA: the drone's front camera, now.",
        "- MAP: a top view of what the drone's sensors have mapped around it, turned so that the drone's front is "
        "up: the red triangle in the middle is the drone, up is forward (x), left is left (y). Black = obstacle, "
        "white = seen and free, grey = not seen yet. The rings are every 2 m around the drone; the numbers on the left "
        "edge are x and those on the bottom edge y, in metres. "
        f"The red circle is the geofence ({fence_radius_m:.0f} m around the start, the red cross labelled START): stay "
        "inside it. The blue line is where the drone has been. Nothing else is labelled: a person or a target is only "
        "an obstacle on the map, like anything else the sensors hit.",
        "- STATE: the drone's numbers, what happened to your last move, and your earlier rounds.",
        "First think, briefly: what you see, where the task wants the drone, and which way is free. Then write the "
        "drone's next pose, relative to the drone as it is in these pictures:",
        "  x = metres forward (negative = back), y = metres to the left (negative = right),",
        f"  {z_line},",
        "  yaw = degrees to turn, left positive (the heading to end with, relative to the heading now).",
        f"A move goes at most {max_step_m:.0f} m; a longer one is shortened; one shorter than {pc.min_move_m:.1f} m is "
        "a turn in place (x = 0, y = 0 turns in place). A controller "
        "flies the pose and keeps clear of obstacles and people on the way; a pose it will not fly is refused, and "
        "the next round tells you why. The camera sees only ahead: turn to look elsewhere.",
        'When the task is complete, write done instead of a pose.',
        'Answer with JSON only, the thought first: {"thought": "...", "drone": {"x": 0.0, "y": 0.0, "z": 0.0, '
        '"yaw": 0.0}} or {"thought": "...", "done": true, "why": "..."}.'])


def user_text(task: str, state_lines: list, history: list, round_no: int, max_rounds: int, time_left_s: float) -> str:
    lines = [f'TASK: "{task}"', f"Round {round_no} of at most {max_rounds}; {max(0, time_left_s):.0f} s left.",
             "STATE (when the pictures were taken):"]
    lines += [f"- {t}" for t in state_lines]
    if history:
        lines.append("EARLIER ROUNDS (oldest first):")
        lines += history
    lines.append("Think, then write the next pose (or done) as JSON.")
    return "\n".join(lines)


def direction_words(fwd: float, left: float) -> str:
    """'ahead', '40 deg to the left', 'behind, 20 deg to the right' for a point in the drone's frame."""
    a = math.degrees(math.atan2(left, fwd))
    if abs(a) <= 10:
        return "ahead"
    if abs(a) >= 170:
        return "behind"
    side = "left" if a > 0 else "right"
    if abs(a) <= 90:
        return f"{abs(a):.0f} deg to the {side}"
    return f"behind, {180 - abs(a):.0f} deg to the {side} of straight back"


# ---------------------------------------------------------------------------------------------- the model client
class PilotServerError(RuntimeError):
    """The model server cannot be reached (or answered with an error)."""


def jpeg_bytes(rgb: np.ndarray, quality: int = 90) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]), cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("could not encode an image")
    return buf.tobytes()


class PilotModel:
    """One chat request per answer against the Qwen llama.cpp server (OpenAI-compatible): a system message, then
    one user message with the two images and the text. The reply is constrained by the server to reply_schema()."""

    def __init__(self, backend, thought_chars: int = 400, timeout_s: float = 180.0, max_tokens: int | None = None):
        self.backend = backend
        self.thought_chars = int(thought_chars)
        self.timeout_s = float(timeout_s)
        self.max_tokens = int(max_tokens or (self.thought_chars // 2 + 120 if self.thought_chars > 0 else 600))

    def messages(self, system: str, user: str, images: list) -> list:
        parts = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}}
                 for b in images]
        return [{"role": "system", "content": system},
                {"role": "user", "content": [*parts, {"type": "text", "text": user}]}]

    def complete(self, messages: list) -> tuple[str, dict]:
        b = self.backend
        try:
            model = b._model()
        except Exception as exc:
            raise PilotServerError(str(exc)) from exc
        body = {"model": model, "max_tokens": self.max_tokens, "temperature": 0.0, "messages": messages,
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "pose", "schema": reply_schema(self.thought_chars)}}}
        t0 = time.perf_counter()
        try:
            with b._lock:
                r = b.session.post(b.url + "/v1/chat/completions", json=body, timeout=self.timeout_s)
        except Exception as exc:
            raise PilotServerError(f"{type(exc).__name__}: {exc}") from exc
        ms = (time.perf_counter() - t0) * 1000
        if r.status_code != 200:
            raise PilotServerError(f"the model server returned HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        usage, tm = data.get("usage") or {}, data.get("timings") or {}
        choice = data["choices"][0]
        return (choice["message"].get("content") or ""), {
            "ms": round(ms), "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "prompt_ms": tm.get("prompt_ms"), "predicted_ms": tm.get("predicted_ms"),
            "tokens_per_s": tm.get("predicted_per_second"), "finish": choice.get("finish_reason")}

    def answer(self, system: str, user: str, images: list) -> dict:
        """The round's answer with one retry on a reply that cannot be used: {"reply", "raws", "timings", "error"}.
        Raises PilotServerError when the server cannot be reached."""
        msgs = self.messages(system, user, images)
        raw, tm = self.complete(msgs)
        reply, raws, timings = parse_reply(raw), [raw], [tm]
        if reply.error is not None:
            msgs = msgs + [{"role": "assistant", "content": raw},
                           {"role": "user", "content": f"That reply could not be used: {reply.error}. Answer again "
                                                       "with JSON only, in the form given."}]
            raw, tm = self.complete(msgs)
            reply = parse_reply(raw)
            raws.append(raw)
            timings.append(tm)
        return {"reply": reply, "raws": raws, "timings": timings}


# ---------------------------------------------------------------------------------------------- the mission
def _fmt_pose(p: PoseCmd) -> str:
    return f"x {p.x:+.1f} y {p.y:+.1f} z {p.z:+.1f} yaw {p.yaw_deg:+.0f}"


class PilotMission(Mission):
    """type "pilot": see the module's docstring. api: the stack (pose_for, request_call, run_dir, parked, spine,
    last_safety, link, set_home)."""
    TYPES = ("pilot",)
    SUPER_STATES = ("MOVE",)

    def __init__(self, spec: MissionSpec, cfg, api, model=None):
        super().__init__(spec, cfg, api)
        self.task = " ".join(spec.instruction.split())
        if not self.task:
            raise ValueError("a pilot mission needs the task (--instruction)")
        self.p = cfg.pilot
        self.model = model if model is not None else api.pilot_model()
        if self.model is None:
            raise ValueError("a pilot mission needs the model server (Qwen)")
        self.round = 0                        # rounds asked (each model answer is one)
        self.rounds: list[dict] = []          # every round, for the console and the trace
        self.images: dict = {}                # round -> {"camera": jpeg, "map": jpeg, "pose_on_map": jpeg}
        self.cur: dict | None = None          # the round being asked / flown
        self.anchor = None                    # (xyz, yaw, stamp) of the image of the round being asked
        self.last_outcome = "none yet (this is the first round)"
        self.trail: list = []
        self.start_yaw_ref = None
        self.observe_t = None
        self.still_since = None
        self.prev_pose = None
        self.move: Move | None = None
        self.move_t0 = None
        self.move_xy0 = None
        self.turn_t0 = None
        self.holds = {}
        self.path_m = 0.0
        self.stats = {"model_s": [], "prompt_tokens": [], "completion_tokens": [], "retries": 0, "refused": 0}
        self.trace_dir = None
        rd = getattr(api, "run_dir", None)
        if rd is not None and self.p.save_trace:
            self.trace_dir = Path(rd) / "pilot"
            self.trace_dir.mkdir(parents=True, exist_ok=True)
        self._io_lock = threading.Lock()

    # ------------------------------------------------------------------ helpers
    def _hold_alt(self):
        return self.alt

    def _left_s(self) -> float:
        return self.p.mission_timeout_s - (time.time() - self.t_start)

    def _write(self, name: str, data: bytes | str):
        if self.trace_dir is None:
            return
        try:
            (self.trace_dir / name).write_bytes(data if isinstance(data, bytes) else data.encode())
        except OSError as exc:
            self.event("pilot", f"trace not written ({name}): {exc}")

    def _append_trace(self, rec: dict):
        if self.trace_dir is None:
            return
        from . import durable
        with self._io_lock:
            try:
                with open(self.trace_dir / "trace.jsonl", "a") as f:
                    f.write(json.dumps(rec, default=_plain) + "\n")
                    f.flush()
                durable.write_json(self.trace_dir / f"round_{rec['round']:03d}.json", rec)
            except OSError as exc:
                self.event("pilot", f"trace not written: {exc}")

    def _speed(self, inp) -> float:
        p = inp.pose
        prev, self.prev_pose = self.prev_pose, (p.stamp, p.t.copy(), p.yaw)
        if prev is None or p.stamp - prev[0] <= 1e-3:
            return getattr(self, "_last_speed", 0.0)
        dt = p.stamp - prev[0]
        v = float(np.linalg.norm(p.t[:2] - prev[1][:2])) / dt
        w = abs(wrap_pi(p.yaw - prev[2])) / dt
        self._last_speed = max(v, w * 0.5)               # a turn at 0.2 rad/s counts as 0.1 m/s
        return self._last_speed

    # ------------------------------------------------------------------ flow
    def _begin_main(self, inp):
        self.start_yaw_ref = inp.pose.yaw
        self.trail = [inp.pose.t[:2].copy()]
        self._new_round(inp)

    def _new_round(self, inp):
        if self.round >= self.p.max_rounds:
            self.abort(f"the {self.p.max_rounds}-round budget was used up without the model writing done")
            return
        if self._left_s() <= 0:
            self.abort(f"the {self.p.mission_timeout_s:.0f} s time budget was used up without the model writing done")
            return
        self.observe_t, self.still_since, self.cur, self.anchor = time.time(), None, None, None
        self._to("OBSERVE", f"round {self.round + 1}")

    def _budget_check(self) -> bool:
        if self._left_s() <= 0:
            self.abort(f"the {self.p.mission_timeout_s:.0f} s time budget was used up without the model writing done")
            return False
        return True

    # ---------------------------------------------------------------- OBSERVE
    def _tick_observe(self, inp, _):
        sp = self._hold(inp, "looking")
        if not self._budget_check():
            return sp
        now = time.time()
        v = self._speed(inp)
        parked = self._parked()
        if parked or v <= self.p.still_m_s:
            self.still_since = self.still_since or now
        else:
            self.still_since = None
        settled = self.still_since is not None and now - self.still_since >= self.p.settle_s
        timed_out = now - self.observe_t > self.p.observe_timeout_s
        f = inp.frame
        if f is None or inp.frame_age > 1.0:
            if timed_out:
                self.abort("no camera image to look at")
            return sp
        if not timed_out and not (settled and f.stamp >= self.still_since):
            return sp
        if inp.costmap is None and not timed_out:
            return sp                       # no map yet (the mission just started): the MAP would be all grey
            # (seen in the first Gazebo run, 1 December 2026); after observe_timeout_s it is sent as it is
        pose, _gap = self.api.pose_for(f)
        if pose is None:
            if now - self.observe_t > 2 * self.p.observe_timeout_s:
                self.abort("no vehicle pose for the camera image")
            return sp
        self._submit(inp, f, pose, moving=None if settled else v)
        return sp

    def _observation(self, inp, f, pose, moving):
        """(camera RGB, map RGB, state lines): what a pilot looks at. Only this stack's own inputs: the frame, the
        vehicle pose at the frame's time, the voxel map's flight band, the geofence and the mission's own record."""
        pc, cfg = self.p, self.cfg
        cam = f.color
        if cam.shape[1] > pc.image_width_px:
            h = round(cam.shape[0] * pc.image_width_px / cam.shape[1])
            cam = cv2.resize(cam, (pc.image_width_px, h), interpolation=cv2.INTER_AREA)
        snap = inp.costmap.snap if inp.costmap is not None else None
        safety = getattr(self.api, "safety", None)
        home = safety.home_xy if (safety is not None and safety.anchored) else self.home_xy
        mp = render_pilot_map(snap, pose.t[:2], pose.yaw, pc.map_px, pc.map_span_m, home, cfg.geofence.radius_m,
                              self.trail + [pose.t[:2]])
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        d = np.asarray(self.home_xy, float) - pose.t[:2]
        fwd, left = float(d[0] * c + d[1] * s), float(-d[0] * s + d[1] * c)
        dist = math.hypot(fwd, left)
        turned = math.degrees(wrap_pi(pose.yaw - self.start_yaw_ref))
        hd = "the same as at the start" if abs(turned) < 3 else (
            f"{abs(turned):.0f} deg {'left' if turned > 0 else 'right'} of the heading at the start")
        r_home = float(np.linalg.norm(pose.t[:2] - np.asarray(home, float))) if home is not None else dist
        speed = 0.0 if moving is None else moving
        lines = [f"height above the ground: {pose.t[2] - cfg.map.ground_z_m:.2f} m",
                 f"speed: {speed:.2f} m/s" + (" (still)" if moving is None else " (still moving: the pictures may be blurred)"),
                 f"heading: {hd}",
                 ("distance from the start: 0.0 m (at the start)" if dist < 0.2 else
                  f"distance from the start: {dist:.1f} m; the start is {direction_words(fwd, left)} "
                  f"(in your frame x {fwd:+.1f} m, y {left:+.1f} m)"),
                 f"flown so far: {self.path_m:.1f} m in {len(self.rounds)} round(s)",
                 f"geofence: stay within {cfg.geofence.radius_m - pc.fence_margin_m:.1f} m of the start "
                 f"(now {r_home:.1f} m)",
                 f"last move: {self.last_outcome}"]
        return cam, mp, lines

    def _history(self) -> list:
        out = []
        for r in self.rounds[-self.p.history_rounds:]:
            th = r.get("thought") or ""
            if len(th) > self.p.history_thought_chars:
                th = th[:self.p.history_thought_chars - 3].rstrip() + "..."
            what = ("done" if r.get("done") else (_fmt_pose(PoseCmd(**{("yaw_deg" if k == "yaw" else k): v
                                                                           for k, v in r["pose"].items()}))
                                                   if r.get("pose") else "no pose"))
            out.append(f'{r["round"]}. thought: "{th}" -> {what} -> {r.get("outcome") or "?"}')
        return out

    def _submit(self, inp, f, pose, moving):
        cam, mp, lines = self._observation(inp, f, pose, moving)
        n = self.round + 1
        system = system_text(self.p, self.alt, self.p.max_step_m, self.cfg.geofence.radius_m)
        user = user_text(self.task, lines, self._history(), n, self.p.max_rounds, self._left_s())
        model, q = self.model, self.p.jpeg_quality

        def run(_worker, _req):
            t0 = time.perf_counter()
            imgs = [jpeg_bytes(cam, q), jpeg_bytes(mp, q)]
            out = {"kind": "pilot_round", "ok": True, "round": n, "images": imgs, "system": system, "user": user,
                   "question": f"pilot round {n}", "done_t": None}
            try:
                got = model.answer(system, user, imgs)
                out.update(reply=got["reply"], raws=got["raws"], timings=got["timings"])
            except PilotServerError as exc:
                out["server_error"] = str(exc)
            except Exception as exc:                       # never let the worker fail a round silently
                out["server_error"] = f"{type(exc).__name__}: {exc}"
            out["model_s"] = round(time.perf_counter() - t0, 2)
            out["done_t"] = time.time()
            r = out.get("reply")
            out["answer"] = (out.get("server_error") or (r.error if r is not None and r.error else
                                                         (r.thought if r is not None else "")))
            return out
        if self.api.request_call(run, "pilot", f, f"pilot round {n}"):
            self.round = n
            self.waiting_vlm = True
            self.anchor = (pose.t.copy(), float(pose.yaw), float(f.stamp))
            self.cur = {"round": n, "t": round(time.time(), 2), "image_stamp": round(float(f.stamp), 3),
                        "anchor": {"xyz": [round(float(v), 3) for v in pose.t], "yaw_deg": round(math.degrees(pose.yaw), 1)},
                        "state": lines, "moving_m_s": None if moving is None else round(moving, 2)}
            self.images[n] = {"map_rgb": mp}
            self._to("THINK", f"round {n}: asking the model")

    # ---------------------------------------------------------------- THINK
    def _tick_think(self, inp, sightings):
        sp = self._hold(inp, "the model is thinking")
        for _req, res in sightings:
            if not isinstance(res, dict) or res.get("kind") != "pilot_round" or res.get("round") != self.round:
                continue
            self._on_answer(inp, res)
            return sp if self.state in ("THINK", "OBSERVE", *TERMINAL) else self._hold(inp, "starting the move")
        self._budget_check()
        return sp

    def _on_answer(self, inp, res):
        cur, n = self.cur, self.round
        cur["model_s"] = res.get("model_s")
        imgs = res.get("images") or []
        if len(imgs) == 2:
            self.images[n].update(camera=imgs[0], map=imgs[1])
            self._write(f"round_{n:03d}_camera.jpg", imgs[0])
            self._write(f"round_{n:03d}_map.jpg", imgs[1])
        self._write(f"round_{n:03d}_prompt.txt", "SYSTEM:\n" + res.get("system", "") + "\n\nUSER (after the two images, "
                    "CAMERA then MAP):\n" + res.get("user", "") + "\n")
        for i, raw in enumerate(res.get("raws") or []):
            self._write(f"round_{n:03d}_raw{'' if i == 0 else '_retry'}.txt", raw)
        cur["raw"] = res.get("raws")
        cur["timings"] = res.get("timings")
        for tm in res.get("timings") or []:
            if tm.get("prompt_tokens"):
                self.stats["prompt_tokens"].append(tm["prompt_tokens"])
            if tm.get("completion_tokens"):
                self.stats["completion_tokens"].append(tm["completion_tokens"])
        if res.get("model_s") is not None:
            self.stats["model_s"].append(res["model_s"])
        if res.get("server_error"):
            cur.update(outcome=f"the model server failed: {res['server_error']}", error=res["server_error"])
            self._close_round()
            self.abort(f"the model server is unreachable or failed: {res['server_error']}")
            return
        reply: Reply = res["reply"]
        if len(res.get("raws") or []) > 1:
            self.stats["retries"] += 1
            cur["retried"] = True
        cur.update(thought=reply.thought, pose=None if reply.pose is None else reply.pose.as_dict(), done=reply.done,
                   why=reply.why)
        if reply.thought:
            self.event("thought", f"round {n}: {reply.thought}")
        if reply.error is not None:
            cur.update(outcome=f"unusable reply after one retry: {reply.error}", error=reply.error)
            self._close_round()
            self.abort(f"the model's reply could not be used (after one retry): {reply.error}")
            return
        if reply.done:
            cur["outcome"] = f"done: {reply.why or 'the model wrote done'}"
            self._close_round()
            self._finish(inp, reply.why or "the model wrote done")
            return
        a_xyz, a_yaw, _ = self.anchor
        mv = pose_to_move(reply.pose, a_xyz, a_yaw, self.alt, self.p,
                          (self.cfg.geofence.min_alt_m, self.cfg.geofence.max_alt_m))
        safety = getattr(self.api, "safety", None)
        home = safety.home_xy if (safety is not None and safety.anchored) else self.home_xy
        why = check_move(mv, home, self.cfg.geofence.radius_m, self.p.fence_margin_m, inp.costmap,
                         self.cfg.planner.robot_radius_m + self.cfg.planner.safety_margin_m)
        mv.refused = why
        cur["move"] = mv.as_dict()
        if n in self.images and "map_rgb" in self.images[n]:
            pm = draw_written_pose(self.images[n]["map_rgb"], reply.pose, mv, self.p.map_span_m)
            self.images[n]["pose_on_map"] = jpeg_bytes(pm, 90)
            self._write(f"round_{n:03d}_pose_on_map.jpg", self.images[n]["pose_on_map"])
        if why is not None:
            self.stats["refused"] += 1
            self._end_round(inp, f"refused (not flown): {why}")
            return
        self.move, self.move_t0, self.move_xy0 = mv, time.time(), inp.pose.t[:2].copy()
        self.holds = {}
        self.event("pilot", f"round {n}: {_fmt_pose(reply.pose)} -> {mv.kind} to "
                            f"{np.round(mv.xyz, 2).tolist()} yaw {math.degrees(mv.yaw):.0f} deg"
                   + (f" ({'; '.join(mv.notes)})" if mv.notes else ""))
        if mv.kind == "turn":
            self.turn_t0 = time.time()
            self.follower.reset(inp.pose.t[:2], inp.pose.yaw)
            self._to("TURN", f"turn in place to {math.degrees(mv.yaw):.0f} deg")
        else:
            f = self._flier()
            f.start(mv.xyz, mv.yaw)
            self.event("super", f"goal {f.goal_id} to SUPER: {np.round(mv.xyz, 2).tolist()} (pilot round {n})")
            self._to("MOVE", f"{mv.length_m:.1f} m")

    def _cur_open(self) -> bool:
        return self.cur is not None and not any(r is self.cur for r in self.rounds)

    def _close_round(self):
        if not self._cur_open():
            return
        self.rounds.append(self.cur)
        self._append_trace(dict(self.cur))
        del_keys = sorted(self.images)[:-self.p.keep_images]
        for k in del_keys:
            self.images.pop(k, None)

    def _end_round(self, inp, outcome: str):
        """The move (or refusal) of this round is over: its outcome goes into the next round's state text."""
        mv = self.move
        if mv is not None and mv.notes and not outcome.startswith("refused"):
            outcome += " (" + "; ".join(mv.notes) + ")"
        elif mv is None and self.cur and self.cur.get("move") and self.cur["move"].get("notes"):
            outcome += " (" + "; ".join(self.cur["move"]["notes"]) + ")"
        if self.holds:
            top = max(self.holds.items(), key=lambda kv: kv[1])
            outcome += f"; the safety gate held the drone {sum(self.holds.values())} time(s), mostly: {top[0]}"
        self.last_outcome = outcome
        if self.cur is not None:
            self.cur["outcome"] = outcome
            p = inp.pose
            self.cur["end"] = {"xyz": [round(float(v), 3) for v in p.t], "yaw_deg": round(math.degrees(p.yaw), 1)}
            self.cur["gate_holds"] = dict(self.holds)
        self.event("pilot", f"round {self.round}: {outcome}")
        self._close_round()
        self.move, self.holds = None, {}
        if self.p.use_z and inp.pose is not None:
            self.alt = float(np.clip(inp.pose.t[2], self.cfg.geofence.min_alt_m, self.cfg.geofence.max_alt_m))
        self._new_round(inp)

    def _note_gate(self):
        res = getattr(self.api, "last_safety", None)
        if res is not None and getattr(res, "held", False):
            why = "; ".join(res.reasons or []) or "held"
            why = why[:120]
            self.holds[why] = self.holds.get(why, 0) + 1

    def _flown(self, inp) -> float:
        return float(np.linalg.norm(inp.pose.t[:2] - self.move_xy0))

    def _after_motion(self, inp):
        d = self._flown(inp)
        self.path_m += d
        self.trail.append(inp.pose.t[:2].copy())
        del self.trail[:-60]
        return d

    # ---------------------------------------------------------------- MOVE / TURN
    def _tick_move(self, inp, sightings):
        mv, p = self.move, inp.pose
        f = self._flier()
        step = f.step(inp, self._parked(), self.alt, inp.dt)
        self.follower.reset(p.t[:2], step.setpoint.yaw)
        if step.plan is not None:
            self.plan = step.plan
        self._note_gate()
        limit = 3.0 * mv.length_m / max(self.cfg.flight.max_speed_m_s, 0.05) + self.p.move_timeout_extra_s
        elapsed = time.time() - self.move_t0
        if self._left_s() <= 0:
            self.abort(f"the {self.p.mission_timeout_s:.0f} s time budget was used up during a move")
            return self._hold(inp, "time budget")
        if step.outcome == "arrived":
            f.cancel()
            if abs(wrap_pi(p.yaw - mv.yaw)) > math.radians(self.p.turn_tol_deg):
                self.turn_t0 = time.time()
                self.follower.reset(p.t[:2], p.yaw)
                self._to("TURN", "arrived; turning to the heading the pose asked for")
                return self._hold(inp, "arrived")
            d = self._after_motion(inp)
            self._end_round(inp, f"reached: flew {d:.1f} m" + self._facing(inp))
            return self._hold(inp, "arrived")
        if step.outcome in ("blocked", "failed"):
            f.cancel()
            d = self._after_motion(inp)
            self._end_round(inp, f"blocked: flew {d:.1f} m of {mv.length_m:.1f} m, then stopped: {step.reason}")
            return self._hold(inp, "blocked")
        if self._parked() and elapsed > self.p.parked_move_s:
            f.cancel()
            self._end_round(inp, f"not flown: the vehicle is parked (nothing flies); it would have flown "
                                 f"{mv.length_m:.1f} m")
            return self._hold(inp, "parked")
        if not self._parked() and elapsed > limit:
            f.cancel()
            d = self._after_motion(inp)
            self._end_round(inp, f"timeout: the controller did not reach the goal in {limit:.0f} s; flew {d:.1f} m of "
                                 f"{mv.length_m:.1f} m ({step.reason})")
            return self._hold(inp, "timeout")
        return step.setpoint

    def _facing(self, inp) -> str:
        a_yaw = self.anchor[1] if self.anchor else inp.pose.yaw
        t = math.degrees(wrap_pi(inp.pose.yaw - a_yaw))
        return "" if abs(t) < 5 else f", turned {abs(t):.0f} deg {'left' if t > 0 else 'right'}"

    def _tick_turn(self, inp, sightings):
        mv, p = self.move, inp.pose
        sp = self.follower.turn_to(mv.yaw, self._hold_alt(), inp.dt, p.t[:2], p.yaw)
        sp.reason = f"pilot: turning to {math.degrees(mv.yaw):.0f} deg"
        self._note_gate()
        err = abs(wrap_pi(p.yaw - mv.yaw))
        if self._left_s() <= 0:
            self.abort(f"the {self.p.mission_timeout_s:.0f} s time budget was used up during a turn")
            return sp
        if err <= math.radians(self.p.turn_tol_deg) or self._parked():
            d = self._after_motion(inp) if mv.kind == "move" else 0.0
            if mv.kind == "move":
                self._end_round(inp, f"reached: flew {d:.1f} m" + self._facing(inp))
            else:
                self._end_round(inp, "turned in place" + (self._facing(inp) or " (no change)")
                                + (" (parked: nothing turned)" if self._parked() else ""))
            return sp
        if time.time() - self.turn_t0 > self.p.turn_timeout_s:
            d = self._after_motion(inp) if mv.kind == "move" else 0.0
            pre = f"reached: flew {d:.1f} m; " if mv.kind == "move" else ""
            self._end_round(inp, pre + f"the turn did not finish in {self.p.turn_timeout_s:.0f} s ({math.degrees(err):.0f} "
                                       "deg short)" + self._facing(inp))
        return sp

    # ---------------------------------------------------------------- end
    def _finish(self, inp, why: str):
        p = inp.pose
        self.goal = Goal(np.array([p.t[0], p.t[1], self.alt]), time.time(), "pilot")
        self.hold_until = time.time() + self.cfg.mission.hold_s
        self.pilot_result = {"ended_by": f"the model wrote done: {why}", "rounds": self.round,
                             "path_m": round(self.path_m, 2)}
        self._to("HOLD", f"the model wrote done ({why})")

    def _tick_hold(self, inp, sightings):
        sp = self._hold(inp, "task done")
        if time.time() >= self.hold_until:
            self.result = {"ok": True, "final_xy": inp.pose.t[:2].round(3).tolist(), **self.pilot_result}
            self._to("DONE", f"after {self.round} round(s), {self.path_m:.1f} m flown")
        return sp

    def abort(self, reason: str):
        if self.state not in TERMINAL and self._cur_open():
            self.cur.setdefault("outcome", f"mission ended: {reason}")
            self._close_round()
        super().abort(reason)
        if isinstance(self.result, dict):
            self.result.update(rounds=self.round, path_m=round(self.path_m, 2))

    def on_frame_reset(self, fn):
        super().on_frame_reset(fn)
        self.trail = [np.asarray(fn(q), float)[:2] for q in self.trail]
        if self.state in ("THINK", "MOVE", "TURN"):
            self.move = None
            self.waiting_vlm = False
            self.last_outcome = "the pose frame jumped (estimator reset): the move was dropped; look again"
            self.state, self.state_t = "OBSERVE", time.time()
            self.observe_t, self.still_since = time.time(), None
            self.event("frame", "pose frame jumped during a pilot round: looking again")

    def info(self) -> dict:
        d = super().info()
        med = lambda v: round(float(np.median(v)), 2) if v else None      # noqa: E731
        pub = lambda r: {k: v for k, v in r.items() if k not in ("raw", "timings")}    # noqa: E731
        d["pilot"] = {"task": self.task, "round": self.round, "max_rounds": self.p.max_rounds,
                      "time_left_s": round(max(0.0, self._left_s()), 0), "use_z": self.p.use_z,
                      "max_step_m": self.p.max_step_m, "last_outcome": self.last_outcome,
                      "path_m": round(self.path_m, 2),
                      "current": pub(self.cur) if self._cur_open() else None,
                      "rounds": [pub(r) for r in self.rounds[-8:]],
                      "images": sorted(self.images),
                      "trace_dir": None if self.trace_dir is None else str(self.trace_dir),
                      "stats": {"model_s_median": med(self.stats["model_s"]), "model_s": self.stats["model_s"][-20:],
                                "prompt_tokens_max": max(self.stats["prompt_tokens"], default=None),
                                "completion_tokens_median": med(self.stats["completion_tokens"]),
                                "retries": self.stats["retries"], "refused": self.stats["refused"]}}
        return d


def _plain(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if hasattr(o, "as_dict"):
        return o.as_dict()
    return str(o)
