"""Qwen as the stack's model: a llama.cpp server (OpenAI-compatible, port 8082; scripts/qwen_server.sh starts it).

    bash scripts/qwen_server.sh 27b              # Qwen3.8-27B, Q4_K_M, every layer on the GPU, reasoning off

QwenBackend has the interface the stack uses of Molmo_testing's VLLMBackend (info, point, ask, and what
agent/policy.py posts through), so missions, the Ask box and the agent run on either. What differs, measured
on this Jetson on 24 November 2026 (rendered views with known object positions):

* Pointing. Molmo2 marks a pixel in its own notation; Qwen3.8 answers in coordinates from 0 to 1000 across the
  image, whatever the image's size. Asked for JSON it was within a few percent of the true point and said
  "found": false for things not in view; that reply is 22 tokens and took 5.6 s. The reply is therefore
  constrained by a grammar to `x,y` or `none`: 8 tokens, 3.5 s (2.5 s of it reading the image), the same points.
* Speed is output tokens: about 0.13 s each on the 27B. Replies are constrained (a grammar or a JSON schema) and
  short; the agent's "thought" is capped.
* The server does not know vLLM's `structured_outputs`; a closed choice is a grammar.
"""
from __future__ import annotations

import base64
import re
import threading
import time

import cv2
import numpy as np

from .agent.policy import MolmoPolicy, decision_schema, parse_decision, build_prompt, stop_question
from .agent.tools import LOOK_DIRS, VIEW_NAMES

POINT_GRAMMAR = 'root ::= "none" | num "," num\nnum ::= "1000" | [1-9] [0-9] [0-9] | [1-9] [0-9] | [0-9]\n'
POINT_PROMPT = ('Locate the {t} in the image. Reply with the point at its centre as "x,y", each from 0 to 1000 (0,0 is '
                'the top left corner, 1000,1000 the bottom right). If the {t} is not in the image, reply "none".')
_POINT = re.compile(r"^\s*(\d{1,4})\s*,\s*(\d{1,4})\s*$")


class QwenUnavailable(RuntimeError):
    pass


def choice_grammar(options) -> str:
    """A GBNF grammar whose only sentences are the options."""
    quoted = ['"' + str(o).replace("\\", "\\\\").replace('"', '\\"') + '"' for o in options]
    return "root ::= " + " | ".join(quoted) + "\n"


def parse_point(text: str, width: int, height: int):
    """'x,y' in 0..1000 -> a pixel of a width x height image; None for 'none' or anything else."""
    m = _POINT.match(text or "")
    if not m:
        return None
    x, y = int(m.group(1)), int(m.group(2))
    if x > 1000 or y > 1000:
        return None
    return (min(x / 1000.0 * width, width - 1.0), min(y / 1000.0 * height, height - 1.0))


class QwenBackend:
    name = "qwen"

    def __init__(self, url: str = "http://127.0.0.1:8082", timeout_s: float = 120.0, jpeg_quality: int = 92):
        import requests
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s
        self.jpeg_quality = int(jpeg_quality)
        self.session = requests.Session()
        self.session.trust_env = False          # never route localhost traffic through a proxy
        self.model = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ server state
    def info(self) -> dict:
        try:
            r = self.session.get(self.url + "/v1/models", timeout=3)
            r.raise_for_status()
            data = r.json().get("data") or []
            self.model = data[0]["id"] if data else None
            return {"backend": self.name, "ready": bool(self.model), "model": self.model, "url": self.url}
        except Exception as exc:
            self.model = None
            return {"backend": self.name, "ready": False, "model": None, "url": self.url,
                    "error": f"Qwen server not reachable at {self.url} ({type(exc).__name__}); start it with "
                             "bash scripts/qwen_server.sh 27b"}

    def _model(self):
        if self.model is None and not self.info()["ready"]:
            raise QwenUnavailable(f"The Qwen server at {self.url} is not running or still loading.")
        return self.model

    # ------------------------------------------------------------------ one request
    def _image_part(self, image, max_crops=None):
        """An image as a request part (JPEG). max_crops is Molmo2's knob and means nothing here."""
        t = time.perf_counter()
        arr = np.ascontiguousarray(np.asarray(image)[..., :3])
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            raise RuntimeError("could not encode the image")
        url = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
        return {"type": "image_url", "image_url": {"url": url}}, (time.perf_counter() - t) * 1000

    def _chat(self, content, max_tokens: int, extra: dict | None = None, timeout_s: float | None = None):
        """One chat completion: (text, timing). Raises QwenUnavailable when the server is gone."""
        body = {"model": self._model(), "max_tokens": int(max_tokens), "temperature": 0.0,
                "messages": [{"role": "user", "content": content}], **(extra or {})}
        t0 = time.perf_counter()
        try:
            with self._lock:
                r = self.session.post(self.url + "/v1/chat/completions", json=body, timeout=timeout_s or self.timeout_s)
        except Exception as exc:
            if type(exc).__name__ in ("ConnectionError", "ConnectTimeout"):
                self.model = None
                raise QwenUnavailable(f"Lost the Qwen server at {self.url}: {exc}") from exc
            raise
        ms = (time.perf_counter() - t0) * 1000
        if r.status_code != 200:
            raise RuntimeError(f"the Qwen server returned HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        usage, tm = data.get("usage") or {}, data.get("timings") or {}
        timing = {"request_ms": round(ms, 1), "model_ms": round(ms, 1), "n_prompt_tokens": usage.get("prompt_tokens"),
                  "n_new_tokens": usage.get("completion_tokens"), "prompt_ms": tm.get("prompt_ms"),
                  "decode_ms_per_token": tm.get("predicted_per_token_ms")}
        return (data["choices"][0]["message"].get("content") or ""), timing

    # ------------------------------------------------------------------ tasks
    def point(self, image, target: str, mode: str = "fast", max_crops: int | None = None, max_tokens: int = 12) -> dict:
        """'Point to <target>': {"points": [{"x", "y"}] in pixels of the image (none when it is not seen), "text",
        "timing"}. One point: Qwen is asked for the thing, not for every instance of it. mode and max_crops are
        Molmo2's and are ignored."""
        part, enc_ms = self._image_part(image)
        text, timing = self._chat([part, {"type": "text", "text": POINT_PROMPT.format(t=target)}], max_tokens,
                                  {"grammar": POINT_GRAMMAR})
        h, w = np.asarray(image).shape[:2]
        p = parse_point(text, w, h)
        timing["encode_ms"] = round(enc_ms, 1)
        return {"task": "point", "points": [] if p is None else [{"x": float(p[0]), "y": float(p[1])}],
                "text": text.strip(), "timing": timing, "backend": self.name, "model": self.model,
                "image_size": [w, h]}

    def ask(self, image, question: str, max_crops: int | None = None, max_tokens: int = 128) -> dict:
        part, enc_ms = self._image_part(image)
        text, timing = self._chat([part, {"type": "text", "text": question}], max_tokens)
        timing["encode_ms"] = round(enc_ms, 1)
        return {"task": "ask", "text": text.strip(), "timing": timing, "backend": self.name, "model": self.model}


class QwenPolicy(MolmoPolicy):
    """The agent's requests (agent/policy.py) against Qwen: the same prompts and the same two requests a turn
    (choose a tool as JSON, then point), with llama.cpp's ways of constraining a reply."""

    THOUGHT_CHARS = 90                # the thought is the longest part of the reply, at 0.13 s a token
    DECIDE_WIDTH_PX = 1120            # the decision image is shrunk to this width (see config.py, vlm.decide_width_px)

    def __init__(self, backend, timeout_s: float = 90.0, decide_width_px: int | None = None,
                 thought_chars: int | None = None):
        super().__init__(backend, timeout_s)
        self.decide_width_px = int(decide_width_px or self.DECIDE_WIDTH_PX)
        self.thought_chars = int(thought_chars or self.THOUGHT_CHARS)

    def _shrunk(self, image):
        h, w = image.shape[:2]
        if self.decide_width_px <= 0 or w <= self.decide_width_px:
            return image
        return cv2.resize(image, (self.decide_width_px, round(h * self.decide_width_px / w)), interpolation=cv2.INTER_AREA)

    def _post(self, text: str, image, max_crops: int, max_tokens: int, extra: dict):
        b = self.backend
        part, _ = b._image_part(image)
        body = {"model": b._model(), "max_tokens": int(max_tokens), "temperature": 0.0,
                "messages": [{"role": "user", "content": [part, {"type": "text", "text": text}]}], **extra}
        t0 = time.perf_counter()
        with b._lock:
            r = b.session.post(b.url + "/v1/chat/completions", json=body, timeout=self.timeout_s)
        ms = (time.perf_counter() - t0) * 1000
        if r.status_code != 200:
            raise RuntimeError(f"the Qwen server returned HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        choice = data["choices"][0]
        return choice["message"].get("content") or "", ms, (data.get("usage") or {}), choice.get("finish_reason")

    def decide(self, ctx):
        views = [k for k in VIEW_NAMES if k in ctx.views]
        schema = decision_schema(ctx.tools, views if "look" not in ctx.tools else ["A", *LOOK_DIRS], ctx.n_nodes)
        schema["properties"]["thought"]["maxLength"] = self.thought_chars
        text, ms, usage, _finish = self._post(
            build_prompt(ctx), self._shrunk(ctx.image), 0, 160,
            {"response_format": {"type": "json_schema", "json_schema": {"name": "tool_call", "schema": schema}}})
        self.n_decide += 1
        turn = parse_decision(text, ctx.tools, views)
        turn.decide_ms, turn.prompt_tokens = ms, usage.get("prompt_tokens")
        return turn

    def choose(self, question: str, options: list, timeout_s: float = 20.0) -> str | None:
        """A closed choice on text alone (no image): one of options, or None."""
        text, _ = self.backend._chat(question, 16, {"grammar": choice_grammar(options)}, timeout_s=timeout_s)
        text = text.strip()
        return text if text in options else None

    def check_stop(self, instruction: str, image, crops: int = 8, done_lines=()) -> dict:
        text, ms, _, _ = self._post(stop_question(instruction, done_lines), self._shrunk(image), 0, 4,
                                    {"grammar": choice_grammar(["yes", "no"])})
        answer = text.strip().lower()
        return {"yes": answer.startswith("yes"), "answer": answer, "ms": round(ms)}
