"""Model backends for the Molmo2 console: one interface, two runtimes.

(A copy of Molmo_testing/server/backends.py, 30 November 2026, so that this project needs none of that folder's
source: agentic_nav uses VLLMBackend only, the HTTP client of the Molmo2 vLLM server, which stays an external
prerequisite with its weights and venv. TransformersBackend needs Molmo_testing's molmo_runner and is not used here.)

    VLLMBackend          HTTP client for a local `vllm serve` (OpenAI API, 127.0.0.1:8092). The model
                         runs in its own process (venv-vllm) with CUDA graphs and fused kernels.
    TransformersBackend  Hugging Face transformers in this process (../molmo_runner.py, ./venv).
                         The reference implementation the offline benchmark used; slower decode.

Every call returns the same dict:
    {"task", "text", "label", "points": [{id, point_id, x, y, x_norm, y_norm}], "image_size": [w, h],
     "settings": {...}, "timing": {encode_ms, ttft_ms, decode_ms_per_token, model_ms,
                                    n_prompt_tokens, n_new_tokens}, "backend", "model"}

Point modes (the trade-off between speed and what the answer can say):
    full     the whole answer, including the label after the coordinates
    fast     stop as soon as the coordinates are complete (same points, ~7 fewer tokens)
    fastest  also force the answer to start with '<points coords="1 1 ', so only the numbers are
             decoded. The model can then no longer answer "There are none.": use it only when the
             target is known to be in view (never for search or safety decisions).
"""
from __future__ import annotations

import base64
import json
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from molmo_text import COORDS_CLOSE, POINT_PREFIX, label_of, parse_points

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
POINT_MODES = ("full", "fast", "fastest")


def point_prompt(target: str) -> str:
    return f"Point to the {target}."


def track_prompt(target: str) -> str:
    return f"Track the {target}."


def _result(task, text, size, settings, timing, backend, model):
    return {"task": task, "text": text, "label": label_of(text), "points": parse_points(text, *size),
            "image_size": list(size), "settings": settings, "timing": timing, "backend": backend,
            "model": model}


# Molmo2 image tiling constants (identical in Molmo2-4B/8B/ER preprocessor configs): 378 px SigLIP2
# crops of 14 px patches, with 4-patch overlap margins on each side.
CROP_PX, PATCH_PX, MARGIN_PATCHES = 378, 14, (4, 4)


def molmo_tiling(h: int, w: int, max_crops: int) -> tuple[int, int]:
    """Molmo2's select_tiling() (image_processing_molmo2.py) for an h x w image."""
    margin_px = PATCH_PX * sum(MARGIN_PATCHES)
    window = (CROP_PX // PATCH_PX - sum(MARGIN_PATCHES)) * PATCH_PX
    tilings = sorted(((i, j) for i in range(1, max_crops + 1) for j in range(1, max_crops + 1) if i * j <= max_crops),
                     key=lambda t: (t[0] * t[1], t[0]))
    size = np.array([max(h - margin_px, 1e-6), max(w - margin_px, 1e-6)], np.float32)
    scale = np.min(np.array(tilings, np.float32) * window / size, axis=1)
    if np.all(scale < 1):
        return tilings[int(np.argmax(scale))]
    return tilings[int(np.argmin(np.where(scale < 1, 1e10, scale)))]


def resize_for_crops(image: np.ndarray, max_crops: int) -> np.ndarray:
    """Pre-resize so a server running Molmo2's default max_crops=8 tiles the image exactly as it
    would with `max_crops` (vLLM 0.20 cannot change max_crops per request for Molmo2).

    Molmo2 stretches the image to tiling * window + margins with no padding, so sending it at that
    exact size makes the server pick the same tiling at scale 1.0 and resize nothing. Points come
    back normalized to 0..1000, so they map to the original frame unchanged."""
    import cv2
    h, w = image.shape[:2]
    ti, tj = molmo_tiling(h, w, max_crops)
    window = (CROP_PX // PATCH_PX - sum(MARGIN_PATCHES)) * PATCH_PX
    margin_px = PATCH_PX * sum(MARGIN_PATCHES)
    th, tw = ti * window + margin_px, tj * window + margin_px
    if (th, tw) == (h, w):
        return image
    return cv2.resize(image, (tw, th), interpolation=cv2.INTER_LINEAR)


def encode_image(image: Image.Image | np.ndarray, fmt: str = "bmp", quality: int = 95) -> tuple[bytes, str]:
    """RGB image -> (bytes, mime). Measured on the Orin CPU for a 640x480 frame (encode + base64):
        bmp   2.8 ms, 900 KB, lossless   <- default: same answers as png, ~70 ms faster per request
        png  41 ms,   450 KB, lossless
        jpeg  3 ms,    81 KB, lossy: RefCOCO 93% vs 94% lossless, and answers shift on some scenes"""
    import cv2
    bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    if fmt == "bmp":
        ok, buf = cv2.imencode(".bmp", bgr)
        mime = "image/bmp"
    elif fmt == "png":
        ok, buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        mime = "image/png"
    else:
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        mime = "image/jpeg"
    if not ok:
        raise RuntimeError(f"{fmt} encoding failed")
    return buf.tobytes(), mime


def encode_video(frames: Sequence[np.ndarray], fps: float, lossless: bool = True) -> tuple[bytes, str]:
    """RGB frames -> AVI bytes. FFV1 decodes bit-exactly through vLLM's video loader (checked); MJPG
    cost Molmo2-ER a whole track on one of the 12 evaluation clips ('green van': 0/8 vs 8/8 frames),
    and OpenCV's "uncompressed" AVI comes back altered (mean error 2, max 58 grey levels)."""
    import cv2
    h, w = frames[0].shape[:2]
    with tempfile.NamedTemporaryFile(suffix=".avi") as tmp:
        for fourcc in (("FFV1", "MJPG") if lossless else ("MJPG",)):
            vw = cv2.VideoWriter(tmp.name, cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
            if vw.isOpened():
                break
        else:
            raise RuntimeError("OpenCV cannot write AVI video here")
        for f in frames:
            vw.write(cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2BGR))
        vw.release()
        return Path(tmp.name).read_bytes(), "video/x-msvideo"


class BackendUnavailable(RuntimeError):
    pass


# ======================================================================================= vLLM
class VLLMBackend:
    name = "vllm"

    def __init__(self, url: str = "http://127.0.0.1:8092", image_format: str = "bmp", timeout_s: float = 300):
        import requests
        self.url = url.rstrip("/")
        self.image_format = image_format       # "bmp" (lossless, default), "png" or "jpeg"
        self.timeout_s = timeout_s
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
            return {"backend": self.name, "ready": bool(self.model), "model": self.model, "url": self.url,
                    "max_model_len": data[0].get("max_model_len") if data else None}
        except Exception as exc:
            return {"backend": self.name, "ready": False, "model": None, "url": self.url,
                    "error": f"vLLM server not reachable at {self.url} ({type(exc).__name__})"}

    def _model(self):
        if self.model is None and not self.info()["ready"]:
            raise BackendUnavailable(f"The Molmo2 vLLM server at {self.url} is not running or still loading.")
        return self.model

    # ------------------------------------------------------------------ one request
    def _chat(self, content, max_tokens, stop=None, prefix="", mm_kwargs=None):
        """Streamed chat completion; returns (text, timing). Streaming gives the time to first token."""
        model = self._model()
        messages = [{"role": "user", "content": content}]
        body = {"model": model, "messages": messages, "max_tokens": int(max_tokens), "temperature": 0.0,
                "stream": True, "stream_options": {"include_usage": True}}
        if stop:
            body.update(stop=stop, include_stop_str_in_output=True)
        if prefix:  # assistant prefill: the model continues this text
            messages.append({"role": "assistant", "content": prefix})
            body.update(add_generation_prompt=False, continue_final_message=True)
        if mm_kwargs:
            body["mm_processor_kwargs"] = mm_kwargs
        # NOTE: do not send vLLM's repetition_penalty / frequency_penalty for Molmo2: on 2026-11-05 a request with
        # repetition_penalty=1.1 killed the engine (CUDA device-side assert in the penalty kernel; image-token ids
        # lie outside the text vocabulary). Repetitive free-text answers are trimmed by the caller instead.
        t0 = time.perf_counter()
        first = last = None
        n_chunks, parts, usage = 0, [], {}
        try:
            with self.session.post(self.url + "/v1/chat/completions", json=body, stream=True,
                                   timeout=self.timeout_s) as r:
                if r.status_code != 200:
                    raise RuntimeError(f"vLLM returned HTTP {r.status_code}: {r.text[:800]}")
                for line in r.iter_lines():
                    if not line or not line.startswith(b"data: "):
                        continue
                    payload = line[6:]
                    if payload == b"[DONE]":
                        break
                    ev = json.loads(payload)
                    if ev.get("usage"):
                        usage = ev["usage"]
                    for ch in ev.get("choices") or []:
                        piece = (ch.get("delta") or {}).get("content")
                        if piece:
                            now = time.perf_counter()
                            first = first or now
                            last = now
                            n_chunks += 1
                            parts.append(piece)
        except BackendUnavailable:
            raise
        except Exception as exc:
            if type(exc).__name__ in ("ConnectionError", "ConnectTimeout"):
                self.model = None
                raise BackendUnavailable(f"Lost the vLLM server at {self.url}: {exc}") from exc
            raise
        t1 = time.perf_counter()
        n_new = int(usage.get("completion_tokens") or n_chunks)
        timing = {"ttft_ms": round(((first or t1) - t0) * 1000, 1),
                  "decode_ms_per_token": round((last - first) * 1000 / (n_new - 1), 1)
                  if first and last and n_new > 1 else None,
                  "request_ms": round((t1 - t0) * 1000, 1),
                  "n_prompt_tokens": usage.get("prompt_tokens"), "n_new_tokens": n_new}
        return prefix + "".join(parts), timing

    def _image_part(self, image, max_crops=None):
        t = time.perf_counter()
        arr = np.asarray(image)
        if max_crops:
            arr = resize_for_crops(arr, max_crops)
        data, mime = encode_image(arr, self.image_format)
        url = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
        return {"type": "image_url", "image_url": {"url": url}}, (time.perf_counter() - t) * 1000

    # ------------------------------------------------------------------ tasks
    def point(self, image, target: str, mode: str = "fast", max_crops: int | None = None,
              max_tokens: int = 64) -> dict:
        if mode not in POINT_MODES:
            raise ValueError(f"mode must be one of {POINT_MODES}")
        t = time.perf_counter()
        part, enc_ms = self._image_part(image, max_crops)
        with self._lock:
            text, timing = self._chat([{"type": "text", "text": point_prompt(target)}, part], max_tokens,
                                      stop=None if mode == "full" else [COORDS_CLOSE],
                                      prefix=POINT_PREFIX if mode == "fastest" else "")
        timing.update(encode_ms=round(enc_ms, 1), model_ms=round((time.perf_counter() - t) * 1000, 1))
        size = image.size if isinstance(image, Image.Image) else (image.shape[1], image.shape[0])
        return _result("point", text, size, {"target": target, "mode": mode, "max_crops": max_crops},
                       timing, self.name, self.model)

    def ask(self, image, question: str, max_crops: int | None = None, max_tokens: int = 128) -> dict:
        t = time.perf_counter()
        part, enc_ms = self._image_part(image, max_crops)
        with self._lock:
            text, timing = self._chat([{"type": "text", "text": question}, part], max_tokens)
        timing.update(encode_ms=round(enc_ms, 1), model_ms=round((time.perf_counter() - t) * 1000, 1))
        size = image.size if isinstance(image, Image.Image) else (image.shape[1], image.shape[0])
        return _result("ask", text, size, {"question": question, "max_crops": max_crops}, timing,
                       self.name, self.model)

    def track(self, frames: Sequence[np.ndarray], timestamps: Sequence[float], target: str,
              max_tokens: int = 512) -> dict:
        """Molmo2 native video tracking. The clip goes to vLLM as a lossless FFV1 .avi whose header
        carries the capture frame rate (Molmo2 samples video at 2 fps)."""
        t = time.perf_counter()
        ts = np.asarray(timestamps, dtype=np.float64)
        fps = float(1.0 / np.diff(ts).mean()) if len(ts) > 1 else 1.0
        h, w = frames[0].shape[:2]
        data, mime = encode_video(frames, fps)
        part = {"type": "video_url", "video_url": {"url": f"data:{mime};base64," + base64.b64encode(data).decode("ascii")}}
        enc_ms = (time.perf_counter() - t) * 1000
        with self._lock:
            text, timing = self._chat([{"type": "text", "text": track_prompt(target)}, part], max_tokens)
        timing.update(encode_ms=round(enc_ms, 1), model_ms=round((time.perf_counter() - t) * 1000, 1))
        res = _result("track", text, (w, h), {"target": target, "n_frames": len(frames), "fps": round(fps, 2)},
                      timing, self.name, self.model)
        res["frame_times"] = [round(float(x - ts[0]), 3) for x in ts]
        return res


# ============================================================================== transformers
class TransformersBackend:
    """In-process reference backend (bf16, SDPA attention, eager decode)."""
    name = "transformers"

    def __init__(self, model_name: str = "Molmo2-ER"):
        sys.path.insert(0, str(ROOT))
        from molmo_runner import MolmoRunner  # imports torch: only when this backend is chosen
        self.runner = MolmoRunner(ROOT / "models" / model_name)
        self.model = model_name
        self._lock = threading.Lock()

    def info(self) -> dict:
        return {"backend": self.name, "ready": True, "model": self.model,
                "load_s": self.runner.load_info.get("load_s")}

    @staticmethod
    def _timing(r, t0):
        return {"encode_ms": 0.0, "preprocess_ms": r.preprocess_ms, "ttft_ms": r.ttft_ms,
                "decode_ms_per_token": r.decode_ms_per_token,
                "model_ms": round((time.perf_counter() - t0) * 1000, 1),
                "n_prompt_tokens": r.n_input_tokens, "n_new_tokens": r.n_new_tokens}

    def point(self, image, target: str, mode: str = "fast", max_crops: int | None = None,
              max_tokens: int = 64) -> dict:
        if mode not in POINT_MODES:
            raise ValueError(f"mode must be one of {POINT_MODES}")
        image = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))
        t = time.perf_counter()
        with self._lock:
            r = self.runner.point(image, target, max_tokens, max_crops=max_crops,
                                  stop_after_coords=mode != "full", forced_prefix=mode == "fastest")
        return _result("point", r.text, image.size, {"target": target, "mode": mode, "max_crops": max_crops},
                       self._timing(r, t), self.name, self.model)

    def ask(self, image, question: str, max_crops: int | None = None, max_tokens: int = 128) -> dict:
        image = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))
        t = time.perf_counter()
        with self._lock:
            r = self.runner.ask(image, question, max_tokens, max_crops=max_crops)
        return _result("ask", r.text, image.size, {"question": question, "max_crops": max_crops},
                       self._timing(r, t), self.name, self.model)

    def track(self, frames, timestamps, target: str, max_tokens: int = 512) -> dict:
        t = time.perf_counter()
        with self._lock:
            r = self.runner.track(frames, timestamps, target, max_tokens)
        h, w = np.asarray(frames[0]).shape[:2]
        ts = np.asarray(timestamps, dtype=np.float64)
        res = _result("track", r.text, (w, h), {"target": target, "n_frames": len(frames)},
                      self._timing(r, t), self.name, self.model)
        res["frame_times"] = [round(float(x - ts[0]), 3) for x in ts]
        return res


def make_backend(kind: str, **kw):
    if kind == "vllm":
        return VLLMBackend(**{k: v for k, v in kw.items() if k in ("url", "image_format")})
    if kind == "transformers":
        return TransformersBackend(kw.get("model_name", "Molmo2-ER"))
    raise ValueError("backend must be 'vllm' or 'transformers'")
