"""What the stack wants the drone to do right now, in words and numbers, for the console and the logs.

Every control tick turns the (safety-filtered) setpoint into an *action*: the position/yaw target in the
world (ENU), the same target relative to the drone (forward / left / up / turn, body frame), a sentence
("Fly to target: fly 0.8 m forward, 0.2 m left; turn left 12° (3.4 m to go)"), and what happened to it:

  SENT      it reached the autopilot (simulator, or live with every gate open)
  SHADOW    computed and shown/logged only; nothing was sent (the default on the real drone)
  BLOCKED   live mode, not sent: the Commanding switch is OFF or a gate refused it (not armed, not GUIDED, pose
            stale, ...). Shown like SHADOW: the action, the velocity it would send, why not, and whether the drone
            would accept it with Commanding ON (live_gate_preview)

The verb says what the mission is doing (Search, Confirm target, Fly to target, Turn toward path, Hold at target,
Fly home, ...), the rest how the setpoint differs from where the drone is. `summary` is that sentence; `text` adds
the absolute setpoint (local ENU, as MAVROS takes it) for the logs.

In shadow flight tests the action log is the answer to "what would it have commanded?". It keeps one row per
phase: consecutive ticks with the same mission state, verb and status update that row (its duration and latest
numbers) instead of adding a line every tick, so a long hold or a finished mission is one line, not hundreds."""
from __future__ import annotations

import math
import threading
import time
from collections import deque

from .geometry import wrap_pi

# what the drone is doing, by (mission state, setpoint mode); mode None: any mode
_PHASES = {
    ("INIT", None): "Start",
    ("TAKEOFF", None): "Take off",
    ("SEARCH", None): "Search",
    ("CONFIRM", None): "Confirm target",
    ("WAIT_APPROVAL", None): "Wait for approval",
    ("APPROACH", "FOLLOW"): "Fly to target",
    ("APPROACH", "YAW_FIRST"): "Turn toward path",
    ("APPROACH", "ARRIVED"): "Arrived",
    ("APPROACH", "HOLD"): "Hold",
    ("HOLD", None): "Hold at target",
    ("RETURN", "FOLLOW"): "Fly home",
    ("RETURN", "YAW_FIRST"): "Turn toward home",
    ("RETURN", "ARRIVED"): "Home",
    ("RETURN", "HOLD"): "Hold",
    ("LAND", None): "Land",
    # the reflex (reflex.py) flies while the mission holds a point: its own verbs, whatever the mission's state
    ("REFLEX_DODGE", None): "Dodge (something is coming closer)",
    ("REFLEX_AWAY", None): "Wait clear of it",
    ("REFLEX_RETURN", None): "Fly back to the held point",
    ("DONE", None): "Done, holding",
    ("ABORTED", None): "Stopped, holding",
}
_MODES = {"YAW_FIRST": "Turn first", "FOLLOW": "Follow path", "HOLD": "Hold", "ARRIVED": "Arrived"}


def phase(state: str | None, mode: str) -> str:
    """The verb of an action: from the mission state when known, else from the setpoint mode."""
    if state is None:
        return _MODES.get(mode, mode)
    return _PHASES.get((state, mode)) or _PHASES.get((state, None)) or _MODES.get(mode, mode)


def _side(v: float, pos: str, neg: str) -> str:
    return f"{abs(v):.1f} m {pos if v >= 0 else neg}"


def body_motion(fwd: float, left: float, up: float = 0.0, turn_deg: float = 0.0) -> str:
    """'fly 1.1 m forward, 0.2 m left; climb 0.6 m; turn right 18°' ('' when there is nothing to do)."""
    parts = []
    if math.hypot(fwd, left) >= 0.1:
        parts.append("fly " + ", ".join(p for p in (
            _side(fwd, "forward", "back") if abs(fwd) >= 0.1 else "",
            _side(left, "left", "right") if abs(left) >= 0.1 else "") if p))
    if abs(up) >= 0.15:
        parts.append(f"{'climb' if up > 0 else 'descend'} {abs(up):.1f} m")
    if abs(turn_deg) >= 3:
        parts.append(f"turn {'left' if turn_deg > 0 else 'right'} {abs(turn_deg):.0f}°")
    return "; ".join(parts)


def describe(pose, sp_in, res, sent: bool, link, state: str | None = None) -> dict | None:
    """Action dict for this tick (None when there is no setpoint at all). state: the mission state (verbs)."""
    sp = res.setpoint if (res is not None and res.setpoint is not None) else sp_in
    if sp is None:
        return None
    a = {"t": round(time.time(), 2), "mode": sp.mode, "reason": sp.reason,
         "setpoint": {"east": round(float(sp.xyz[0]), 2), "north": round(float(sp.xyz[1]), 2),
                      "up": round(float(sp.xyz[2]), 2), "yaw_deg": round(math.degrees(sp.yaw), 1)},
         "remaining_m": (round(float(sp.remaining_m), 2) if sp.remaining_m is not None and sp.mode in ("FOLLOW", "YAW_FIRST")
                         else None)}
    verb = phase(state, sp.mode)
    if pose is not None:
        d = sp.xyz - pose.t
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        fwd, left, up = c * d[0] + s * d[1], -s * d[0] + c * d[1], float(d[2])
        turn = math.degrees(wrap_pi(sp.yaw - pose.yaw))
        a["relative"] = {"forward_m": round(fwd, 2), "left_m": round(left, 2), "up_m": round(up, 2),
                         "turn_deg": round(turn, 1), "distance_m": round(math.hypot(fwd, left), 2)}
        motion = body_motion(fwd, left, up, turn)
        if not motion:
            motion = "stay here"
            if state is None:
                verb = "Arrived" if sp.mode == "ARRIVED" else "Hold position"
        if sp.mode in ("FOLLOW", "YAW_FIRST") and sp.remaining_m is not None and sp.remaining_m >= 0.05:
            motion += f" ({sp.remaining_m:.1f} m to go)"
    else:
        motion = "no pose"
    if sp.mode == "HOLD" and state in ("APPROACH", "RETURN") and sp.reason:
        verb += f" ({sp.reason})"
    held = bool(res is not None and res.held)
    a["safety"] = {"held": held, "reasons": list(res.reasons) if res is not None else []}
    a["verb"] = "Safety brake" if held else verb
    a["summary"] = f"{verb}: {motion}"
    if held:
        a["summary"] = "SAFETY BRAKE: " + "; ".join(res.reasons) + ". " + a["summary"]
    p = a["setpoint"]
    a["text"] = a["summary"] + (f" (to {p['east']:.1f} E, {p['north']:.1f} N, {p['up']:.1f} m up, "
                                f"yaw {p['yaw_deg']:.0f}°)")
    if sent:
        a["status"] = "SENT"
    elif link.mode in ("shadow",):
        a["status"] = "SHADOW"
    else:
        a["status"] = "BLOCKED"
    gate = link.last_gate if link.last_gate else (False, "")
    a["gate"] = gate[1]
    ok, why = link.gate_preview()
    a["live_gate_preview"] = {"ok": ok, "why": why}
    return a


def phase_text(e: dict) -> str:
    """What a finished phase of the log did: the path flown ('Fly to target: 6.4 -> 0.4 m to go'), the largest turn
    ('Search: turn left, up to 40°'), else its last action."""
    v, r0, r1, t = e.get("verb"), e.get("rem0"), e.get("rem1"), e.get("max_turn")
    if r0 is not None and r1 is not None and r0 - r1 >= 0.2:
        return f"{v}: {r0:.1f} → {r1:.1f} m to go"
    if t is not None and abs(t) >= 3:
        return f"{v}: turn {'left' if t > 0 else 'right'}, up to {abs(t):.0f}°"
    return e.get("summary", "")


class ActionLog:
    """Recent actions for the console, one row per phase: consecutive ticks with the same mission state, verb,
    status and safety hold update the last row (its end time, tick count and latest numbers). Each row also keeps
    what the phase did as a whole (`phase`: path flown, largest turn) for when it is over."""

    def __init__(self, maxlen=300):
        self.items: deque = deque(maxlen=maxlen)
        self._last_key = None
        self._lock = threading.Lock()

    def offer(self, state: str, a: dict | None):
        if a is None:
            return
        key = (state, a.get("verb", a["mode"]), a["status"], a["safety"]["held"])
        latest = {"t_end": a["t"], "summary": a.get("summary", a["text"]), "text": a["text"],
                  "setpoint": a.get("setpoint"), "relative": a.get("relative")}
        turn = (a.get("relative") or {}).get("turn_deg")
        rem = a.get("remaining_m")
        with self._lock:
            if key == self._last_key and self.items:
                e = self.items[-1]
                e.update(latest)
                e["n"] += 1
            else:
                e = {"t": a["t"], "n": 1, "state": state, "status": a["status"], "verb": a.get("verb", a["mode"]),
                     "held": a["safety"]["held"], "rem0": None, "rem1": None, "max_turn": None, **latest}
                self.items.append(e)
                self._last_key = key
            if rem is not None:
                e["rem0"] = rem if e["rem0"] is None else e["rem0"]
                e["rem1"] = rem
            if turn is not None and (e["max_turn"] is None or abs(turn) > abs(e["max_turn"])):
                e["max_turn"] = turn
            e["phase"] = phase_text(e)

    def recent(self, n=40):
        with self._lock:
            return [dict(e) for e in list(self.items)[-n:]]
