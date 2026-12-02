"""follow_person: follow one person, chosen by a description or a click.

Who does what:

  Molmo2          points at "the person in the red jacket" in one image (the *what*).
  Track Fly       has a box and a range for every person in every image; once told which one, its belief
                  tracker holds that person through occlusion and look-alikes, and its follower works out
                  where to stand to keep them in view, how to get there, and what to do when they are lost
                  (track_fly/: belief.py, the tracker; super_follow.py, SUPER as the planner).
  this mission    hands Molmo2's point over to Track Fly (the point is in an image that is seconds old by
                  the time it arrives: the box under it is followed through the images since), asks the
                  operator, and then turns the follower's proposal into setpoints for *this* stack's gate
                  and link. Nothing reaches the autopilot except through them.

    INIT -> [TAKEOFF] -> SELECT -> [WAIT_APPROVAL] -> FOLLOW -> DONE | ABORTED

The follower proposes a velocity and a yaw rate 20 times a second. The setpoint is the point the vehicle
would reach at that velocity in follow.carrot_s (a position target leading the vehicle, as for every other
mission, so the gate checks it the same way), with the heading led by follow.yaw_lead_s of the yaw rate.
While the follower holds, searches by turning or says it has no target, the vehicle holds its position.

The proposal's vertical velocity is flown too (z = the vehicle's height + vz * carrot_s): SUPER plans in 3-D and
a setpoint pinned to the mission altitude would leave the height it checked. On the bench (parked) nothing flies
and the mission altitude is used. Track Fly started with goal_source:=both follows the person only while no
external goal is held: the mission cancels any (an agent mission's that did not end cleanly) when it starts, and
holds while Track Fly still flies to one.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .geometry import wrap_pi
from .mission import TERMINAL, Goal, Mission, MissionSpec
from .planner import Setpoint
from .vlm import Sighting

SELECT_MIN_CONFIDENCE = 0.6      # Track Fly's own rule for a selection (its dashboard's click)
SELECT_MAX_SIGMA_M = 1.5
MOVING_STATES = ("FOLLOW", "RETREAT", "SEARCH", "AT_VIEWPOINT")


def box_iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def box_under(items, u, v):
    """Index of the smallest person box containing pixel (u, v), or None."""
    best = None
    for i, m in enumerate(items):
        x1, y1, x2, y2 = m["box"]
        if x1 <= u <= x2 and y1 <= v <= y2:
            area = (x2 - x1) * (y2 - y1)
            if best is None or area < best[0]:
                best = (area, i)
    return None if best is None else best[1]


def chain_to_latest(batches, start: int, index: int, min_iou: float):
    """Follow one person's box from batches[start] through every later image to the newest one, by overlap.

    People move a few pixels between images 66 ms apart, so the box that overlaps most is the same person; a
    link weaker than min_iou (they left the view, or were not detected for an image: that image is skipped,
    up to five in a row) breaks the chain. Returns the index in the newest batch, or None."""
    box, missed = batches[start][2][index]["box"], 0
    current = index
    for k in range(start + 1, len(batches)):
        items = batches[k][2]
        scored = [(box_iou(box, m["box"]), i) for i, m in enumerate(items)]
        best = max(scored, default=(0.0, None))
        if best[0] >= min_iou:
            current, box, missed = best[1], items[best[1]]["box"], 0
        else:
            current, missed = None, missed + 1
            if missed > 5:
                return None
    return current


PERSON_WORDS = ("person", "man", "woman", "boy", "girl", "guy", "lady", "child", "kid", "pilot", "operator",
                "someone", "somebody", "human", "pedestrian", "people")


def person_phrase(description: str) -> str:
    """What Molmo2 is asked to point at: the description, made to name a person if it does not ("red jacket"
    -> "person red jacket", "in the red jacket" -> "person in the red jacket")."""
    d = " ".join(description.strip().split())
    low = d.lower()
    for art in ("the ", "a ", "an "):
        if low.startswith(art):
            d, low = d[len(art):], low[len(art):]
    words = low.replace(",", " ").split()
    return d if any(w in PERSON_WORDS for w in words) else f"person {d}"


def selection_problem(item) -> str | None:
    """Why this person cannot be selected yet (None: they can)."""
    if item["position"] is None:
        return "that person has no range estimate in this image"
    if item["confidence"] < SELECT_MIN_CONFIDENCE:
        return f"detection confidence {item['confidence']:.2f} is below the {SELECT_MIN_CONFIDENCE:.2f} needed to select"
    if item["sigma_m"] > SELECT_MAX_SIGMA_M:
        return f"range is too uncertain (+-{item['sigma_m']:.1f} m)"
    return None


class FollowMission(Mission):
    TYPES = ("follow_person",)

    def __init__(self, spec: MissionSpec, cfg, api):
        super().__init__(spec, cfg, api)
        self.spine = getattr(api, "spine", None)
        if self.spine is None:
            raise ValueError("follow_person needs Track Fly's person tracker (the spine link)")
        self.fcfg = cfg.follow
        self.alt = spec.altitude_m if spec.altitude_m is not None else cfg.follow.altitude_m
        self.candidate = None            # {"stamp_ns", "index", "box", "position", "why"}: who would be selected
        self.select_note = "looking for people"
        self.pointed = None              # (frame stamp, u, v) Molmo2's point or the operator's click
        self.click = None                # (u, v) from the console
        self.selected_t = None           # when the selection was published
        self.select_tries = 0
        self.lost_since = None
        self.follow_started = None
        self.last_state = None
        self.track_id = None
        self.stats = {"moving_s": 0.0, "holding_s": 0.0, "search_s": 0.0, "proposal_gaps": 0}

    # ------------------------------------------------------------------ external input
    def select_at(self, u: float, v: float) -> bool:
        """The operator clicked a person in the camera view (console)."""
        if self.state not in ("SELECT", "WAIT_APPROVAL"):
            return False
        self.click = (float(u), float(v))
        return True

    def on_frame_reset(self, fn):
        # Track Fly moves its own belief with the frame; nothing here is in world coordinates for longer
        # than one tick, except the home the fence does not use.
        if self.home_xy is not None:
            self.home_xy = np.asarray(fn(self.home_xy), float)
        self.event("frame", "pose frame jumped: the tracker carries the person into the new frame")

    # ------------------------------------------------------------------ main
    def _begin_main(self, inp):
        if hasattr(self.spine, "cancel_goal"):
            self.spine.cancel_goal("*")              # Track Fly (goal_source both) back to the person
        self._to("SELECT", (f"who to follow: {self.spec.target!r}" if self.spec.target.strip()
                            else "waiting for the operator to click the person"))

    def _hold_here(self, inp, reason, yaw_rate=0.0):
        p = inp.pose
        yaw = wrap_pi(p.yaw + yaw_rate * self.fcfg.yaw_lead_s)
        z = self.alt if self.api.parked() else float(p.t[2])
        return Setpoint(np.array([p.t[0], p.t[1], z]), yaw, "HOLD", reason)

    # ---------------------------------------------------------------- SELECT
    def _candidate_from_point(self, stamp: float, u: float, v: float) -> str | None:
        """Find the person under a pixel of an image taken at `stamp` and follow them to the newest image.
        Sets self.candidate; returns why not when there is none."""
        batches = self.spine.batches()
        if not batches or time.time() - batches[-1][1] > 1.0:
            return "no fresh person measurements from Track Fly (is its detector running?)"
        k = min(range(len(batches)), key=lambda i: abs(batches[i][0] * 1e-9 - stamp))
        if abs(batches[k][0] * 1e-9 - stamp) > 0.25:
            return "no person measurement for the image that was pointed at"
        i = box_under(batches[k][2], u, v)
        if i is None:
            return "no person box under that point"
        j = chain_to_latest(batches, k, i, self.fcfg.select_iou)
        if j is None:
            return "that person is no longer in view"
        item = batches[-1][2][j]
        why = selection_problem(item)
        self.candidate = {"stamp_ns": batches[-1][0], "index": j, "box": item["box"], "position": item["position"],
                          "sigma_m": item["sigma_m"], "range_source": item["range_source"], "problem": why}
        return why

    def _refresh_candidate(self) -> bool:
        """Carry the candidate to the newest image (a selection must name an item of the tracker's latest batch)."""
        c = self.candidate
        if c is None:
            return False
        batches = self.spine.batches()
        start = next((k for k in range(len(batches)) if batches[k][0] == c["stamp_ns"]), None)
        if start is None:
            self.candidate = None
            return False
        j = chain_to_latest(batches, start, c["index"], self.fcfg.select_iou)
        if j is None:
            self.candidate = None
            return False
        item = batches[-1][2][j]
        self.candidate = {"stamp_ns": batches[-1][0], "index": j, "box": item["box"], "position": item["position"],
                          "sigma_m": item["sigma_m"], "range_source": item["range_source"],
                          "problem": selection_problem(item)}
        return True

    def _publish_selection(self) -> bool:
        if not self._refresh_candidate() or self.candidate["problem"] is not None:
            return False
        c = self.candidate
        self.spine.select_person(c["stamp_ns"], c["index"])
        self.selected_t = time.time()
        self.select_tries += 1
        return True

    def _tick_select(self, inp, sightings):
        sp = self._hold_here(inp, "selecting the person")
        now = time.time()
        if now - self.state_t > self.fcfg.select_timeout_s and self.selected_t is None and self.candidate is None:
            self.abort(f"nobody selected within {self.fcfg.select_timeout_s:.0f} s ({self.select_note})")
            return sp
        if not self.spine.tracker_alive():
            self.select_note = "Track Fly's person tracker is not running"
            return sp
        # a selection was published: wait for the tracker to take it
        if self.selected_t is not None:
            t = self.spine.target()
            if t is not None and t.status in ("acquiring", "tracking") and t.received >= self.selected_t - 0.2:
                self._start_follow(t)
                return sp
            if now - self.selected_t > 1.5:           # refused (the batch moved on): choose again
                self.selected_t = None
                if self.select_tries >= 5:
                    self.abort("the tracker did not accept the selection (5 tries)")
            return sp
        # the operator's click
        if self.click is not None:
            (u, v), self.click = self.click, None
            b = self.spine.latest_batch()
            why = self._candidate_from_point(b[0] * 1e-9, u, v) if b is not None else "no fresh person measurements"
            self.select_note = why or "person chosen by the operator's click"
            self.event("select", f"click at ({u:.0f}, {v:.0f}): {self.select_note}")
        # Molmo2's point
        for req, res in sightings:
            if not isinstance(res, Sighting) or req.tag != "select":
                continue
            if not res.points_px:
                self.select_note = f"Molmo2 sees no {self.spec.target!r} ({res.reason})"
                self.event("select", self.select_note)
                continue
            u, v = res.points_px[0]
            why = self._candidate_from_point(res.stamp, u, v)
            self.select_note = why or f"Molmo2 pointed at {self.spec.target!r}"
            self.event("select", f"Molmo2 point ({u:.0f}, {v:.0f}) of {len(res.points_px)}: {self.select_note}")
        if self.candidate is not None:
            if not self._refresh_candidate():
                self.select_note = "the chosen person left the view; choosing again"
            elif self.candidate["problem"] is None:
                if self.require_approval:
                    self.approved = None             # a fresh decision: a late click meant for an earlier request
                    self._to("WAIT_APPROVAL", "person chosen; waiting for the operator")   # must not answer this one
                elif self._publish_selection():
                    self.event("select", "selection sent to the tracker")
                return sp
            else:
                self.select_note = self.candidate["problem"]
        if (self.candidate is None and self.spec.target.strip() and not self.waiting_vlm and inp.frame is not None
                and self.spine.latest_batch() is not None and self.spine.latest_batch()[2]):
            # ask only while somebody is in view: Molmo2 would otherwise point at nothing 1 time in 24
            if self.api.request_locate(person_phrase(self.spec.target), inp.frame, self.cfg.vlm.acquire_max_crops,
                                       None, "select"):
                self.waiting_vlm = True
        elif self.candidate is None and not self.spec.target.strip():
            # no description: adopt a person the operator already selected in Track Fly's dashboard
            t = self.spine.target()
            if t is not None and t.status in ("acquiring", "tracking"):
                self._start_follow(t)
        return sp

    def _tick_wait_approval(self, inp, sightings):
        sp = self._hold_here(inp, "waiting for approval of the person")
        if self.click is not None:                    # the operator picked someone else
            self.candidate = None
            self._to("SELECT", "the operator clicked another person")
            return sp
        if not self._refresh_candidate():
            self._to("SELECT", "the chosen person left the view")
            return sp
        if self.approved is True:
            self.approved = None
            self._to("SELECT", "approved by operator")
            if self._publish_selection():
                self.event("select", "selection sent to the tracker")
        elif self.approved is False:
            self.abort("person rejected by operator")
        return sp

    def _start_follow(self, target):
        self.track_id = target.track_id
        self.follow_started = time.time()
        self.goal = Goal(target.position.copy(), time.time(), "track")
        self._to("FOLLOW", f"following person #{target.track_id} at {np.round(target.position[:2], 1).tolist()}")

    # ---------------------------------------------------------------- FOLLOW
    def _tick_follow(self, inp, sightings):
        p, f = inp.pose, self.fcfg
        t = self.spine.target()
        now = time.time()
        if t is not None:
            self.goal.target_w = t.position.copy()
            self.goal.confirmed_t = t.last_observed
            self.goal.source = "track"
        if t is None or t.status == "lost":
            self.lost_since = self.lost_since or now
            if now - self.lost_since > f.lost_abort_s:
                self.abort(f"the person was lost for {f.lost_abort_s:.0f} s")
                return self._hold_here(inp, "person lost")
        else:
            self.lost_since = None
        prop = self.spine.follower(p.yaw, f.proposal_timeout_s)
        guard = self._close_guard(inp, t, prop)
        if guard is not None:
            return guard
        if prop is None:
            self.stats["proposal_gaps"] += 1
            self.last_state = None
            return self._hold_here(inp, "no fresh proposal from Track Fly's follower")
        if getattr(prop, "goal_source", "person") != "person":
            self.stats["proposal_gaps"] += 1
            return self._hold_here(inp, "Track Fly's follower is flying to an external goal, not after the person: "
                                        "holding (it is cancelled at the start of this mission)")
        if prop.state != self.last_state:
            self.event("follow", f"{prop.state}: {prop.reason}")
            self.last_state = prop.state
        speed = float(np.linalg.norm(prop.velocity_w[:2]))
        key = "search_s" if prop.state == "SEARCH" else ("moving_s" if speed > 0.05 else "holding_s")
        self.stats[key] += inp.dt
        if prop.state not in MOVING_STATES or (speed < 0.02 and abs(prop.velocity_w[2]) < 0.02):
            return self._hold_here(inp, f"{prop.state}: {prop.reason}", prop.yaw_rate)
        lead = prop.velocity_w * f.carrot_s
        z = self.alt if self.api.parked() else float(p.t[2] + lead[2])
        yaw = wrap_pi(p.yaw + prop.yaw_rate * f.yaw_lead_s)
        return Setpoint(np.array([p.t[0] + lead[0], p.t[1] + lead[1], z]), yaw, "FOLLOW",
                        f"{prop.state}: {prop.reason}", None)

    def _close_guard(self, inp, t, prop):
        """Back away from the person, facing them, when the follower would not:

        * they are inside the keep-out (plus 0.5 m) and the tracker has lost them or only predicts them, or the
          follower is silent. Track Fly's follower retreats only from a person it tracks, and a person who walks up
          to the vehicle is lost first, when they no longer fit in the image (simulated: lost at 1.35 m, then the
          follower searched, turning, while they walked to 0.12 m);
        * they walk toward the vehicle (faster than 0.3 m/s) inside the person zone (4 m): back away a little faster
          than they come, up to the follower's speed. The follower itself retreats only from inside the keep-out,
          from rest, and the person was 1.3 m away when it had backed off (simulated).
        The step moves away, so the gate's keep-out lets it through; clearance behind is checked as for any step."""
        if t is None or (prop is not None and prop.state == "RETREAT"):
            return None
        p, s = inp.pose, self.cfg.safety
        d_vec = p.t[:2] - t.position[:2]
        dist = float(np.linalg.norm(d_vec))
        if dist >= s.person_zone_m:
            return None
        away = d_vec / dist if dist > 1e-3 else np.array([math.cos(p.yaw + math.pi), math.sin(p.yaw + math.pi)])
        uncertain = t.status in ("lost", "predicted") or prop is None
        if uncertain and dist < s.person_keepout_m + 0.5:
            if t.status == "lost" and time.time() - t.last_observed > self.cfg.spine.lost_keepout_s:
                return None
            speed = self.fcfg.close_retreat_m_s
        elif t.status in ("tracking", "acquiring") and float(t.velocity[:2] @ away) > 0.3:
            # `away` points from the person to the vehicle: their speed along it is how fast they come
            speed = min(max(float(t.velocity[:2] @ away) + 0.3, self.fcfg.close_retreat_m_s), 1.5)
        else:
            return None
        lead = away * speed * self.fcfg.carrot_s
        z = self.alt if self.api.parked() else float(p.t[2])
        face = math.atan2(-d_vec[1], -d_vec[0]) if dist > 1e-3 else p.yaw
        self.stats["close_retreat_s"] = self.stats.get("close_retreat_s", 0.0) + inp.dt
        why = (f"the person ({t.status}) is {dist:.1f} m away, inside the keep-out: backing away" if uncertain and
               dist < s.person_keepout_m + 0.5 else
               f"the person walks toward the vehicle, {dist:.1f} m away: backing away at {speed:.1f} m/s")
        if self.last_state != "CLOSE":
            self.event("follow", why)
            self.last_state = "CLOSE"
        return Setpoint(np.array([p.t[0] + lead[0], p.t[1] + lead[1], z]), face, "FOLLOW", why, None)

    def info(self) -> dict:
        d = super().info()
        t = self.spine.target() if self.spine is not None else None
        prop = self.spine.follower() if self.spine is not None else None
        d["follow"] = {"select_note": self.select_note, "candidate": self.candidate, "track_id": self.track_id,
                       "person": None if t is None else t.as_dict(),
                       "follower": None if prop is None else {"state": prop.state, "reason": prop.reason,
                                                              "intent": prop.intent, "search": prop.search},
                       "lost_s": None if self.lost_since is None else round(time.time() - self.lost_since, 1),
                       "stats": {k: (round(v, 1) if isinstance(v, float) else v) for k, v in self.stats.items()},
                       "following_s": None if self.follow_started is None else round(time.time() - self.follow_started, 1)}
        return d
