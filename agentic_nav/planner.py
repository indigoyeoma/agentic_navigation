"""The flight-band costmap and the map queries made on it; setpoints; holding and turning in place.

There is no route planner here any more (30 November 2026): every way to a place is planned by SUPER in Track Fly
(3-D voxel map, A*, trajectory; agentic_nav/super_goal.py). What remains is what the gate, the reflex, the agent's
move checks and the choice of a hover point need from this stack's own map:

  build_costmap       inflated 2-D grid of the flight band: keep-out (robot radius + margin), soft margin, unknown
  segment_clearance   the smallest distance to an obstacle along a straight segment
  reachable_mask      the free region connected to the vehicle (is there any way there at all)
  approach_goal       a hover point at a stand-off from a target, in that region
  object_edge_point   the near edge of an object in the all-heights footprint
  HoldTurn            hold a point, turn in place (rate limited): what a mission does while it looks or waits
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import wrap_pi
from .mapping import GridSnapshot


@dataclass
class Costmap:
    snap: GridSnapshot
    lethal: np.ndarray          # (nx, ny) uint8
    soft: np.ndarray            # (nx, ny) float32 in [0, 1]
    unknown: np.ndarray         # (nx, ny) uint8
    dist_m: np.ndarray          # (nx, ny) float32 distance to nearest occupied cell
    build_ms: float = 0.0
    suspect: np.ndarray | None = None   # (nx, ny) bool: unconfirmed cells (GridSnapshot.suspect), or None


def build_costmap(snap: GridSnapshot, pcfg) -> Costmap:
    t0 = time.perf_counter()
    free = (~snap.occupied).astype(np.uint8)
    if snap.occupied.any():
        dist = cv2.distanceTransform(free, cv2.DIST_L2, 5).astype(np.float32) * snap.resolution
    else:
        dist = np.full(snap.occupied.shape, 1e3, np.float32)
    r_lethal = pcfg.robot_radius_m + pcfg.safety_margin_m
    lethal = (dist < r_lethal).astype(np.uint8)
    soft = np.clip(1.0 - (dist - r_lethal) / max(pcfg.soft_margin_m, 1e-3), 0.0, 1.0).astype(np.float32)
    soft[lethal.astype(bool)] = 1.0
    unknown = (~snap.known).astype(np.uint8)
    return Costmap(snap, lethal, soft, unknown, dist, (time.perf_counter() - t0) * 1000, snap.suspect)


@dataclass
class Plan:
    """A way to a goal, for display and logs: SUPER's committed trajectory (super_goal.py), sampled."""
    ok: bool
    reason: str
    stamp: float
    start_xy: np.ndarray | None = None
    goal_xy: np.ndarray | None = None
    waypoints: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))   # world xy
    raw_cells: int = 0
    cost: float = math.inf
    length_m: float = 0.0
    plan_ms: float = 0.0
    expansions: int = 0

    def as_dict(self):
        return {"ok": self.ok, "reason": self.reason, "stamp": round(self.stamp, 3),
                "goal_xy": None if self.goal_xy is None else [round(float(v), 3) for v in self.goal_xy],
                "waypoints": [[round(float(x), 3), round(float(y), 3)] for x, y in self.waypoints],
                "length_m": round(self.length_m, 2), "plan_ms": round(self.plan_ms, 1),
                "expansions": self.expansions, "raw_cells": self.raw_cells}


def segment_clearance(cm: Costmap, a_xy, b_xy, step=None) -> float:
    """Smallest distance (m) to an occupied cell along segment a->b."""
    snap = cm.snap
    step = step or snap.resolution / 2
    a, b = np.asarray(a_xy, float), np.asarray(b_xy, float)
    n = max(2, int(np.linalg.norm(b - a) / step) + 1)
    pts = a + (b - a) * np.linspace(0, 1, n)[:, None]
    ij = snap.world_to_cell(pts)
    ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < cm.dist_m.shape[0]) & (ij[:, 1] < cm.dist_m.shape[1])
    if not ok.any():
        return math.inf
    return float(cm.dist_m[ij[ok, 0], ij[ok, 1]].min())


def object_edge_point(snap, target_xy, drone_xy, search_r=0.6, max_extent=3.0):
    """The point of the object at target_xy that is nearest the drone, from an all-heights footprint grid
    (VoxelMap.object_snapshot). The object is the 8-connected blob of occupied cells containing the occupied
    cell nearest target_xy (within search_r), limited to max_extent around target_xy so a touching wall does not
    pull in a whole room. None if nothing is occupied near target_xy (e.g. a flat target on the ground)."""
    occ, res = snap.occupied, snap.resolution
    t = np.asarray(target_xy, float)
    c = snap.world_to_cell(t)
    r = int(math.ceil(search_r / res))
    i0, i1 = max(c[0] - r, 0), min(c[0] + r + 1, occ.shape[0])
    j0, j1 = max(c[1] - r, 0), min(c[1] + r + 1, occ.shape[1])
    if i1 <= i0 or j1 <= j0:
        return None
    sub = np.argwhere(occ[i0:i1, j0:j1])
    if not len(sub):
        return None
    cells = sub + [i0, j0]
    centers = snap.cell_to_world(cells)
    dd = np.linalg.norm(centers - t, axis=1)
    if dd.min() > search_r:
        return None
    seed = tuple(cells[int(np.argmin(dd))])
    lim2 = (max_extent / res) ** 2
    seen, stack = {seed}, [seed]
    while stack:
        i, j = stack.pop()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                n = (i + di, j + dj)
                if n in seen or not (0 <= n[0] < occ.shape[0] and 0 <= n[1] < occ.shape[1]) or not occ[n]:
                    continue
                if (n[0] - c[0]) ** 2 + (n[1] - c[1]) ** 2 > lim2:
                    continue
                seen.add(n)
                stack.append(n)
    blob = snap.cell_to_world(np.array(list(seen)))
    return blob[int(np.argmin(np.linalg.norm(blob - np.asarray(drone_xy, float), axis=1)))]


def reachable_mask(cm: Costmap, start_xy, escape_radius_m: float) -> np.ndarray | None:
    """The free region connected to start_xy in the flight band (bool, the costmap's shape); None if the start is
    outside the map. A map query, not a route: "is there any way there through cells outside the keep-out zones"
    (4-connected; when the start lies inside a keep-out zone, its cells within escape_radius_m of the start count as
    free, so a vehicle that is already close to something can leave). SUPER plans the actual way (in 3-D)."""
    snap = cm.snap
    s = snap.world_to_cell(start_xy)
    if not snap.inside(s):
        return None
    lethal = cm.lethal.astype(bool)
    allow = ~lethal
    if lethal[s[0], s[1]]:
        r = escape_radius_m / snap.resolution
        i0, i1 = max(int(s[0] - r) - 1, 0), min(int(s[0] + r) + 2, allow.shape[0])
        j0, j1 = max(int(s[1] - r) - 1, 0), min(int(s[1] + r) + 2, allow.shape[1])
        ii, jj = np.ogrid[i0:i1, j0:j1]
        allow[i0:i1, j0:j1] |= ((ii - s[0]) ** 2 + (jj - s[1]) ** 2) <= r * r
    _, lab = cv2.connectedComponents(allow.astype(np.uint8), connectivity=4)
    return lab == lab[s[0], s[1]]


def choose_standoff_goal(cm: Costmap, target_xy, drone_xy, standoff: float, max_extra=1.5, reachable=None,
                         min_extra=0.0):
    """Hover point `standoff` m from the target on the drone's side; if that cell is forbidden, the closest-to-drone
    free point on rings of radius standoff+min_extra .. standoff+max_extra.

    reachable (reachable_mask): only points the drone can get to count. A free spot no free region connects to the
    drone (a pocket between a desk and a chair, the far side of a wall) is not offered although other spots are. Spots the camera has seen free are preferred: an unseen one (often behind the target)
    is taken only if no ring has a seen one."""
    t, d = np.asarray(target_xy, float), np.asarray(drone_xy, float)
    v = d - t
    dist = float(np.linalg.norm(v))
    base = math.atan2(v[1], v[0]) if dist > 1e-6 else 0.0
    snap = cm.snap
    for seen_only in (True, False):
        for extra in np.arange(min_extra, max_extra + 1e-9, snap.resolution * 2):
            r = standoff + extra
            best, best_cost = None, math.inf
            for k in range(36):
                off = (k + 1) // 2 * (1 if k % 2 else -1) * math.radians(10)   # 0, +10, -10, +20, ...
                a = base + off
                p = t + r * np.array([math.cos(a), math.sin(a)])
                ij = snap.world_to_cell(p)
                if not snap.inside(ij) or cm.lethal[ij[0], ij[1]]:
                    continue
                if reachable is not None and not reachable[ij[0], ij[1]]:
                    continue
                if seen_only and not snap.known[ij[0], ij[1]]:
                    continue
                c = float(np.linalg.norm(p - d)) + 2.0 * abs(off) + extra
                if c < best_cost:
                    best, best_cost = p, c
            if best is not None:
                return best
    return None


FALLBACK_EXTRA_M = 3.0      # approach_goal: how much farther than the usual rings a reachable hover point is looked for


def approach_goal(cm: Costmap, pcfg, target_xy, drone_xy, standoff: float, max_extra=1.5, reachable=None):
    """Where the drone should hover for a target, and how that point was found:
        (point, "standoff")  on the usual rings (standoff .. standoff+max_extra), reachable
        (point, "farther")   no reachable spot on those rings; the nearest reachable one up to FALLBACK_EXTRA_M farther
        (None, "none")       nothing reachable within standoff+max_extra+FALLBACK_EXTRA_M
    reachable defaults to reachable_mask from drone_xy (the escape rule included)."""
    if reachable is None:
        reachable = reachable_mask(cm, drone_xy, pcfg.escape_radius_m)
    p = choose_standoff_goal(cm, target_xy, drone_xy, standoff, max_extra, reachable=reachable)
    if p is not None:
        return p, "standoff"
    if reachable is None:                         # the drone is outside the map: nothing to reach
        return None, "none"
    # farther rings, but only those closer to the target than the drone already is (else 'the nearest reachable
    # spot' is where the drone hovers now, and the 'route' gets it no closer)
    far = min(standoff + max_extra + FALLBACK_EXTRA_M, fallback_limit(target_xy, drone_xy))
    lo = max_extra + cm.snap.resolution * 2
    if far - standoff < lo:
        return None, "none"
    p = choose_standoff_goal(cm, target_xy, drone_xy, standoff, far - standoff, reachable=reachable, min_extra=lo)
    return (p, "farther") if p is not None else (None, "none")


def fallback_limit(target_xy, drone_xy, gain_m=0.3) -> float:
    """approach_goal's farther rings stop this far from the target: gain_m closer than the drone is now."""
    return float(np.linalg.norm(np.asarray(drone_xy, float)[:2] - np.asarray(target_xy, float)[:2])) - gain_m


@dataclass
class Setpoint:
    xyz: np.ndarray
    yaw: float
    mode: str          # FOLLOW / YAW_FIRST / HOLD
    reason: str = ""
    remaining_m: float | None = None    # distance still to fly (FOLLOW toward a goal), for the action text


class HoldTurn:
    """Hold a point and turn in place, rate limited (max_yaw_rate_deg_s). Missions use it while they look, think or
    wait; flying somewhere is SUPER's (super_goal.py)."""

    def __init__(self, fcfg):
        self.cfg = fcfg
        self.sp_xy = None
        self.sp_yaw = None

    def reset(self, pose_xy, yaw):
        self.sp_xy, self.sp_yaw = np.asarray(pose_xy, float).copy(), float(yaw)

    def hold(self, alt: float, reason: str, pose_xy=None, yaw=None) -> Setpoint:
        if self.sp_xy is None:
            self.reset(pose_xy, yaw)
        return Setpoint(np.array([self.sp_xy[0], self.sp_xy[1], alt]), self.sp_yaw, "HOLD", reason)

    def turn_to(self, yaw_target: float, alt: float, dt: float, pose_xy=None, yaw=None) -> Setpoint:
        """Rotate in place (rate limited) toward yaw_target."""
        if self.sp_xy is None:
            self.reset(pose_xy, yaw)
        dyaw = wrap_pi(yaw_target - self.sp_yaw)
        max_dyaw = math.radians(self.cfg.max_yaw_rate_deg_s) * dt
        self.sp_yaw = wrap_pi(self.sp_yaw + float(np.clip(dyaw, -max_dyaw, max_dyaw)))
        return Setpoint(np.array([self.sp_xy[0], self.sp_xy[1], alt]), self.sp_yaw, "YAW_FIRST", "turning")
