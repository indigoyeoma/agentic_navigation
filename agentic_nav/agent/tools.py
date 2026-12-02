"""The deterministic tools of the agent harness.

After AgenticNav (arXiv 2606.10577): the model never emits a motion. It names a pixel; these functions turn
the pixel into metric facts (query_depth) or into one validated, bounded move (move_to), and say why not
when they refuse. Nothing here calls a model, and nothing here moves the vehicle: move_to returns a route the
mission then flies through the same follower and gate as every other mission.

    pixel (view, u, v)  --depth-->  3D point  --stopping margin, step limit, quantum-->  (bearing, distance)
                                              --map: clearance, route, fence, people-->  Execute | Reselect(why)

Differences from the paper, and why:
  * the paper checks a straight forward corridor in the depth image; here the check is on the 3D map both
    sensors built (camera and LiDAR). A blocked straight line is accepted when the goal lies in the free region
    connected to the vehicle (reachable_mask): SUPER plans the way around in 3-D when the move is flown, and a
    move SUPER cannot fly ends early and is reported to the model (agent/mission.py). Until 30 November 2026 a
    2-D A* route decided this (and refused ways round longer than 1.6 x the move + 1 m); that planner is gone;
  * a pixel without depth (farther than the camera measures, outdoors most of the image) is not refused: it
    is a bearing, flown one full step along (the map decides how far that step can go);
  * a pixel on the ground is a place, not a surface to stop short of: no stopping margin.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..geometry import wrap_pi
from ..planner import Plan, reachable_mask, segment_clearance
from ..safety import segment_distance

VIEW_NAMES = ("A", "B", "C", "D", "E", "F")
# The views of a decision point, by how many are taken: name -> (heading relative to the decision heading in
# degrees, left positive; the word the model reads). The D435i's colour stream at 640 x 480 sees 56 degrees
# across (fx = 604 px): four views a quarter turn apart leave 34 degree gaps between them, six leave 4.
LAYOUTS = {
    1: {"A": (0.0, "ahead")},
    4: {"A": (0.0, "ahead"), "B": (90.0, "left"), "C": (180.0, "behind"), "D": (-90.0, "right")},
    6: {"A": (0.0, "ahead"), "B": (60.0, "front-left"), "C": (120.0, "back-left"), "D": (180.0, "behind"),
        "E": (-120.0, "back-right"), "F": (-60.0, "front-right")},
}
LOOK_DIRS = {"B": (90.0, "left"), "C": (180.0, "behind"), "D": (-90.0, "right")}    # the look tool (one-view mode)


def view_layout(n: int) -> dict:
    return LAYOUTS[int(n)]
SKY_RAY_Z = 0.21                                       # a ray without depth rising more than 12 deg is sky
GROUND_BAND_M = 0.3                                    # a pointed spot this close to ground height is the ground


@dataclass
class View:
    """One image of a decision point, with what is needed to turn its pixels into world points."""
    name: str                    # A | B | C | D
    color: np.ndarray            # (H, W, 3) RGB
    depth: np.ndarray            # (H, W) metres, 0 = no measurement
    pose: object                 # geometry.Pose of the vehicle when the image was taken
    cam: object                  # geometry.CameraModel
    stamp: float = 0.0


@dataclass
class MoveResult:
    """What move_to decided. ok: the move may be flown (Execute); otherwise `reason` is fed back (Reselect)."""
    ok: bool
    reason: str
    code: str = ""               # execute | no_depth_ray | too_close | blocked | fence | person | no_map | off_image
    bearing_deg: float | None = None      # of the move, left of the vehicle's heading positive
    distance_m: float | None = None       # of the move (rho)
    target_range_m: float | None = None   # horizontal distance to the pointed surface (None: beyond depth range)
    goal_xy: np.ndarray | None = None
    target_w: np.ndarray | None = None    # the pointed 3D point (None: bearing only)
    far: bool = False
    on_ground: bool = False
    shortened_m: float = 0.0              # how much shorter than asked the map allowed
    route_m: float | None = None
    clearance_m: float | None = None
    plan: Plan | None = field(default=None, repr=False)     # what is shown until SUPER's trajectory arrives

    def text(self) -> str:
        """One line for the model (and the operator's trace)."""
        if not self.ok:
            return f"Reselect: {self.reason}"
        turn = bearing_words(self.bearing_deg)
        extra = f" (the map allowed {self.shortened_m:.1f} m less than asked)" if self.shortened_m > 0.01 else ""
        return f"Execute: fly {self.distance_m:.2f} m, {turn}{extra}"

    def as_dict(self) -> dict:
        r = lambda v: None if v is None else round(float(v), 2)    # noqa: E731
        return {"ok": self.ok, "code": self.code, "reason": self.reason, "bearing_deg": r(self.bearing_deg),
                "distance_m": r(self.distance_m), "target_range_m": r(self.target_range_m), "far": self.far,
                "on_ground": self.on_ground, "shortened_m": r(self.shortened_m), "route_m": r(self.route_m),
                "clearance_m": r(self.clearance_m),
                "goal_xy": None if self.goal_xy is None else [r(v) for v in self.goal_xy],
                "target_w": None if self.target_w is None else [r(v) for v in self.target_w]}


def bearing_words(bearing_deg: float) -> str:
    """A direction relative to "ahead" (view A's direction), for the model: left positive."""
    b = float(bearing_deg)
    if abs(b) < 8:
        return "straight ahead"
    if abs(b) > 172:
        return "straight behind"
    return f"{abs(b):.0f} deg to the {'left' if b > 0 else 'right'} of ahead"


def depth_stats(depth: np.ndarray, u: float, v: float, win: int = 5, min_d: float = 0.1, max_d: float = 20.0):
    """Metric depth around a pixel: {n, min, mean, median} over the valid values of a win x win patch (the
    paper's 5 x 5), or None when fewer than a fifth of the patch has a measurement (a hole, an edge, the sky)."""
    h, w = depth.shape
    x, y = int(round(u)), int(round(v))
    if not (0 <= x < w and 0 <= y < h):
        return None
    r = win // 2
    patch = depth[max(0, y - r):min(h, y + r + 1), max(0, x - r):min(w, x + r + 1)]
    valid = patch[(patch > min_d) & (patch < max_d)]
    if valid.size < max(3, patch.size // 5):
        return None
    return {"n": int(valid.size), "min": float(valid.min()), "mean": float(valid.mean()),
            "median": float(np.median(valid))}


def quantize_step(distance_m: float, margin_m: float, max_step_m: float, quantum_m: float) -> float:
    """rho = quantum * floor(min(max_step, max(0, distance - margin)) / quantum)   (AgenticNav, eq. for move_to)."""
    usable = min(max_step_m, max(0.0, distance_m - margin_m))
    return quantum_m * math.floor(usable / quantum_m + 1e-9)


def pixel_target(view: View, u: float, v: float, min_d: float, max_d: float):
    """A pixel of a view as (world point or None, unit horizontal direction from the camera or None, stats).
    The direction exists whenever the pixel's ray is not close to vertical."""
    stats = depth_stats(view.depth, u, v, min_d=min_d, max_d=max_d)
    R, t = view.cam.cam_to_world(view.pose)
    ray = R @ view.cam.deproject(u, v, 1.0)
    ray = ray / np.linalg.norm(ray)
    h = float(np.linalg.norm(ray[:2]))
    direction = ray[:2] / h if h > 0.17 else None           # within 10 deg of straight up or down: no bearing
    point = None if stats is None else R @ view.cam.deproject(u, v, stats["median"]) + t
    return point, direction, stats, ray


def resolve_move(view: View, u: float, v: float, pose, cfg, cm, *, home_xy=None, people_xy=(),
                 ground_z: float | None = None, ref_yaw: float | None = None) -> MoveResult:
    """move_to(view, u, v): the one validated move toward what the pixel shows, from the vehicle's present pose.

    cfg: the stack's Config (agent, safety, geofence, camera, map, planner). cm: the current costmap (None: no
    map yet, nothing is executable). home_xy: the geofence's anchor. ref_yaw: the heading
    the reported bearing is relative to (view A's direction, which is "ahead" for the model; default: the
    vehicle's present heading)."""
    a, s = cfg.agent, cfg.safety
    h, w = view.depth.shape
    if not (0 <= u < w and 0 <= v < h):
        return MoveResult(False, "that point is outside the image", "off_image")
    p_xy = np.asarray(pose.t[:2], float)
    gz = cfg.map.ground_z_m if ground_z is None else ground_z
    point, direction, stats, ray = pixel_target(view, u, v, cfg.camera.min_depth_m, cfg.camera.max_depth_m)
    far = point is None
    on_ground = False
    if far:
        if direction is None or ray[2] > SKY_RAY_Z:
            return MoveResult(False, "that point has no distance and lies above the horizon (sky, or a ceiling beyond "
                                     "the depth range): point at a place or an object", "no_depth_ray")
        dirn, dist, margin = direction, math.inf, 0.0
    else:
        d = point[:2] - p_xy
        dist = float(np.linalg.norm(d))
        if dist < 1e-3:
            return MoveResult(False, "that point is directly below the vehicle", "too_close", target_w=point,
                              target_range_m=dist)
        dirn = d / dist
        on_ground = bool(point[2] < gz + GROUND_BAND_M)
        margin = 0.0 if on_ground else a.stop_margin_m
    bearing = math.degrees(wrap_pi(math.atan2(dirn[1], dirn[0]) - (pose.yaw if ref_yaw is None else ref_yaw)))
    rho = quantize_step(dist, margin, a.max_step_m, a.step_quantum_m)
    base = dict(bearing_deg=bearing, target_range_m=None if far else dist, target_w=point, far=far,
                on_ground=on_ground)
    if rho < a.min_step_m - 1e-9:
        return MoveResult(False, f"the drone is already {dist:.1f} m from that"
                                 + ("" if on_ground else f" (it keeps {margin:.1f} m from surfaces)")
                                 + ": no move is needed. If the instruction ends here, call stop; otherwise point at "
                                   "the next place", "too_close", distance_m=rho, **base)
    if cm is None:
        return MoveResult(False, "there is no map yet to check the move against", "no_map", distance_m=rho, **base)
    need = s.min_clearance_m
    here = segment_clearance(cm, p_xy, p_xy)
    region = reachable_mask(cm, p_xy, cfg.planner.escape_radius_m)
    asked, last_why, last_code = rho, "", "blocked"
    while rho >= a.min_step_m - 1e-9:
        goal = p_xy + dirn * rho
        why = code = None
        if home_xy is not None and float(np.linalg.norm(goal - np.asarray(home_xy, float)[:2])) > cfg.geofence.radius_m:
            why, code = f"that is outside the {cfg.geofence.radius_m:.0f} m geofence", "fence"
        else:
            for q in people_xy:
                dq = segment_distance(q, p_xy, goal)
                if dq < s.person_keepout_m and dq < float(np.linalg.norm(p_xy - np.asarray(q, float)[:2])) - 1e-6:
                    why, code = (f"that passes {dq:.1f} m from a person (the keep-out is {s.person_keepout_m:.1f} m)",
                                 "person")
                    break
        if why is None:
            clear = segment_clearance(cm, p_xy, goal)
            gij = cm.snap.world_to_cell(goal)
            connected = (region is not None and cm.snap.inside(gij) and bool(region[gij[0], gij[1]]))
            if connected and (clear >= need or clear >= here - 1e-6):
                line = Plan(True, "straight line (SUPER plans the way when the move is flown)", 0.0, p_xy.copy(),
                            goal.copy(), np.array([p_xy, goal]), length_m=rho)
                return MoveResult(True, "", "execute", distance_m=rho, goal_xy=goal, shortened_m=asked - rho,
                                  route_m=rho, clearance_m=clear, plan=line, **base)
            if connected:
                # the straight line passes an obstacle, but free space connects the goal to the vehicle: SUPER
                # plans the way round (in 3-D); if it cannot, the move ends early and the model is told
                line = Plan(True, "around an obstacle (SUPER plans the way when the move is flown)", 0.0, p_xy.copy(),
                            goal.copy(), np.array([p_xy, goal]), length_m=rho)
                return MoveResult(True, "", "execute", distance_m=rho, goal_xy=goal, shortened_m=asked - rho,
                                  route_m=None, clearance_m=clear, plan=line, **base)
            why = ("that way is blocked: no free space in the map connects that point to the drone"
                   if clear < need else "that point is not in free space the drone can reach")
            code = "blocked"
        last_why, last_code = why, code
        rho = round(rho - a.step_quantum_m, 6)
    if last_code == "blocked" and not far and dist <= a.max_step_m:
        return MoveResult(False, f"the drone is {dist:.1f} m from that and cannot get closer (it keeps {need:.2f} m "
                                 "from every obstacle). If the instruction ends at it, call stop; otherwise point at "
                                 "open floor or at the next place", "at_target", distance_m=asked, **base)
    return MoveResult(False, f"{last_why}. Point at open floor or at something with free space in front of it",
                      last_code, distance_m=asked, **base)


def query_depth(view: View, points_px, pose, cfg, cm, *, home_xy=None, people_xy=(), ground_z=None,
                ref_yaw=None) -> list:
    """query_depth(view, pixels): metric depth at each pixel and what move_to would do with it (no motion)."""
    out = []
    for u, v in list(points_px)[:4]:
        st = depth_stats(view.depth, u, v, min_d=cfg.camera.min_depth_m, max_d=cfg.camera.max_depth_m)
        mv = resolve_move(view, u, v, pose, cfg, cm, home_xy=home_xy, people_xy=people_xy, ground_z=ground_z,
                          ref_yaw=ref_yaw)
        out.append({"u": round(float(u), 1), "v": round(float(v), 1),
                    "depth": None if st is None else {k: (round(x, 2) if k != "n" else x) for k, x in st.items()},
                    "preview": mv.as_dict(), "preview_text": mv.text()})
    return out


def depth_text(view_name: str, target: str, results: list) -> str:
    """query_depth's answer as the line the model reads."""
    if not results:
        return f"query_depth(view {view_name}, {target!r}): nothing like that is visible in view {view_name}"
    parts = []
    for i, r in enumerate(results, 1):
        d = r["depth"]
        dist = (f"{d['median']:.1f} m away (nearest part {d['min']:.1f} m)" if d is not None
                else "farther than the depth camera measures")
        parts.append(f"point {i}: {dist}; a move_to there -> {r['preview_text']}")
    return f"query_depth(view {view_name}, {target!r}): " + " | ".join(parts)
