"""Web console + JSON API for the navigation stack (port 8096).

    GET  /                      the console page
    GET  /api/status            everything the stack knows (JSON), incl. the current action and preflight checks
    GET  /api/frame.jpg         camera view with overlays (?view=color|depth)
    GET  /api/vlm.jpg           the frame Molmo2 last answered about, with its points and the route of an answer
                                (?ask=<id>: the frame of that operator question); the words are in the page, not on it
    GET  /api/pilot.jpg         the pilot mission's round ?round=N, ?img=camera|map (exactly as sent to the model) or
                                pose (the map with the pose the model wrote)
    GET  /api/map.png           top-down map: obstacles, safety zone, unknown space, path, goal, drone (?span=m)
    GET  /api/ask?id=<id>       one operator question's full answer (JSON)
    GET  /api/report.html       post-flight report of this run so far (scripts/flight_report.py)
    POST /api/mission/start     {"type": "goto_object", "target": "red box", ...}  (see MissionSpec)
    POST /api/mission/stop
    POST /api/mission/approve   {"ok": true|false}
    POST /api/ask               {"question": "...", "standoff_m": 2.0, "altitude_m": 1.5}  an operator question about
                                the current frame; navigation questions are answered with the exact commands
                                (agentic_nav/ask.py). Returns the answer's id; it appears in /api/status ask.last

By default it listens on 127.0.0.1 only. With console.host 0.0.0.0 (run_nav.py --console-host 0.0.0.0, e.g. to
watch a flight test from a laptop or phone on the drone's network) other machines need a per-run access
token: open the printed  http://<jetson-ip>:8096/?token=...  once; the browser keeps it as a cookie.
Requests from the Jetson itself never need the token."""
from __future__ import annotations

import json
import math
import secrets
import subprocess
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from .detector import COCO80
from .mission import MissionSpec
from .planner import build_costmap
from .vlm import Sighting

HERE = Path(__file__).resolve().parent
LOCAL_HOSTS = {"127.0.0.1", "localhost"}
MAX_JSON = 16 * 1024


def system_info() -> dict:
    out = {}
    try:
        mode_id = int(Path("/var/lib/nvpmodel/status").read_text().strip().split(":")[1])
        for line in Path("/etc/nvpmodel.conf").read_text().splitlines():
            if "POWER_MODEL" in line and f"ID={mode_id} " in line:
                out["power_mode"] = line.split("NAME=")[1].split()[0]
    except Exception:
        out["power_mode"] = "unknown"
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable"):
                    out["mem_available_gib"] = round(int(line.split()[1]) / 1048576, 1)
    except OSError:
        pass
    temps = {}
    for z in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            name = (z / "type").read_text().strip()
            if name in ("cpu-thermal", "gpu-thermal", "tj-thermal", "soc0-thermal"):
                temps[name.replace("-thermal", "")] = round(int((z / "temp").read_text()) / 1000, 1)
        except Exception:      # a sensor of a powered-down block (GPU idle) answers EAGAIN: skip it, never fail
            pass
    out["temps_c"] = temps
    return out


class Overlay:
    """Draws stack state onto camera frames and renders the map image (server side, cv2)."""

    def __init__(self, stack):
        self.s = stack
        self._sys = (0.0, {})

    def system(self):
        t, v = self._sys
        if time.time() - t > 2.0:
            self._sys = (time.time(), system_info())
        return self._sys[1]

    def frame_jpeg(self, view="color") -> bytes | None:
        s = self.s
        f = s.source.latest()
        if f is None:
            return None
        if view == "depth":
            vis = cv2.applyColorMap(cv2.convertScaleAbs(f.depth, alpha=255.0 / 8.0), cv2.COLORMAP_TURBO)
            vis[f.depth <= 0] = 0
        else:
            vis = cv2.cvtColor(f.color, cv2.COLOR_RGB2BGR)
        # YOLO detections / tracks
        tr = s.tracker
        if tr is not None:
            for x0, y0, x1, y1, tid, sc, cl, _ in tr.last_tracks:
                locked = tr.locked_id is not None and int(tid) == tr.locked_id
                col = (0, 0, 255) if locked else (255, 200, 0)
                cv2.rectangle(vis, (int(x0), int(y0)), (int(x1), int(y1)), col, 3 if locked else 1)
                name = COCO80[int(cl)] if int(cl) < 80 else str(int(cl))
                _text(vis, f"{name} #{int(tid)}" + (" TARGET" if locked else ""), int(x0), int(y0) - 4, col)
        elif s.last_dets is not None:
            for (x0, y0, x1, y1), c in zip(s.last_dets[1].xyxy, s.last_dets[1].cls):
                cv2.rectangle(vis, (int(x0), int(y0)), (int(x1), int(y1)), (255, 200, 0), 1)
        # the people Track Fly measured in its newest image (follow_person: click one), the chosen one in yellow
        m = s.mission
        if s.spine is not None and view != "depth":
            batch = s.spine.latest_batch()
            cand = getattr(m, "candidate", None) if m is not None and m.state in ("SELECT", "WAIT_APPROVAL") else None
            for item in (batch[2] if batch is not None else []):
                x0, y0, x1, y1 = (int(v) for v in item["box"])
                chosen = cand is not None and max(abs(a - b) for a, b in zip(item["box"], cand["box"])) < 1.0
                col = (0, 255, 255) if chosen else (255, 255, 0)
                cv2.rectangle(vis, (x0, y0), (x1, y1), col, 3 if chosen else 1)
                rng = ""
                pose_now = s.link.latest_pose()
                if item["position"] is not None and pose_now is not None:
                    rng = f" {float(np.linalg.norm(np.asarray(item['position'][:2]) - pose_now.t[:2])):.1f} m"
                _text(vis, ("FOLLOW?" if chosen else "person") + rng, x0, y1 + 16, col)
        # goal and planned path projected into the current view
        pose = f.pose if f.pose is not None else s.link.latest_pose()
        if pose is not None and s.cam is not None and m is not None:
            if m.plan is not None and m.plan.ok and len(m.plan.waypoints) > 1:
                self._draw_path(vis, pose, m.plan.waypoints, m.alt, (255, 80, 255))
            if m.goal is not None:
                u, v, front = s.cam.world_to_pixel(pose, m.goal.target_w)
                if front[0] and 0 <= u[0] < vis.shape[1] and 0 <= v[0] < vis.shape[0]:
                    cv2.drawMarker(vis, (int(u[0]), int(v[0])), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 26, 3)
                    _text(vis, f"goal ({m.goal.source})", int(u[0]) + 14, int(v[0]) - 10, (0, 255, 0))
        # latest Molmo2 answer: its 3D points re-projected into the current view (the drone may have
        # turned since that frame); shown for 4 s. Points without depth are in the 'What Molmo2 saw' tab.
        sg = s.last_sighting
        if sg is not None and pose is not None and s.cam is not None and time.time() - sg.done_t < 4.0:
            for i, w in enumerate(sg.world):
                if w is None:
                    continue
                u, v, front = s.cam.world_to_pixel(pose, w)
                if not front[0] or not (0 <= u[0] < vis.shape[1] and 0 <= v[0] < vis.shape[0]):
                    continue
                col = (0, 255, 255) if i == sg.chosen else (0, 160, 255)
                cv2.circle(vis, (int(u[0]), int(v[0])), 9, col, 2)
                _text(vis, f"Molmo2: {sg.target} {sg.depths[i]:.1f} m", int(u[0]) + 12, int(v[0]) + 4, col)
        # the route of the newest operator question (while no mission flies): where it would go
        ov = s.asker.route_overlay() if getattr(s, "asker", None) is not None else None
        if ov is not None and pose is not None and s.cam is not None:
            self._draw_path(vis, pose, ov["plan"]["waypoints"], ov["plan"]["alt"], (255, 255, 0),
                            labels=ov["plan"].get("wp_steps"))
        mode = s.link.mode
        banner, bcol = {"shadow": ("SHADOW - nothing sent", (60, 170, 60)), "sitl": ("SIMULATOR", (0, 150, 230)),
                        "live": ("LIVE" + (" - SENDING" if s.sent else " - not sending"), (40, 40, 220))}.get(mode, (mode, (90, 90, 90)))
        (tw, th), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(vis, (vis.shape[1] - tw - 16, 0), (vis.shape[1], th + 14), bcol, -1)
        cv2.putText(vis, banner, (vis.shape[1] - tw - 8, th + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        a = s.action
        _text(vis, m.state if m else "IDLE", 8, 22, (0, 255, 255), scale=0.65, thick=2)
        if a is not None:
            line = f"[{a['status']}] {a.get('summary', a['text'])}"
            _text(vis, textwrap.shorten(line, 64, placeholder=" ..."), 8, 44, (255, 255, 255), scale=0.5, thick=1)
        ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buf.tobytes() if ok else None

    def _draw_path(self, vis, pose, waypoints, alt, col, thick=2, labels=None):
        """A world path at altitude alt, projected into this view (pose = the frame's). Only parts more than 1 m in
        front of the camera are drawn (nearer ones project off-screen), as separate runs where it leaves the view.
        labels[i]: a number drawn at waypoint i (the command that ends there), or None."""
        cam = self.s.cam
        wp = np.asarray(waypoints, float)
        if cam is None or pose is None or len(wp) < 2:
            return
        h, w = vis.shape[:2]
        dense = np.concatenate([np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / 0.15)))
                                for a, b in zip(wp[:-1], wp[1:])])
        pts3 = np.column_stack([dense, np.full(len(dense), float(alt))])
        u, v, front = cam.world_to_pixel(pose, pts3)
        Rc, tc = cam.cam_to_world(pose)
        ahead = ((pts3 - tc) @ Rc)[:, 2] > 1.0
        ok = front & ahead & np.isfinite(u) & np.isfinite(v) & (u > -2000) & (u < 3000) & (v > -2000) & (v < 3000)
        run = []
        for k in range(len(ok) + 1):
            if k < len(ok) and ok[k]:
                run.append((int(u[k]), int(v[k])))
                continue
            if len(run) > 1:
                cv2.polylines(vis, [np.array(run, np.int32)], False, (0, 0, 0), thick + 2, cv2.LINE_AA)
                cv2.polylines(vis, [np.array(run, np.int32)], False, col, thick, cv2.LINE_AA)
            run = []
        if labels:
            pts = np.column_stack([wp, np.full(len(wp), float(alt))])
            u, v, front = cam.world_to_pixel(pose, pts)
            depth_c = ((pts - tc) @ Rc)[:, 2]
            for i, lab in enumerate(labels):
                if lab is None or i >= len(wp) or not front[i] or depth_c[i] < 1.0:
                    continue
                x, y = int(u[i]), int(v[i])
                if 0 <= x < w and 0 <= y < h:
                    cv2.circle(vis, (x, y), 11, (0, 0, 0), -1, cv2.LINE_AA)
                    cv2.circle(vis, (x, y), 11, col, 2, cv2.LINE_AA)
                    t = str(lab)
                    (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                    cv2.putText(vis, t, (x - tw // 2, y + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

    def _draw_answer(self, vis, rec, pose):
        """An operator question's answer on its frame: Molmo2's points (yellow = the one used, numbered when there are
        several; red = not trusted) and the route (cyan, with the number of the command that ends at each corner)."""
        pts = rec.get("points") or []
        bad = rec.get("status") == "rejected"
        multi = len(pts) > 1
        for p in pts:
            x, y = int(p["u"]), int(p["v"])
            chosen = p.get("chosen")
            col = (60, 60, 235) if bad else ((0, 255, 255) if chosen else (0, 160, 255))
            cv2.circle(vis, (x, y), 13 if chosen else 9, (0, 0, 0), 5 if chosen else 4, cv2.LINE_AA)
            cv2.circle(vis, (x, y), 13 if chosen else 9, col, 3 if chosen else 2, cv2.LINE_AA)
            lab = (f"#{p['n']} " if multi else "")
            lab += f"{p['depth_m']:.1f} m" if p.get("depth_m") is not None else ("no depth" if pose is not None else "")
            if lab.strip():
                _text(vis, lab.strip(), x + 16, y + 5, col, 0.55, 1)
        plan = rec.get("plan")
        if plan and plan.get("ok") and plan.get("waypoints") and pose is not None:
            self._draw_path(vis, pose, plan["waypoints"], plan["alt"], (255, 255, 0), labels=plan.get("wp_steps"))

    def vlm_jpeg(self, ask_id: int | None = None) -> bytes | None:
        """The exact frame Molmo2 last answered about (or the frame of operator question ask_id), with its points and
        an answer's route. What was asked and answered is shown below the image in the console, not on it."""
        s = self.s
        if ask_id is not None:
            got = s.asker.view(ask_id)
            if got is None:
                rec = s.asker.public(ask_id)
                if rec is not None and not rec.get("frame"):
                    return _placeholder("This answer used no camera image: moves, turns and 'fly home' come from the "
                                        "map and the pose alone." if rec.get("intent") in ("move", "home") else
                                        "This answer used no camera image.")
                return _placeholder("That answer's frame is no longer kept (only the newest 12 are).")
            color, pose, rec = got
            vis = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
            self._draw_answer(vis, rec, pose)
        elif s.vlm_view is None:
            return _placeholder("Molmo2 has not been asked anything yet")
        else:
            req, res, _t = s.vlm_view
            vis = cv2.cvtColor(req.frame.color, cv2.COLOR_RGB2BGR)
            if isinstance(res, Sighting):
                for i, (u, v) in enumerate(res.points_px):
                    chosen = i == res.chosen or i == res.far_idx
                    col = (0, 255, 255) if chosen else (0, 160, 255)
                    cv2.circle(vis, (int(u), int(v)), 13 if chosen else 9, (0, 0, 0), 5 if chosen else 4, cv2.LINE_AA)
                    cv2.circle(vis, (int(u), int(v)), 13 if chosen else 9, col, 3 if chosen else 2, cv2.LINE_AA)
                    d = res.depths[i] if i < len(res.depths) else None
                    _text(vis, f"{d:.2f} m" if d else "no depth (bearing)", int(u) + 16, int(v) + 5, col, 0.55, 1)
            elif isinstance(res, dict) and req.ask_id is not None:
                self._draw_answer(vis, res, req.pose)
        ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes() if ok else None

    def agent_jpeg(self) -> bytes | None:
        """What the agent's model saw last: the views, the map and a recalled view in one image, with the pixel
        of the move being approved or flown."""
        m = self.s.mission
        got = getattr(m, "last_mosaic", None) if m is not None else None
        if got is None:
            return _placeholder("The agent has not looked yet (start an instruction mission)")
        vis = cv2.cvtColor(got[0], cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 82])
        return buf.tobytes() if ok else None

    def pilot_jpeg(self, rnd: str, img: str) -> bytes | None:
        """One image of a pilot round: camera / map as the model got them (the JPEG bytes sent), or pose."""
        m = self.s.mission
        imgs = getattr(m, "images", None) if m is not None and m.spec.type == "pilot" else None
        if not isinstance(imgs, dict) or not rnd.isdigit():
            return None
        got = imgs.get(int(rnd)) or {}
        return got.get({"camera": "camera", "map": "map", "pose": "pose_on_map"}.get(img, ""))

    def map_png(self, span_m=20.0, px=520) -> bytes | None:
        s = self.s
        pose = s.link.latest_pose()
        if pose is None or not s.map.n_integrated:
            img = np.full((px, px, 3), 40, np.uint8)
            _text(img, "map: waiting for pose + depth", 20, px // 2, (220, 220, 220), 0.6, 1)
            return cv2.imencode(".png", img)[1].tobytes()
        cm = s.costmap if s.costmap is not None else build_costmap(s.map.snapshot(pose.t[2]), s.cfg.planner)
        snap = cm.snap
        res = snap.resolution
        n = int(round(span_m / res))
        c = snap.world_to_cell(pose.t[:2])
        i0, j0 = c[0] - n // 2, c[1] - n // 2
        win = {k: np.zeros((n, n), bool) for k in ("occ", "known", "leth")}
        nx, ny = snap.occupied.shape
        a0, a1, b0, b1 = max(i0, 0), min(i0 + n, nx), max(j0, 0), min(j0 + n, ny)
        if a1 > a0 and b1 > b0:
            win["occ"][a0 - i0:a1 - i0, b0 - j0:b1 - j0] = snap.occupied[a0:a1, b0:b1]
            win["known"][a0 - i0:a1 - i0, b0 - j0:b1 - j0] = snap.known[a0:a1, b0:b1]
            win["leth"][a0 - i0:a1 - i0, b0 - j0:b1 - j0] = cm.lethal[a0:a1, b0:b1].astype(bool)
        # grid index [x (east), y (north)] -> image [row (north up), column (east)]
        occ, known, leth = (win[k].T[::-1] for k in ("occ", "known", "leth"))
        img = np.full((n, n, 3), 70, np.uint8)                 # never observed: dark gray
        img[known] = (225, 225, 225)                           # observed free
        img[leth & known] = (150, 150, 230)                    # safety zone around obstacles
        img[leth & ~known] = (110, 110, 160)
        img[occ] = (20, 20, 20)                                # obstacle
        img = cv2.resize(img, (px, px), interpolation=cv2.INTER_NEAREST)
        k = px / n

        def to_px(xy):
            return (int((xy[0] - (snap.origin_xy[0] + i0 * res)) / res * k),
                    int(px - (xy[1] - (snap.origin_xy[1] + j0 * res)) / res * k))

        # geofence + home
        home = s.safety.home_xy
        hp = to_px(home)
        cv2.circle(img, hp, int(s.cfg.geofence.radius_m / res * k), (0, 140, 255), 1)
        cv2.putText(img, "H", (hp[0] - 6, hp[1] + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 2)
        m = s.mission
        if m is not None:
            if m.plan is not None and len(m.plan.waypoints) > 1:
                pts = np.array([to_px(w) for w in m.plan.waypoints], np.int32)
                cv2.polylines(img, [pts], False, (230, 60, 230) if m.plan.ok else (60, 60, 230), 2)
            if m.goal is not None:
                cv2.drawMarker(img, to_px(m.goal.target_w[:2]), (0, 0, 220), cv2.MARKER_TILTED_CROSS, 16, 2)
                if m.goal.approach_xy is not None:
                    cv2.circle(img, to_px(m.goal.approach_xy), 6, (0, 170, 0), 2)
        if m is not None and getattr(m, "far_dir", None) is not None and m.state not in ("DONE", "ABORTED"):
            a = np.asarray(pose.t[:2], float)
            for k in range(0, 30, 2):                    # dashed bearing toward a target beyond depth range
                cv2.line(img, to_px(a + m.far_dir * k), to_px(a + m.far_dir * (k + 1)), (0, 200, 255), 2)
        ov = s.asker.route_overlay() if getattr(s, "asker", None) is not None else None
        if ov is not None:                               # the route of the newest operator question (dashed teal)
            col = (190, 150, 0)
            px_wp = [to_px(w) for w in ov["plan"]["waypoints"]]
            for a, b in zip(px_wp[:-1], px_wp[1:]):
                _dashed(img, a, b, col, 3)
            if ov["plan"].get("goal_xy"):
                cv2.circle(img, to_px(ov["plan"]["goal_xy"]), 7, col, 2, cv2.LINE_AA)
            if ov.get("target_w"):
                cv2.drawMarker(img, to_px(ov["target_w"][:2]), col, cv2.MARKER_TILTED_CROSS, 14, 2)
            for q, lab in zip(px_wp, ov["plan"].get("wp_steps") or []):
                if lab is not None:
                    cv2.circle(img, q, 9, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(img, q, 9, col, 2, cv2.LINE_AA)
                    t = str(lab)
                    (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                    cv2.putText(img, t, (q[0] - tw // 2, q[1] + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1,
                                cv2.LINE_AA)
        sg = s.last_sighting
        if sg is not None and sg.point_w is not None and time.time() - sg.done_t < 10:
            cv2.circle(img, to_px(sg.point_w[:2]), 5, (0, 230, 255), 2)
        sp = s.last_safety.setpoint if s.last_safety is not None else None
        if sp is not None:
            q = to_px(sp.xyz[:2])
            cv2.circle(img, q, 5, (255, 120, 0), -1)
            cv2.arrowedLine(img, q, (int(q[0] + 18 * math.cos(sp.yaw)), int(q[1] - 18 * math.sin(sp.yaw))),
                            (255, 120, 0), 2, tipLength=0.4)
        # trajectory
        if len(s.trajectory) > 1:
            tr = np.array([to_px(p[1:3]) for p in s.trajectory[-600:]], np.int32)
            cv2.polylines(img, [tr], False, (0, 200, 255), 1)
        # drone + camera field of view
        dp = to_px(pose.t[:2])
        yaw = pose.yaw
        hfov = math.atan2(s.cam.width / 2, s.cam.fx) if s.cam else math.radians(35)
        L = 3.0 / res * k
        for a in (yaw - hfov, yaw + hfov):
            cv2.line(img, dp, (int(dp[0] + L * math.cos(a)), int(dp[1] - L * math.sin(a))), (0, 200, 0), 1)
        tri = np.array([[dp[0] + 12 * math.cos(yaw), dp[1] - 12 * math.sin(yaw)],
                        [dp[0] + 8 * math.cos(yaw + 2.5), dp[1] - 8 * math.sin(yaw + 2.5)],
                        [dp[0] + 8 * math.cos(yaw - 2.5), dp[1] - 8 * math.sin(yaw - 2.5)]], np.int32)
        cv2.fillPoly(img, [tri], (0, 120, 255))
        bar = 1.0 if span_m <= 25 else 5.0
        sc = int(bar / res * k)
        cv2.line(img, (10, px - 12), (10 + sc, px - 12), (0, 0, 0), 3)
        cv2.putText(img, f"{bar:.0f} m", (14 + sc, px - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cv2.putText(img, f"N up | band {snap.band[0]:.1f}-{snap.band[1]:.1f} m", (10, 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 0, 0), 1)
        return cv2.imencode(".png", img)[1].tobytes()


def _placeholder(msg: str) -> bytes:
    """A dark 640x480 image with msg centred, wrapped to the image width."""
    img = np.full((480, 640, 3), 30, np.uint8)
    lines, cur = [], ""
    for w in msg.split():
        t = f"{cur} {w}".strip()
        if cur and cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0] > 600:
            lines.append(cur)
            cur = w
        else:
            cur = t
    lines.append(cur)
    y0 = 240 - 13 * (len(lines) - 1)
    for k, ln in enumerate(lines):
        (tw, _), _ = cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        _text(img, ln, max(8, (640 - tw) // 2), y0 + 26 * k, (220, 220, 220), 0.6, 1)
    return cv2.imencode(".jpg", img)[1].tobytes()


def _dashed(img, p0, p1, col, thick=2, on=7, off=5):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    if L < 1:
        return
    d = (p1 - p0) / L
    s = 0.0
    while s < L:
        a, b = p0 + d * s, p0 + d * min(s + on, L)
        cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), col, thick, cv2.LINE_AA)
        s += on + off


def _text(img, s, x, y, col, scale=0.5, thick=1):
    h, w = img.shape[:2]
    (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x = max(2, min(x, w - tw - 2))
    y = max(th + 2, min(y, h - 4))
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick)


def make_handler(stack, overlay: Overlay, token: str | None = None):
    """token None: localhost-only console. token set: other machines need it (cookie hn_token)."""
    page = (HERE / "console.html").read_bytes()

    class H(BaseHTTPRequestHandler):
        server_version = "agentic_nav"

        def log_message(self, *a):
            pass

        def _local(self) -> bool:
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
            origin = self.headers.get("Origin")
            if host in LOCAL_HOSTS and self.client_address[0] in ("127.0.0.1", "::1"):
                return not (origin and urlsplit(origin).hostname not in LOCAL_HOSTS)
            if token is None:
                return False
            # remote viewer: the token (cookie, or ?token= on the first visit) and a same-origin request
            cookie = self.headers.get("Cookie") or ""
            have = {k.strip(): v for k, _, v in (c.partition("=") for c in cookie.split(";"))}.get("hn_token")
            qtok = parse_qs(urlsplit(self.path).query).get("token", [None])[0]
            if not (secrets.compare_digest(have or "", token) or secrets.compare_digest(qtok or "", token)):
                return False
            if origin and urlsplit(origin).netloc != (self.headers.get("Host") or ""):
                return False
            return True

        def _send(self, code, body: bytes, ctype, cookie=None):
            self.send_response(code)
            if cookie:
                self.send_header("Set-Cookie", f"hn_token={cookie}; Path=/; HttpOnly; SameSite=Strict")
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj, default=_jdefault).encode(), "application/json")

        def do_GET(self):
            if not self._local():
                return self._json(403, {"error": "localhost only" if token is None else
                                        "open the console URL with ?token=... printed by run_nav.py"})
            url = urlsplit(self.path)
            q = parse_qs(url.query)
            try:
                if url.path == "/":
                    return self._send(200, page, "text/html; charset=utf-8",
                                      cookie=token if (token and q.get("token")) else None)
                if url.path == "/api/status":
                    st = stack.status()
                    st["system"] = overlay.system()
                    st["preflight"] = stack.preflight(st["system"])
                    return self._json(200, st)
                if url.path == "/api/report.html":              # the run's logs are flushed on every write
                    out = _report_module().build(Path(stack.run_dir))
                    return self._send(200, out.read_bytes(), "text/html; charset=utf-8")
                if url.path == "/api/vlm.jpg":
                    ask = q.get("ask", [None])[0]
                    b = overlay.vlm_jpeg(int(ask) if ask and ask.isdigit() else None)
                    return self._send(200, b, "image/jpeg") if b else self._json(503, {"error": "no image"})
                if url.path == "/api/ask":
                    i = q.get("id", [""])[0]
                    rec = stack.asker.public(int(i)) if i.isdigit() else None
                    return self._json(200, rec) if rec is not None else self._json(404, {"error": "no such answer"})
                if url.path == "/api/frame.jpg":
                    b = overlay.frame_jpeg(q.get("view", ["color"])[0])
                    return self._send(200, b, "image/jpeg") if b else self._json(503, {"error": "no frame"})
                if url.path == "/api/agent.jpg":
                    b = overlay.agent_jpeg()
                    return self._send(200, b, "image/jpeg") if b else self._json(503, {"error": "no image"})
                if url.path == "/api/pilot.jpg":
                    b = overlay.pilot_jpeg(q.get("round", [""])[0], q.get("img", ["camera"])[0])
                    return self._send(200, b, "image/jpeg") if b else self._json(404, {"error": "no such round image"})
                if url.path == "/api/map.png":
                    span = float(q.get("span", ["20"])[0])
                    return self._send(200, overlay.map_png(max(5.0, min(span, 80.0))), "image/png")
                return self._json(404, {"error": "not found"})
            except Exception as exc:
                return self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

        def do_POST(self):
            if not self._local():
                return self._json(403, {"error": "localhost only"})
            if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
                return self._json(415, {"error": "Content-Type must be application/json"})
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_JSON:
                return self._json(413, {"error": "request too large"})
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("JSON object expected")
            except ValueError as exc:
                return self._json(400, {"error": f"bad JSON: {exc}"})
            path = urlsplit(self.path).path
            try:
                if path == "/api/mission/start":
                    allowed = set(MissionSpec.__dataclass_fields__)
                    extra = set(body) - allowed
                    if extra:
                        return self._json(400, {"error": f"unknown fields {sorted(extra)}"})
                    spec = MissionSpec(**body)
                    m = stack.start_mission(spec)
                    return self._json(200, {"ok": True, "mission": m.info()})
                if path == "/api/command":
                    text = str(body.get("text", "")).strip()
                    if not text or len(text) > 300:
                        return self._json(400, {"error": "text must be 1-300 characters"})
                    kw = {k: body[k] for k in ("altitude_m", "standoff_m", "require_approval", "return_home")
                          if body.get(k) is not None}
                    return self._json(200, {"ok": True, **stack.command(text, **kw)})
                if path == "/api/follow/select":
                    m = stack.mission
                    if m is None or not hasattr(m, "select_at"):
                        return self._json(409, {"error": "start a follow_person mission first"})
                    ok = m.select_at(float(body["u"]), float(body["v"]))
                    return self._json(200 if ok else 409, {"ok": ok, "state": m.state})
                if path == "/api/home":
                    return self._json(200, {"ok": True, "home": stack.rehome()})
                if path == "/api/commanding":
                    if not isinstance(body.get("on"), bool):
                        return self._json(400, {"error": "on must be true or false"})
                    try:
                        return self._json(200, {"ok": True, **stack.set_commanding(body["on"])})
                    except RuntimeError as exc:
                        return self._json(409, {"error": str(exc)})
                if path == "/api/mission/stop":
                    stack.stop_mission("stopped from the console")
                    return self._json(200, {"ok": True})
                if path == "/api/mission/approve":
                    if stack.mission is None:
                        return self._json(409, {"error": "no mission"})
                    ok = stack.mission.approve(bool(body.get("ok", True)))
                    return self._json(200 if ok else 409, {"ok": ok, "state": stack.mission.state})
                if path == "/api/ask":
                    qn = str(body.get("question", "")).strip()
                    if not qn or len(qn) > 500:
                        return self._json(400, {"error": "question must be 1-500 characters"})
                    extra = set(body) - {"question", "standoff_m", "altitude_m"}
                    if extra:
                        return self._json(400, {"error": f"unknown fields {sorted(extra)}"})
                    num = {}
                    for k in ("standoff_m", "altitude_m"):
                        if body.get(k) is not None:
                            try:
                                num[k] = float(body[k])
                            except (TypeError, ValueError):
                                return self._json(400, {"error": f"{k} must be a number"})
                    rec = stack.ask(qn, **num)
                    return self._json(202, {"ok": True, "id": rec["id"], "intent": rec["intent"], "status": rec["status"],
                                            "answer": rec})
                return self._json(404, {"error": "not found"})
            except (ValueError, TypeError, RuntimeError) as exc:
                return self._json(409, {"error": str(exc)})

    return H


_REPORT = None


def _report_module():
    """scripts/flight_report.py, loaded once (it is a script, not a package module)."""
    global _REPORT
    if _REPORT is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("hn_flight_report", HERE.parent / "scripts" / "flight_report.py")
        _REPORT = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_REPORT)
    return _REPORT


def _jdefault(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return str(o)


def local_addresses() -> list[str]:
    try:
        out = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=2).stdout.split()
        return [a for a in out if ":" not in a and not a.startswith("172.17.")]      # IPv4, not the docker bridge
    except Exception:
        return []


def serve(stack, port: int, host: str = "127.0.0.1"):
    """Start the console; returns the server. httpd.urls lists where to open it."""
    overlay = Overlay(stack)
    token = None if host in ("127.0.0.1", "localhost") else secrets.token_urlsafe(12)
    httpd = ThreadingHTTPServer((host, port), make_handler(stack, overlay, token))
    httpd.daemon_threads = True
    httpd.urls = [f"http://127.0.0.1:{port}/"] + [f"http://{a}:{port}/?token={token}" for a in
                                                  (local_addresses() if token else [])]
    th = threading.Thread(target=httpd.serve_forever, daemon=True, name="console")
    th.start()
    return httpd
