"""The agent's memory, and the one image a request carries.

AgenticNav keeps two things between steps: a compact map image with the places already visited, shown at
every step, and a bounded cache of the views taken there, shown only when the model asks (recall). Both are
here. The Molmo2 server accepts one image per prompt, so the current views, the map and a recalled view are
composed into a single labelled image (mosaic).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .tools import VIEW_NAMES

TILE_W, TILE_H, BAR_H = 480, 360, 28
MAP_SPAN_M = 16.0                      # metres from the bottom to the top of the map image
UNKNOWN, FREE, OCCUPIED = (165, 165, 165), (246, 246, 246), (35, 35, 35)


@dataclass
class Node:
    """One decision point: where the vehicle was, which way view A looked, and (while cached) what it saw."""
    id: int
    xy: np.ndarray
    yaw: float
    stamp: float
    views: dict = field(default_factory=dict)          # view name -> small RGB image (dropped when evicted)
    note: str = ""

    def as_dict(self):
        return {"id": self.id, "xy": [round(float(v), 2) for v in self.xy], "yaw_deg": round(math.degrees(self.yaw), 1),
                "views": sorted(self.views), "note": self.note}


class Memory:
    """Decision points in order, and a cache of at most `max_views` of their images (oldest dropped first; the
    place itself stays on the map)."""

    def __init__(self, max_views: int = 24):
        self.max_views = int(max_views)
        self.nodes: list[Node] = []

    def add(self, xy, yaw: float, stamp: float, views: dict) -> Node:
        small = {k: cv2.resize(v, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA) for k, v in views.items()}
        node = Node(len(self.nodes) + 1, np.asarray(xy, float)[:2].copy(), float(yaw), float(stamp), small)
        self.nodes.append(node)
        self._evict()
        return node

    def update_views(self, node: Node, views: dict):
        """The decision point was looked at again (a look turn): its views are replaced."""
        node.views = {k: cv2.resize(v, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA) for k, v in views.items()}
        self._evict()

    def _evict(self):
        total = sum(len(n.views) for n in self.nodes)
        for n in self.nodes[:-1]:                       # never the newest
            if total <= self.max_views:
                break
            total -= len(n.views)
            n.views = {}

    def cached(self) -> int:
        return sum(len(n.views) for n in self.nodes)

    def recall(self, node_id: int, view: str):
        """(image, None) or (None, why not)."""
        node = next((n for n in self.nodes if n.id == int(node_id)), None)
        if node is None:
            have = f"1 to {len(self.nodes)}" if self.nodes else "none yet"
            return None, f"there is no place {node_id} (places: {have})"
        if not node.views:
            return None, f"the views of place {node_id} are no longer kept (only the newest {self.max_views} are)"
        if view not in node.views:
            return None, f"place {node_id} has no view {view} (it has {', '.join(sorted(node.views))})"
        return node.views[view], None

    def reframe(self, fn):
        """The pose frame jumped: carry the places into the new frame (fn(xy) -> xy)."""
        zero = np.asarray(fn(np.zeros(2)), float)
        for n in self.nodes:
            ahead = np.asarray(fn(n.xy + np.array([math.cos(n.yaw), math.sin(n.yaw)])), float)
            n.xy = np.asarray(fn(n.xy), float)
            n.yaw = math.atan2(ahead[1] - n.xy[1], ahead[0] - n.xy[0])
        return zero


def render_map(snap, nodes, xy, yaw: float, width: int = TILE_W, height: int = TILE_H, span_m: float = MAP_SPAN_M,
               goal_xy=None) -> np.ndarray:
    """The top view the model sees every step: heading-up (view A looks toward the top), the vehicle in the
    middle as a red arrow, obstacles black, unexplored grey, the visited places as numbered dots joined in
    order, a scale bar. snap: mapping.GridSnapshot or None (no map yet: all unexplored)."""
    k = height / span_m                                 # pixels per metre
    c, s = math.cos(yaw), math.sin(yaw)
    cx, cy = width / 2.0, height / 2.0
    px0, py0 = float(xy[0]), float(xy[1])

    def to_px(w):
        dx, dy = float(w[0]) - px0, float(w[1]) - py0
        fwd, left = dx * c + dy * s, -dx * s + dy * c
        return int(round(cx - left * k)), int(round(cy - fwd * k))

    if snap is not None:
        grid = np.empty(snap.occupied.shape[::-1] + (3,), np.uint8)          # [iy, ix]
        grid[:] = UNKNOWN
        grid[snap.known.T] = FREE
        grid[snap.occupied.T] = OCCUPIED
        res, (ox, oy) = snap.resolution, snap.origin_xy
        ax, ay = ox + 0.5 * res - px0, oy + 0.5 * res - py0
        M = np.array([[k * s * res, -k * c * res, cx + k * s * ax - k * c * ay],
                      [-k * c * res, -k * s * res, cy - k * c * ax - k * s * ay]], np.float64)
        img = cv2.warpAffine(grid, M, (width, height), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                             borderValue=UNKNOWN)
    else:
        img = np.full((height, width, 3), UNKNOWN, np.uint8)
    pts = [to_px(n.xy) for n in nodes]
    for a, b in zip(pts, pts[1:]):
        cv2.line(img, a, b, (40, 110, 230), 2, cv2.LINE_AA)
    if pts:
        cv2.line(img, pts[-1], (int(cx), int(cy)), (40, 110, 230), 2, cv2.LINE_AA)
    for n, q in zip(nodes, pts):
        if 0 <= q[0] < width and 0 <= q[1] < height:
            cv2.circle(img, q, 11, (40, 110, 230), -1, cv2.LINE_AA)
            label = str(n.id)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.putText(img, label, (q[0] - tw // 2, q[1] + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2,
                        cv2.LINE_AA)
    if goal_xy is not None:
        g = to_px(goal_xy)
        cv2.drawMarker(img, g, (20, 160, 60), cv2.MARKER_TILTED_CROSS, 16, 3, cv2.LINE_AA)
    tri = np.array([[cx, cy - 15], [cx - 9, cy + 10], [cx + 9, cy + 10]], np.int32)
    cv2.fillPoly(img, [tri], (220, 30, 30), cv2.LINE_AA)
    for text, (x, y) in (("ahead (view A)", (width // 2 - 52, 16)), ("left", (6, height // 2 + 5)),
                         ("right", (width - 46, height // 2 + 5)), ("behind", (width // 2 - 26, height - 8))):
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 20, 20), 1, cv2.LINE_AA)
    bar = int(round(2.0 * k))
    cv2.line(img, (10, height - 10), (10 + bar, height - 10), (0, 0, 0), 3)
    cv2.putText(img, "2 m", (14 + bar, height - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def _tile(image: np.ndarray, label: str) -> np.ndarray:
    out = np.zeros((TILE_H + BAR_H, TILE_W, 3), np.uint8)
    out[:BAR_H] = (20, 20, 20)
    cv2.putText(out, label, (8, BAR_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    h, w = image.shape[:2]
    scale = min(TILE_W / w, TILE_H / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    body = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    x0, y0 = (TILE_W - nw) // 2, BAR_H + (TILE_H - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = body
    return out


def mosaic(views: dict, map_img: np.ndarray, recalled=None, words: dict | None = None) -> tuple[np.ndarray, list]:
    """One image for one request: the current views (in name order), the map, and a recalled view if any.
    views: name -> RGB image. words: name -> "ahead", "left", ... recalled: (label, image).
    Returns (RGB image, the tile labels in reading order)."""
    words = words or {}
    tiles = [(f"VIEW {k} - {words.get(k, 'ahead' if k == 'A' else '')}".rstrip(" -"), views[k])
             for k in VIEW_NAMES if k in views]
    tiles.append(("MAP - top view, red arrow = drone", map_img))
    if recalled is not None:
        tiles.append(recalled)
    n = len(tiles)
    cols = n if n <= 2 else (2 if n <= 4 else (3 if n <= 6 else 4))
    rows = math.ceil(len(tiles) / cols)
    gap = 6
    canvas = np.full((rows * (TILE_H + BAR_H) + (rows - 1) * gap, cols * TILE_W + (cols - 1) * gap, 3), 90, np.uint8)
    for i, (label, image) in enumerate(tiles):
        r, cidx = divmod(i, cols)
        y, x = r * (TILE_H + BAR_H + gap), cidx * (TILE_W + gap)
        canvas[y:y + TILE_H + BAR_H, x:x + TILE_W] = _tile(image, label)
    return canvas, [label for label, _ in tiles]
