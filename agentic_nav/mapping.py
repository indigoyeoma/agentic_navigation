"""3D occupancy (log-odds voxels) from RealSense depth + pose, projected to a 2D obstacle grid.

Why 3D and not a 2D grid directly: a camera ray that reaches the floor beyond a table passes over
the table; in a 2D grid that ray would erase the table. Keeping voxels and only collapsing the
height band the drone flies in (drone altitude -band_below .. +band_above, never below
ground + obstacle_min_height) keeps overhangs, tables and wires correct.

Ray casting is a 3D DDA (Amanatides & Woo) compiled with numba; one 160x120-ray frame takes a few
ms on the Orin CPU (scripts/bench_nav.py). The map is a rolling window that re-centres on the drone.
Thread-safety: integrate() and snapshot() take the same lock."""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover - numba is in requirements.txt
    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]


@njit(cache=True, nogil=True)
def _cast_rays(L, origin, ends, hit_mask, miss, hit, lmin, lmax, T, now, use_t):
    """origin (3,), ends (N,3) in continuous voxel coordinates. Misses along each ray (exclusive of
    its end voxel), +hit at the end voxel when hit_mask. Returns the number of voxel updates."""
    nx, ny, nz = L.shape
    ox, oy, oz = origin[0], origin[1], origin[2]
    n_upd = 0
    if not (0 <= ox < nx and 0 <= oy < ny and 0 <= oz < nz):
        return 0
    for r in range(ends.shape[0]):
        ex, ey, ez = ends[r, 0], ends[r, 1], ends[r, 2]
        dx, dy, dz = ex - ox, ey - oy, ez - oz
        ix, iy, iz = int(math.floor(ox)), int(math.floor(oy)), int(math.floor(oz))
        jx, jy, jz = int(math.floor(ex)), int(math.floor(ey)), int(math.floor(ez))
        sx = 1 if dx > 0 else -1
        sy = 1 if dy > 0 else -1
        sz = 1 if dz > 0 else -1
        big = 1e30
        tdx = abs(1.0 / dx) if dx != 0 else big
        tdy = abs(1.0 / dy) if dy != 0 else big
        tdz = abs(1.0 / dz) if dz != 0 else big
        tmx = ((ix + 1 - ox) if dx > 0 else (ox - ix)) * tdx if dx != 0 else big
        tmy = ((iy + 1 - oy) if dy > 0 else (oy - iy)) * tdy if dy != 0 else big
        tmz = ((iz + 1 - oz) if dz > 0 else (oz - iz)) * tdz if dz != 0 else big
        steps = abs(jx - ix) + abs(jy - iy) + abs(jz - iz)
        for _ in range(steps):
            # current voxel is free space (we have not reached the end voxel yet)
            v = L[ix, iy, iz] + miss
            if v < lmin:
                v = lmin
            if v == 0.0:
                v = -1e-4
            L[ix, iy, iz] = v
            n_upd += 1
            if tmx < tmy:
                if tmx < tmz:
                    ix += sx
                    tmx += tdx
                else:
                    iz += sz
                    tmz += tdz
            else:
                if tmy < tmz:
                    iy += sy
                    tmy += tdy
                else:
                    iz += sz
                    tmz += tdz
            if not (0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz):
                break
        else:
            if hit_mask[r] and 0 <= jx < nx and 0 <= jy < ny and 0 <= jz < nz:
                v = L[jx, jy, jz] + hit
                if v > lmax:
                    v = lmax
                if v == 0.0:
                    v = 1e-4
                L[jx, jy, jz] = v
                if use_t:
                    T[jx, jy, jz] = now
                n_upd += 1
    return n_upd


@njit(cache=True, nogil=True)
def _forget(L, T, cutoff, thr, value):
    """Occupied voxels last hit before cutoff become unconfirmed (value, below the occupancy threshold)."""
    n = 0
    nx, ny, nz = L.shape
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if L[i, j, k] > thr and T[i, j, k] < cutoff:
                    L[i, j, k] = value
                    n += 1
    return n


@njit(cache=True, nogil=True)
def _project_suspect(L, k0, k1, lo, thr, out):
    """Columns of the band with a voxel that leans occupied without being so (lo < L <= thr): hit once and not
    confirmed, on the trail of something that moved, or forgotten."""
    nx, ny = out.shape
    for i in range(nx):
        for j in range(ny):
            s = False
            for k in range(k0, k1):
                v = L[i, j, k]
                if v > lo and v <= thr:
                    s = True
                    break
            out[i, j] = s


@njit(cache=True, nogil=True)
def _project_band(L, k0, k1, thr, occ, known):
    """One pass over the flight band: occupied if any voxel > thr, known if any voxel observed."""
    nx, ny = occ.shape
    for i in range(nx):
        for j in range(ny):
            o = False
            kn = False
            for k in range(k0, k1):
                v = L[i, j, k]
                if v > thr:
                    o = True
                if v != 0.0:
                    kn = True
            occ[i, j] = o
            known[i, j] = kn


@dataclass
class GridSnapshot:
    """2D view of the map in the flight band, for planning and display."""
    stamp: float
    origin_xy: np.ndarray      # world xy of cell (0, 0)'s corner
    resolution: float
    occupied: np.ndarray       # (nx, ny) bool, index [ix, iy] (x east, y north)
    known: np.ndarray          # (nx, ny) bool: some voxel of the band was observed
    band: tuple                # (z_lo, z_hi) used
    suspect: np.ndarray | None = None   # (nx, ny) bool: a voxel of the band leans occupied, unconfirmed (only
                                        # when the map forgets, VoxelMap.enable_forgetting)

    def world_to_cell(self, xy):
        xy = np.asarray(xy, float)
        return np.floor((xy - self.origin_xy) / self.resolution).astype(int)

    def cell_to_world(self, ij):
        return self.origin_xy + (np.asarray(ij, float) + 0.5) * self.resolution

    def inside(self, ij) -> bool:
        return 0 <= ij[0] < self.occupied.shape[0] and 0 <= ij[1] < self.occupied.shape[1]


_NO_T = np.zeros((1, 1, 1), np.float32)      # stands in for the hit times of a map that does not forget


class VoxelMap:
    def __init__(self, cfg):
        self.cfg = cfg
        self.res = float(cfg.resolution_m)
        self.n_xy = int(round(cfg.size_xy_m / self.res))
        self.n_z = int(round((cfg.z_max_m - cfg.z_min_m) / self.res))
        self.L = np.zeros((self.n_xy, self.n_xy, self.n_z), np.float32)
        self.origin = np.array([-cfg.size_xy_m / 2, -cfg.size_xy_m / 2, cfg.z_min_m], float)
        self._lock = threading.Lock()
        self.stamp = 0.0
        self.n_integrated = 0
        self.epoch = 0                     # +1 on every clear(): caches keyed on n_integrated must include it
        self.last_ms = 0.0
        self.last_rays = 0
        self.T = None                      # when forgetting: each voxel's last hit, s since self._t0
        self.forget_after_s = 0.0
        self._t0 = time.time()
        self._last_forget = 0.0
        self.n_forgotten = 0

    def enable_forgetting(self, after_s: float):
        """An occupied voxel that no ray has hit for after_s becomes unconfirmed: no obstacle any more, and marked
        in snapshots as suspect until rays have passed through it or hit it again.

        Without this the map has no notion of time. What a sensor marked and can no longer see stays for good: the
        top of something the camera saw and the LiDAR (which looks no higher than 7 degrees above the horizon)
        cannot reach, or the place where something stood before it moved off behind something else. The planner
        then routes around things that are not there, and a point something passed through is never free again.
        Only for maps a 360-degree LiDAR feeds: it hits what stands still at flight height on every scan, so that
        is never forgotten. With the forward camera alone, a wall behind the vehicle would be."""
        with self._lock:
            self.forget_after_s = float(after_s)
            self.T = np.zeros_like(self.L) if after_s > 0 else None

    def forget(self, now: float | None = None, period_s: float = 1.0) -> int:
        """Apply the forgetting (at most once per period_s). Returns the number of voxels forgotten."""
        now = time.time() if now is None else now
        if self.T is None or now - self._last_forget < period_s:
            return 0
        self._last_forget = now
        with self._lock:
            n = int(_forget(self.L, self.T, np.float32(now - self._t0 - self.forget_after_s),
                            np.float32(self.cfg.occupied_logodds), np.float32(self.cfg.forgotten_logodds)))
        self.n_forgotten += n
        return n

    # ------------------------------------------------------------------ window
    def recenter(self, xy, force=False):
        """Shift the window (whole cells) when the drone is more than a quarter-window off centre."""
        half = self.n_xy * self.res / 2
        centre = self.origin[:2] + half
        if not force and np.all(np.abs(np.asarray(xy) - centre) < half / 2):
            return False
        new_origin = np.floor((np.asarray(xy, float) - half) / self.res) * self.res
        shift = np.round((new_origin - self.origin[:2]) / self.res).astype(int)
        with self._lock:
            self.L = _shift_xy(self.L, int(shift[0]), int(shift[1]))
            if self.T is not None:
                self.T = _shift_xy(self.T, int(shift[0]), int(shift[1]))
            self.origin[:2] = self.origin[:2] + shift * self.res
        return True

    # ------------------------------------------------------------------ updates
    def integrate(self, points_w: np.ndarray, valid_hit: np.ndarray, sensor_w: np.ndarray, stamp: float, epoch=None):
        """points_w (N,3) world endpoints; valid_hit (N,) True where the endpoint is a real surface
        (False = free space up to max range, no hit); sensor_w (3,) camera centre in the world.
        epoch: self.epoch read before the pose of these rays was; if the map was cleared since (a new bench pose),
        the rays belong to the old pose and are dropped. Returns None then."""
        t0 = time.perf_counter()
        c = self.cfg
        with self._lock:
            if epoch is not None and epoch != self.epoch:
                return None
            o = (np.asarray(sensor_w, float) - self.origin) / self.res
            e = (np.asarray(points_w, float) - self.origin) / self.res
            use_t = self.T is not None
            n = _cast_rays(self.L, o, np.ascontiguousarray(e), np.ascontiguousarray(valid_hit, dtype=np.bool_),
                           np.float32(c.miss_logodds), np.float32(c.hit_logodds),
                           np.float32(c.min_logodds), np.float32(c.max_logodds),
                           self.T if use_t else _NO_T, np.float32(time.time() - self._t0), use_t)
            self.stamp = stamp
            self.n_integrated += 1
        self.last_ms = (time.perf_counter() - t0) * 1000
        self.last_rays = len(points_w)
        return n

    def clear(self):
        with self._lock:
            self.L[:] = 0
            if self.T is not None:
                self.T[:] = 0
            self.n_integrated = 0
            self.epoch += 1

    def support_mask(self, snap: GridSnapshot, drone_xyz, below_m=0.05, seed_r=1.2, max_r=4.0) -> np.ndarray | None:
        """The surface a parked drone stands on, as cells of snap (a band snapshot of this map): occupied cells whose
        band voxels all lie below the drone's body (centres more than below_m under drone_xyz's z), 8-connected to
        such a cell within seed_r of the drone, and within max_r of it. A drone parked on a bench at 0.78 m, asked
        about flying at 1.5 m (band from 0.5 m), stands inside the bench's keep-out zone; it takes off vertically
        from the bench, so the bench is not in its way. Things standing higher than the drone's body stay obstacles,
        and so does anything not connected to what it stands on. None when nothing in the band is below the drone."""
        lo, hi = snap.band
        base = float(drone_xyz[2]) - below_m
        z0, res = float(self.origin[2]), self.res
        k0 = int(np.clip(math.floor((lo - z0) / res), 0, self.n_z))
        k1 = int(np.clip(math.ceil((hi - z0) / res), 0, self.n_z))
        kb = int(np.clip(math.ceil((base - z0) / res - 0.5), k0, k1))      # voxels k < kb have centres below base
        if kb <= k0:
            return None
        c = np.floor((np.asarray(drone_xyz, float)[:2] - snap.origin_xy) / snap.resolution).astype(int)
        r = int(math.ceil(max_r / snap.resolution))
        i0, i1 = max(c[0] - r, 0), min(c[0] + r + 1, snap.occupied.shape[0])
        j0, j1 = max(c[1] - r, 0), min(c[1] + r + 1, snap.occupied.shape[1])
        if i1 <= i0 or j1 <= j0:
            return None
        thr = np.float32(self.cfg.occupied_logodds)
        with self._lock:
            if not np.allclose(self.origin[:2], snap.origin_xy):     # the window moved since the snapshot
                return None
            low = (self.L[i0:i1, j0:j1, k0:kb] > thr).any(axis=2)
            high = (self.L[i0:i1, j0:j1, kb:k1] > thr).any(axis=2) if k1 > kb else np.zeros_like(low)
        cand = low & ~high
        if not cand.any():
            return None
        ii, jj = np.ogrid[i0:i1, j0:j1]
        d2 = (ii - c[0]) ** 2 + (jj - c[1]) ** 2
        cand &= d2 <= r * r
        n, lab = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
        seeds = np.unique(lab[cand & (d2 <= (seed_r / snap.resolution) ** 2)])
        seeds = seeds[seeds > 0]
        if not len(seeds):
            return None
        out = np.zeros(snap.occupied.shape, bool)
        out[i0:i1, j0:j1] = np.isin(lab, seeds)
        return out

    # ------------------------------------------------------------------ queries
    def band_for(self, drone_z: float) -> tuple[float, float]:
        c = self.cfg
        lo = max(c.ground_z_m + c.obstacle_min_height_m, drone_z - c.band_below_m)
        hi = max(lo + self.res, drone_z + c.band_above_m)
        return lo, hi

    def object_snapshot(self) -> GridSnapshot:
        """Footprints of everything standing above the ground (all heights up to z_max), whatever the drone's
        altitude: used to measure a stand-off from an object's edge even when the drone flies above it."""
        lo = self.cfg.ground_z_m + self.cfg.obstacle_min_height_m
        return self._band_snapshot(lo, self.cfg.z_max_m)

    def snapshot(self, drone_z: float) -> GridSnapshot:
        lo, hi = self.band_for(drone_z)
        return self._band_snapshot(lo, hi)

    def _band_snapshot(self, lo: float, hi: float) -> GridSnapshot:
        k0 = int(np.clip(math.floor((lo - self.origin[2]) / self.res), 0, self.n_z))
        k1 = int(np.clip(math.ceil((hi - self.origin[2]) / self.res), 0, self.n_z))
        if k1 <= k0:
            k1 = min(k0 + 1, self.n_z)
        occ = np.empty((self.n_xy, self.n_xy), np.bool_)
        known = np.empty((self.n_xy, self.n_xy), np.bool_)
        with self._lock:
            _project_band(self.L, k0, k1, np.float32(self.cfg.occupied_logodds), occ, known)
            suspect = None
            if self.T is not None:
                suspect = np.empty((self.n_xy, self.n_xy), np.bool_)
                _project_suspect(self.L, k0, k1, np.float32(0.05), np.float32(self.cfg.occupied_logodds), suspect)
            return GridSnapshot(self.stamp, self.origin[:2].copy(), self.res, occ, known, (lo, hi), suspect)

    def occupied_points(self, max_points=20000) -> np.ndarray:
        """World xyz of occupied voxels (for 3D display / tests)."""
        with self._lock:
            idx = np.argwhere(self.L > self.cfg.occupied_logodds)
        if len(idx) > max_points:
            idx = idx[np.linspace(0, len(idx) - 1, max_points).astype(int)]
        return self.origin + (idx + 0.5) * self.res


def _shift_xy(L, dx, dy):
    """Content moves so that new[i] = old[i + dx]; vacated cells become unknown (0)."""
    out = np.zeros_like(L)
    nx, ny = L.shape[:2]
    if abs(dx) >= nx or abs(dy) >= ny:
        return out
    xs_old = slice(max(dx, 0), nx + min(dx, 0))
    xs_new = slice(max(-dx, 0), nx + min(-dx, 0))
    ys_old = slice(max(dy, 0), ny + min(dy, 0))
    ys_new = slice(max(-dy, 0), ny + min(-dy, 0))
    out[xs_new, ys_new] = L[xs_old, ys_old]
    return out


def depth_to_rays(depth_m: np.ndarray, cam, pose, stride: int, min_d: float, max_d: float,
                  grid_uv=None):
    """Depth image -> (world endpoints, hit mask, sensor origin).

    Pixels with depth in [min_d, max_d] are hits. Pixels farther than max_d become free-space rays
    truncated at max_d (no hit). Invalid (0) pixels are dropped."""
    if grid_uv is None:
        vs, us = np.mgrid[stride // 2:depth_m.shape[0]:stride, stride // 2:depth_m.shape[1]:stride]
        grid_uv = (us.ravel().astype(np.float32), vs.ravel().astype(np.float32))
    us, vs = grid_uv
    z = depth_m[vs.astype(int), us.astype(int)]
    keep = z > min_d
    us, vs, z = us[keep], vs[keep], z[keep]
    hit = z <= max_d
    z = np.minimum(z, max_d)
    p_c = cam.deproject(us, vs, z)
    R, t = cam.cam_to_world(pose)
    p_w = p_c @ R.T + t
    return p_w, hit, t
