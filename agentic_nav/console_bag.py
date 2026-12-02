"""Drone-console recordings (rosbag2 MCAP, ~/console/data/bags/<name>) as a camera + LiDAR + pose source.

The drone console (ROS 2 Jazzy) records with the MCAP storage plugin and metadata version 9, which ROS 2
Humble cannot open. This module reads the container directly and decodes the few message types it needs
from their CDR bytes, so `--source console_bag` runs in agentic_nav's venv without ROS. Files are only
opened for reading.

What a recording gives:
  colour   <ns>/realsense/color/image_raw (rgb8/bgr8) or .../compressed
  depth    aligned_depth_to_color (raw or compressedDepth) if recorded, else depth/image_rect_raw, which is
           aligned to colour here with the D435i's depth/colour intrinsics and factory extrinsics (from the
           recording, or from config/drone_console/, captured by scripts/check_drone_console.py)
  LiDAR    <ns>/livox/lidar (PointCloud2)
  pose     <ns>/local_position/pose (PoseStamped), when MAVROS was running; otherwise the bench pose
Recorded times are shifted onto the wall clock (t_wall = wall0 + (t_rec - rec0) / speed), so freshness and
timeout checks behave as they would live.

MCAP reference: https://mcap.dev/spec (reader adapted from Track Fly's track_fly/mcap_bag.py)."""
from __future__ import annotations

import ctypes
import ctypes.util
import math
import os
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .camera import Frame, FrameSource
from .fc_link import BaseLink
from .geometry import Pose, quat_to_R

CALIB_DIR = Path(__file__).resolve().parent.parent / "config" / "drone_console"
MAGIC = b"\x89MCAP0\r\n"
OP_SCHEMA, OP_CHANNEL, OP_MESSAGE, OP_CHUNK, OP_FOOTER, OP_DATA_END = 3, 4, 5, 6, 2, 15


class BagError(ValueError):
    pass


# ================================================================================= MCAP container
@dataclass(frozen=True)
class BagMessage:
    topic: str
    schema: str
    log_time_ns: int
    data: bytes


def bag_files(path) -> list[Path]:
    p = Path(os.path.expanduser(str(path)))
    if p.is_dir():
        def key(f):
            tail = f.stem.rsplit("_", 1)[-1]
            return (int(tail) if tail.isdigit() else -1, f.name)
        files = sorted(p.glob("*.mcap"), key=key)
        if not files:
            raise BagError(f"no .mcap file in {p}")
        return files
    if not p.is_file():
        raise BagError(f"{p} does not exist")
    return [p]


_ZSTD = None


def _decompress(kind: str, data: bytes, size: int) -> bytes:
    global _ZSTD
    if kind == "":
        return data
    if kind == "zstd":
        if _ZSTD is None:
            name = ctypes.util.find_library("zstd")
            if not name:
                raise BagError("zstd-compressed recording and no system libzstd")
            _ZSTD = ctypes.CDLL(name)
            _ZSTD.ZSTD_decompress.restype = ctypes.c_size_t
            _ZSTD.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
            _ZSTD.ZSTD_isError.restype = ctypes.c_uint
            _ZSTD.ZSTD_isError.argtypes = [ctypes.c_size_t]
        out = ctypes.create_string_buffer(size)
        n = _ZSTD.ZSTD_decompress(out, size, bytes(data), len(data))
        if _ZSTD.ZSTD_isError(n) or n != size:
            raise BagError("zstd chunk failed to decompress")
        return out.raw
    if kind == "lz4":
        try:
            import lz4.frame
        except ImportError as exc:
            raise BagError("lz4-compressed recording and no lz4 module") from exc
        return lz4.frame.decompress(bytes(data))
    raise BagError(f"unsupported chunk compression {kind!r}")


def _string(buf, pos):
    (n,) = struct.unpack_from("<I", buf, pos)
    return bytes(buf[pos + 4:pos + 4 + n]).decode("utf-8"), pos + 4 + n


class _McapState:
    def __init__(self):
        self.schemas, self.channels = {}, {}

    def record(self, op, body):
        if op == OP_SCHEMA:
            (sid,) = struct.unpack_from("<H", body, 0)
            self.schemas[sid], _ = _string(body, 2)
        elif op == OP_CHANNEL:
            cid, sid = struct.unpack_from("<HH", body, 0)
            topic, _ = _string(body, 4)
            self.channels[cid] = (topic, self.schemas.get(sid, ""))
        elif op == OP_MESSAGE:
            cid, _seq, log_time, _pub = struct.unpack_from("<HIQQ", body, 0)
            if cid not in self.channels:
                raise BagError(f"message on unknown channel {cid}")
            topic, schema = self.channels[cid]
            return BagMessage(topic, schema, log_time, bytes(body[22:]))
        return None


def _iter_file(path, wanted):
    st = _McapState()
    with open(path, "rb") as f:                       # read-only
        if f.read(8) != MAGIC:
            raise BagError(f"{path} is not an MCAP file")
        while True:
            head = f.read(9)
            if len(head) < 9:
                return
            op, length = struct.unpack("<BQ", head)
            if op in (OP_DATA_END, OP_FOOTER):
                return
            if op == OP_CHUNK:
                fixed = f.read(32)
                if len(fixed) < 32:
                    return
                _s, _e, size, _crc, nlen = struct.unpack("<QQQII", fixed)
                kind = f.read(nlen).decode()
                (rlen,) = struct.unpack("<Q", f.read(8))
                payload = f.read(rlen)
                if len(payload) < rlen:
                    return
                rest = length - 32 - nlen - 8 - rlen
                if rest:
                    f.seek(rest, os.SEEK_CUR)
                buf = _decompress(kind, payload, size)
                pos, end = 0, len(buf)
                mv = memoryview(buf)
                while pos + 9 <= end:
                    iop, ilen = struct.unpack_from("<BQ", buf, pos)
                    pos += 9
                    if pos + ilen > end:
                        raise BagError("truncated record inside a chunk")
                    m = st.record(iop, mv[pos:pos + ilen])
                    pos += ilen
                    if m is not None and (wanted is None or m.topic in wanted):
                        yield m
            elif op in (OP_SCHEMA, OP_CHANNEL, OP_MESSAGE):
                body = f.read(length)
                if len(body) < length:
                    return
                m = st.record(op, body)
                if m is not None and (wanted is None or m.topic in wanted):
                    yield m
            else:
                f.seek(length, os.SEEK_CUR)


def iter_messages(path, topics=None):
    wanted = None if topics is None else set(topics)
    for f in bag_files(path):
        yield from _iter_file(f, wanted)


def bag_topics(path) -> dict:
    """{topic: type} from metadata.yaml (rosbag2 directory), else by reading the data."""
    p = Path(os.path.expanduser(str(path)))
    meta = p / "metadata.yaml" if p.is_dir() else None
    if meta is not None and meta.is_file():
        import yaml
        info = (yaml.safe_load(meta.read_text()) or {}).get("rosbag2_bagfile_information") or {}
        found = {e["topic_metadata"]["name"]: e["topic_metadata"].get("type", "")
                 for e in info.get("topics_with_message_count") or []
                 if e.get("topic_metadata", {}).get("name") and e.get("message_count", 1)}
        if found:
            return found
    return {m.topic: m.schema for m in iter_messages(p)}


# =================================================================================== CDR decoding
class Cdr:
    """Little-endian plain CDR (what ROS 2 writes), aligned relative to the payload after the 4-byte header."""

    def __init__(self, data: bytes):
        if len(data) < 4 or data[1] != 1:
            raise BagError("not little-endian CDR")
        self.b, self.o = data, 4

    def _align(self, n):
        self.o += (-(self.o - 4)) % n

    def prim(self, fmt):
        size = struct.calcsize("<" + fmt)
        self._align(size)
        (v,) = struct.unpack_from("<" + fmt, self.b, self.o)
        self.o += size
        return v

    def array(self, fmt, n):
        size = struct.calcsize("<" + fmt)
        self._align(size)
        v = struct.unpack_from(f"<{n}{fmt}", self.b, self.o)
        self.o += size * n
        return v

    def string(self):
        n = self.prim("I")
        s = bytes(self.b[self.o:self.o + n]).split(b"\0", 1)[0].decode("utf-8", "replace")
        self.o += n
        return s

    def octets(self) -> memoryview:
        n = self.prim("I")
        v = memoryview(self.b)[self.o:self.o + n]
        self.o += n
        return v

    def header(self):
        sec, nsec = self.prim("i"), self.prim("I")
        return sec + nsec * 1e-9, self.string()


def decode_image(data):
    c = Cdr(data)
    stamp, frame = c.header()
    h, w = c.prim("I"), c.prim("I")
    enc = c.string()
    big, step = c.prim("B"), c.prim("I")
    return {"stamp": stamp, "frame": frame, "height": h, "width": w, "encoding": enc, "is_bigendian": big,
            "step": step, "data": c.octets()}


def decode_compressed(data):
    c = Cdr(data)
    stamp, frame = c.header()
    return {"stamp": stamp, "frame": frame, "format": c.string(), "data": c.octets()}


def decode_camera_info(data):
    c = Cdr(data)
    stamp, frame = c.header()
    h, w = c.prim("I"), c.prim("I")
    model = c.string()
    nd = c.prim("I")
    d = c.array("d", nd) if nd else ()
    return {"stamp": stamp, "frame": frame, "height": h, "width": w, "distortion_model": model, "d": list(d),
            "k": list(c.array("d", 9)), "r": list(c.array("d", 9)), "p": list(c.array("d", 12))}


def decode_pointcloud2(data):
    c = Cdr(data)
    stamp, frame = c.header()
    h, w = c.prim("I"), c.prim("I")
    fields = []
    for _ in range(c.prim("I")):
        name = c.string()
        fields.append((name, c.prim("I"), c.prim("B"), c.prim("I")))
    big = bool(c.prim("B"))
    step, row = c.prim("I"), c.prim("I")
    return {"stamp": stamp, "frame": frame, "height": h, "width": w, "fields": fields, "is_bigendian": big,
            "point_step": step, "row_step": row, "data": c.octets()}


def decode_pose_stamped(data):
    c = Cdr(data)
    stamp, frame = c.header()
    p = c.array("d", 3)
    q = c.array("d", 4)                              # x y z w
    return {"stamp": stamp, "frame": frame, "xyz": p, "quat_xyzw": q}


def decode_imu(data):
    c = Cdr(data)
    stamp, frame = c.header()
    q = c.array("d", 4)
    c.array("d", 9)
    w = c.array("d", 3)
    c.array("d", 9)
    a = c.array("d", 3)
    return {"stamp": stamp, "frame": frame, "orientation_xyzw": q, "gyro": w, "accel": a}


def image_array(m) -> np.ndarray:
    """Decoded Image -> RGB uint8 or depth float32 metres."""
    enc, h, w, step = m["encoding"].lower(), m["height"], m["width"], m["step"]
    buf = np.frombuffer(m["data"], np.uint8)
    if enc in ("rgb8", "bgr8"):
        img = buf.reshape(h, step)[:, :w * 3].reshape(h, w, 3)
        return np.ascontiguousarray(img[..., ::-1]) if enc == "bgr8" else img.copy()
    if enc in ("16uc1", "mono16"):
        return buf.view(">u2" if m["is_bigendian"] else "<u2").reshape(h, step // 2)[:, :w].astype(np.float32) * 0.001
    if enc == "32fc1":
        d = buf.view(">f4" if m["is_bigendian"] else "<f4").reshape(h, step // 4)[:, :w].astype(np.float32)
        return np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
    raise BagError(f"unsupported image encoding {m['encoding']!r}")


def compressed_array(m) -> np.ndarray:
    buf = np.frombuffer(m["data"], np.uint8)
    if "compresseddepth" in m["format"].lower():
        k = bytes(m["data"][:64]).find(b"\x89PNG")
        if k < 0:
            raise BagError("compressedDepth without a PNG payload")
        d = cv2.imdecode(buf[k:], cv2.IMREAD_UNCHANGED)
        return d.astype(np.float32) * 0.001
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise BagError(f"cannot decode {m['format']!r}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ===================================================================================== calibration
def load_camera_info_yaml(path) -> dict:
    import yaml
    d = yaml.safe_load(Path(path).read_text())
    return {"frame": d.get("frame_id", ""), "width": int(d["image_width"]), "height": int(d["image_height"]),
            "k": [float(v) for v in d["camera_matrix"]["data"]]}


def load_tf_static_yaml(path) -> list[tuple]:
    import yaml
    d = yaml.safe_load(Path(path).read_text()) or {}
    return [(t["parent"], t["child"], tuple(t["translation_m"]), tuple(t["rotation_xyzw"])) for t in d.get("transforms") or []]


def static_transform(transforms, target: str, source: str):
    """(R, t) with p_target = R @ p_source + t, from (parent, child, t, q_xyzw) static transforms."""
    parent = {c: (p, np.asarray(t, float), quat_to_R((q[3], q[0], q[1], q[2]))) for p, c, t, q in transforms}

    def to_root(f):
        R, t, seen = np.eye(3), np.zeros(3), set()
        while f in parent:
            if f in seen:
                raise BagError("loop in the static transforms")
            seen.add(f)
            p, tp, Rp = parent[f]
            R, t = Rp @ R, Rp @ t + tp
            f = p
        return f, R, t
    rt, Rt, tt = to_root(target)
    rs, Rs, ts = to_root(source)
    if rt != rs:
        raise BagError(f"{target} and {source} are not connected in the static transforms")
    return Rt.T @ Rs, Rt.T @ (ts - tt)


try:
    from numba import njit
except ImportError:  # pragma: no cover - numba is in requirements.txt
    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]


@njit(cache=True, nogil=True)
def _align_kernel(depth, kd, kc, R, t, out):
    """depth (h, w) m in the depth camera -> out (H, W) m in the colour camera; z-buffer, 2x2 splat."""
    h, w = depth.shape
    H, W = out.shape
    for v in range(h):
        for u in range(w):
            z = depth[v, u]
            if z <= 0.0:
                continue
            x, y = (u - kd[2]) / kd[0] * z, (v - kd[3]) / kd[1] * z
            X = R[0, 0] * x + R[0, 1] * y + R[0, 2] * z + t[0]
            Y = R[1, 0] * x + R[1, 1] * y + R[1, 2] * z + t[1]
            Z = R[2, 0] * x + R[2, 1] * y + R[2, 2] * z + t[2]
            if Z <= 0.05:
                continue
            u0 = int(math.floor(kc[0] * X / Z + kc[2]))
            v0 = int(math.floor(kc[1] * Y / Z + kc[3]))
            for dv in range(2):
                for du in range(2):
                    uu, vv = u0 + du, v0 + dv
                    if 0 <= uu < W and 0 <= vv < H:
                        cur = out[vv, uu]
                        if cur == 0.0 or Z < cur:
                            out[vv, uu] = Z


class DepthAligner:
    """Depth image (depth camera) -> depth aligned to the colour image, like realsense2_camera's align_depth.

    Each valid depth pixel is lifted to 3D, moved into the colour camera and splatted over the 2x2 colour pixels
    around its projection (the depth camera's wider lens covers ~1.5 colour pixels per depth pixel); the nearest
    surface wins (z-buffer). One numba pass, a few ms for 640x480."""

    def __init__(self, Kd, Kc, R_cd, t_cd, color_size):
        Kd, Kc = np.asarray(Kd, float).reshape(3, 3), np.asarray(Kc, float).reshape(3, 3)
        self.kd = np.array([Kd[0, 0], Kd[1, 1], Kd[0, 2], Kd[1, 2]])
        self.kc = np.array([Kc[0, 0], Kc[1, 1], Kc[0, 2], Kc[1, 2]])
        self.R, self.t = np.ascontiguousarray(R_cd, float), np.ascontiguousarray(t_cd, float)
        self.W, self.H = int(color_size[0]), int(color_size[1])

    def align(self, depth_m: np.ndarray) -> np.ndarray:
        out = np.zeros((self.H, self.W), np.float32)
        _align_kernel(np.ascontiguousarray(depth_m, np.float32), self.kd, self.kc, self.R, self.t, out)
        return out


# ============================================================================== the recording index
@dataclass
class BagLayout:
    color: str | None = None
    color_kind: str = ""                 # image | compressed
    depth: str | None = None
    depth_kind: str = ""                 # aligned | aligned_compressed | unaligned
    color_info: str | None = None
    depth_info: str | None = None
    pose: str | None = None
    lidar: str | None = None
    tf_static: str | None = None


def layout(topics: dict, ns: str = "/mavros") -> BagLayout:
    ns = ns.rstrip("/")
    r = f"{ns}/realsense"
    L = BagLayout()
    if f"{r}/color/image_raw" in topics:
        L.color, L.color_kind = f"{r}/color/image_raw", "image"
    elif f"{r}/color/image_raw/compressed" in topics:
        L.color, L.color_kind = f"{r}/color/image_raw/compressed", "compressed"
    for name, kind in ((f"{r}/aligned_depth_to_color/image_raw", "aligned"),
                       (f"{r}/aligned_depth_to_color/image_raw/compressedDepth", "aligned_compressed"),
                       (f"{r}/depth/image_rect_raw", "unaligned")):
        if name in topics:
            L.depth, L.depth_kind = name, kind
            break
    L.color_info = f"{r}/color/camera_info" if f"{r}/color/camera_info" in topics else None
    L.depth_info = f"{r}/depth/camera_info" if f"{r}/depth/camera_info" in topics else None
    L.pose = f"{ns}/local_position/pose" if f"{ns}/local_position/pose" in topics else None
    L.lidar = f"{ns}/livox/lidar" if f"{ns}/livox/lidar" in topics else None
    L.tf_static = f"{ns}/tf_static" if f"{ns}/tf_static" in topics else None
    return L


# ========================================================================================= sources
class BagPoseLink(BaseLink):
    """Poses recorded from MAVROS in the console recording (local_position/pose), on the replay clock."""
    kind = "replay"

    def __init__(self):
        super().__init__("shadow")

    def state(self):
        return {"connected": True, "armed": False, "mode": "REPLAY", "landed": None, "battery": None}


class ConsoleBagPlayer:
    """Plays a console recording into a FrameSource (colour + aligned depth), an optional LiDAR source and an
    optional pose link, all on one shifted clock."""

    def __init__(self, path, ns="/mavros", speed=1.0, loop=False, calib_dir=CALIB_DIR, lidar=None):
        self.path = Path(os.path.expanduser(str(path)))
        self.topics = bag_topics(self.path)
        self.layout = layout(self.topics, ns)
        if self.layout.color is None or self.layout.depth is None:
            raise BagError(f"{self.path} has no RealSense colour + depth under {ns}/realsense (topics: "
                           f"{', '.join(sorted(self.topics))})")
        self.speed, self.loop = float(speed), bool(loop)
        self.calib_dir = Path(calib_dir)
        self.frames = ConsoleBagSource(self)
        self.lidar = lidar                                   # lidar.BagLidarSource or None
        self.link = BagPoseLink() if self.layout.pose else None
        self.aligner = None
        self.K = None
        self._stop = threading.Event()
        self._thread = None
        self.state, self.error, self.loops = "starting", None, 0
        self.n_aligned = 0
        self.n_late = 0
        self.align_ms = 0.0

    # ---- calibration
    def _calibrate(self):
        L = self.layout
        info_c = info_d = None
        want = [t for t in (L.color_info, L.depth_info) if t]      # the intrinsics, if they were recorded
        for m in (iter_messages(self.path, topics=want) if want else ()):
            if m.topic == L.color_info and info_c is None:
                info_c = decode_camera_info(m.data)
            elif m.topic == L.depth_info and info_d is None:
                info_d = decode_camera_info(m.data)
            if info_c is not None and (info_d is not None or not L.depth_info):
                break
        # the depth-to-colour extrinsics always come from config/drone_console/tf_static.yaml (this D435i's
        # factory calibration, as the console's driver publishes it)
        if info_c is None:
            info_c = load_camera_info_yaml(self.calib_dir / "color_camera_info.yaml")
            self.calibration_source = f"{self.calib_dir}"
        else:
            self.calibration_source = "the recording"
        k = info_c["k"]
        self.K = {"fx": k[0], "fy": k[4], "cx": k[2], "cy": k[5], "width": info_c["width"], "height": info_c["height"]}
        self.frames.K = self.K
        if L.depth_kind == "unaligned":
            if info_d is None:
                info_d = load_camera_info_yaml(self.calib_dir / "depth_camera_info.yaml")
            tfs = load_tf_static_yaml(self.calib_dir / "tf_static.yaml")
            R, t = static_transform(tfs, "realsense_color_optical_frame", "realsense_depth_optical_frame")
            self.aligner = DepthAligner(info_d["k"], info_c["k"], R, t, (info_c["width"], info_c["height"]))

    def start(self):
        self._calibrate()
        self._thread = threading.Thread(target=self._play, daemon=True, name="console-bag")
        self._thread.start()
        t_end = time.time() + 10
        while self.frames.latest() is None and time.time() < t_end and self.state != "error":
            time.sleep(0.02)
        if self.state == "error":
            raise BagError(self.error)
        return self

    def _decode_color(self, m):
        if self.layout.color_kind == "compressed":
            d = decode_compressed(m.data)
            return d["stamp"], compressed_array(d)
        d = decode_image(m.data)
        return d["stamp"], image_array(d)

    def _decode_depth(self, m):
        if self.layout.depth_kind == "aligned_compressed":
            d = decode_compressed(m.data)
            return d["stamp"], compressed_array(d)
        d = decode_image(m.data)
        return d["stamp"], image_array(d)

    def _play(self):
        L = self.layout
        topics = [t for t in (L.color, L.depth, L.pose, L.lidar if self.lidar is not None else None) if t]
        try:
            while not self._stop.is_set():
                rec0 = wall0 = None
                colors, depths = {}, {}
                self.state = "playing"
                for m in iter_messages(self.path, topics=topics):
                    if self._stop.is_set():
                        return
                    if rec0 is None:
                        rec0, wall0 = m.log_time_ns * 1e-9, time.time()
                    due = wall0 + (m.log_time_ns * 1e-9 - rec0) / self.speed
                    if due > time.time():
                        self._stop.wait(due - time.time())
                    shift = lambda s: wall0 + (s - rec0) / self.speed       # noqa: E731
                    if time.time() - due > 0.25 and m.topic in (L.color, L.depth):
                        self.n_late += 1                     # behind schedule: drop camera frames, as a live
                        continue                             # camera does for a slow consumer
                    if m.topic == L.color:
                        s, img = self._decode_color(m)
                        colors[s] = img
                        self._pair(colors, depths, shift)
                    elif m.topic == L.depth:
                        s, d = self._decode_depth(m)
                        depths[s] = d
                        self._pair(colors, depths, shift)
                    elif m.topic == L.pose:
                        p = decode_pose_stamped(m.data)
                        x, y, z, w = p["quat_xyzw"]
                        self.link.poses.add(Pose(shift(p["stamp"]), np.asarray(p["xyz"], float), quat_to_R((w, x, y, z))))
                        self.link.counts["pose"] += 1
                    elif m.topic == L.lidar:
                        self.lidar.offer_cdr(m.data, shift)
                self.loops += 1
                if not self.loop:
                    self.state = "finished"
                    self.frames.state = "finished"
                    return
        except Exception as exc:                                    # surfaced in the console / start()
            self.state, self.error = "error", repr(exc)
            self.frames.state, self.frames.error = "error", repr(exc)

    def _pair(self, colors, depths, shift, tol=0.012):
        for s in sorted(colors):
            match = min(depths, key=lambda d: abs(d - s), default=None)
            if match is None or abs(match - s) > tol:
                continue
            color, depth = colors.pop(s), depths.pop(match)
            for old in [c for c in colors if c < s]:
                colors.pop(old)
            for old in [d for d in depths if d < match]:
                depths.pop(old)
            if self.aligner is not None:
                t0 = time.perf_counter()
                depth = self.aligner.align(depth)
                self.align_ms = (time.perf_counter() - t0) * 1000
                self.n_aligned += 1
            if depth.shape != color.shape[:2]:
                raise BagError(f"depth {depth.shape} does not match colour {color.shape[:2]}")
            self.frames.publish(Frame(color, depth, shift(s), self.frames.n_frames, self.K))
            return
        for d in (colors, depths):
            while len(d) > 6:
                d.pop(min(d))

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)

    def info(self) -> dict:
        L = self.layout
        return {"bag": str(self.path), "state": self.state, "error": self.error, "loops": self.loops,
                "speed": self.speed, "color": L.color, "depth": f"{L.depth} ({L.depth_kind})", "pose": L.pose,
                "lidar": L.lidar, "aligned_frames": self.n_aligned, "align_ms": round(self.align_ms, 1),
                "dropped_late": self.n_late,
                "calibration": getattr(self, "calibration_source", None)}


class ConsoleBagSource(FrameSource):
    """The colour + depth frames of a console recording (driven by its ConsoleBagPlayer)."""
    name = "console_bag"

    def __init__(self, player):
        super().__init__()
        self.player = player

    def publish(self, frame):
        self.state = "ready"
        self._publish(frame)

    def start(self):
        self.player.start()
        return self

    def stop(self):
        self.player.stop()

    def info(self):
        d = super().info()
        d.update(bag=self.player.info())
        return d
