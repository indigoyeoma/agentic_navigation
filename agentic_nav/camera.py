"""RGB-D frame sources: the RealSense D435i, a recording (replay) and the simulator (sim/world.py).

All sources produce Frame objects: color (RGB uint8), depth (float32 m, aligned to color, 0 =
invalid), intrinsics, capture time on the host clock and a sequence number. Only the newest frame is
kept, so slow consumers never work on stale data (they skip frames instead)."""
from __future__ import annotations

import json
import os
import statistics
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Frame:
    color: np.ndarray       # HxWx3 RGB uint8
    depth: np.ndarray       # HxW float32 meters, aligned to color
    stamp: float            # capture time, host epoch seconds
    seq: int
    K: dict                 # fx fy cx cy width height
    pose: object = None     # geometry.Pose at capture, when the source knows it (simulator, replay)


class FrameSource:
    name = "base"

    def __init__(self):
        self._lock = threading.Lock()
        self._latest: Frame | None = None
        self._cond = threading.Condition(self._lock)
        self.n_frames = 0
        self.state, self.error = "starting", None
        self.K = None
        self.measured_fps = 0.0
        self._fps_t, self._fps_n = time.time(), 0

    def _publish(self, f: Frame):
        with self._cond:
            self._latest = f
            self.n_frames += 1
            self._cond.notify_all()
        now = time.time()
        if now - self._fps_t >= 2.0:
            self.measured_fps = round((self.n_frames - self._fps_n) / (now - self._fps_t), 1)
            self._fps_t, self._fps_n = now, self.n_frames

    def latest(self) -> Frame | None:
        with self._lock:
            return self._latest

    def wait_newer(self, seq: int, timeout: float = 1.0) -> Frame | None:
        """Block until a frame with sequence number > seq exists (or timeout)."""
        with self._cond:
            ok = self._cond.wait_for(lambda: self._latest is not None and self._latest.seq > seq, timeout)
            return self._latest if ok else None

    def info(self) -> dict:
        return {"source": self.name, "state": self.state, "error": self.error, "fps": self.measured_fps,
                "frames": self.n_frames, "K": self.K}

    def start(self):
        return self

    def stop(self):
        pass


class RealSenseSource(FrameSource):
    """D435i color + depth aligned to color. A supervisor restarts the pipeline if the camera drops
    off USB (it does on this Jetson's hub ports). Capture time = the SDK's global-time stamp when
    available (host-synchronised), else arrival time."""
    name = "realsense"

    def __init__(self, width=640, height=480, fps=30):
        super().__init__()
        self.width, self.height, self.fps = width, height, fps
        self.device = {}
        self._stop = threading.Event()
        self._thread = None
        self.align_ms = 0.0

    def start(self, wait_s: float = 15.0):
        self._thread = threading.Thread(target=self._supervise, daemon=True, name="realsense")
        self._thread.start()
        t_end = time.time() + wait_s
        while self._latest is None and time.time() < t_end:
            time.sleep(0.05)
        if self._latest is None:
            raise RuntimeError(f"RealSense: no frames ({self.error})")
        return self

    def _open(self):
        import pyrealsense2 as rs
        ctx = rs.context()
        if len(ctx.query_devices()) == 0:
            raise RuntimeError("no RealSense device (check the USB cable/port; rs-enumerate-devices)")
        dev = ctx.query_devices()[0]
        self.device = {k: dev.get_info(getattr(rs.camera_info, k)) for k in
                       ("name", "serial_number", "firmware_version", "usb_type_descriptor")
                       if dev.supports(getattr(rs.camera_info, k))}
        pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.rgb8, self.fps)
        cfg.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        prof = pipe.start(cfg)
        dsensor = prof.get_device().first_depth_sensor()
        scale = dsensor.get_depth_scale()
        try:  # global time domain = host-synchronised hardware timestamps
            dsensor.set_option(rs.option.global_time_enabled, 1)
        except Exception:
            pass
        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = {"fx": intr.fx, "fy": intr.fy, "cx": intr.ppx, "cy": intr.ppy, "width": intr.width,
                  "height": intr.height}
        return rs, pipe, rs.align(rs.stream.color), scale

    def _supervise(self):
        while not self._stop.is_set():
            try:
                rs, pipe, align, scale = self._open()
            except Exception as exc:
                self.state, self.error, self.measured_fps = "error", str(exc), 0.0
                self._stop.wait(2.0)
                continue
            self.state, self.error = "ready", None
            try:
                for _ in range(60):                     # ~2 s: auto-exposure and white balance settle
                    pipe.wait_for_frames(5000)          # (after 10 frames the image is still dark and green)
                while not self._stop.is_set():
                    fs = pipe.wait_for_frames(2000)
                    arrival = time.time()
                    t0 = time.perf_counter()
                    fs = align.process(fs)
                    c, d = fs.get_color_frame(), fs.get_depth_frame()
                    if not c or not d:
                        continue
                    depth = np.asanyarray(d.get_data()).astype(np.float32) * scale
                    self.align_ms = (time.perf_counter() - t0) * 1000
                    dom = str(c.get_frame_timestamp_domain()).split(".")[-1]
                    stamp = c.get_timestamp() / 1000.0 if dom in ("global_time", "system_time") else arrival
                    if abs(stamp - arrival) > 1.0:      # clock domain not host-synchronised after all
                        stamp = arrival
                    self._publish(Frame(np.asanyarray(c.get_data()).copy(), depth, stamp, self.n_frames, self.K))
            except Exception as exc:
                self.state, self.error, self.measured_fps = "error", f"camera lost: {exc}", 0.0
            finally:
                try:
                    pipe.stop()
                except Exception:
                    pass
            self._stop.wait(1.0)

    def info(self):
        d = super().info()
        d.update(device=self.device, align_ms=round(self.align_ms, 1))
        return d

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=4)


class ReplaySource(FrameSource):
    """Plays a recording made by recorder.py at its original pace (or `speed` times faster).
    Each frame carries the pose recorded with it."""
    name = "replay"

    def __init__(self, rec_dir: str | Path, speed: float = 1.0, loop: bool = False):
        super().__init__()
        self.dir = Path(rec_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.items = [json.loads(line) for line in (self.dir / "frames.jsonl").read_text().splitlines() if line.strip()]
        if not self.items:
            raise RuntimeError(f"empty recording {self.dir}")
        self.K = self.meta["K"]
        self.speed, self.loop = speed, loop
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._play, daemon=True, name="replay")
        self._thread.start()
        t_end = time.time() + 5
        while self._latest is None and time.time() < t_end:
            time.sleep(0.02)
        return self

    def _play(self):
        self.state = "ready"
        while not self._stop.is_set():
            t_rec0, t_wall0 = self.items[0]["stamp"], time.time()
            for it in self.items:
                if self._stop.is_set():
                    return
                delay = (it["stamp"] - t_rec0) / self.speed - (time.time() - t_wall0)
                if delay > 0:
                    self._stop.wait(delay)
                color = cv2.cvtColor(cv2.imread(str(self.dir / it["color"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                depth = cv2.imread(str(self.dir / it["depth"]), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
                stamp = time.time()
                pose = None
                if it.get("pose"):
                    from .geometry import Pose, quat_to_R
                    pose = Pose(stamp, np.array(it["pose"]["xyz"], float), quat_to_R(it["pose"]["quat"]))
                self._publish(Frame(color, depth, stamp, self.n_frames, self.K, pose))
            if not self.loop:
                self.state = "finished"
                return

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)


# console's realsense2_camera node on the drone: role 'realsense' in the platform namespace 'mavros'
# (/home/cpsl/console, sensors_admin.py: align_depth on; the profiles are the console's setting: 1280x720@30 colour on
# 2026-11-05, 640x480@15 colour and depth with point cloud and IMU on 2026-11-12)
ROS_COLOR_TOPIC = "/mavros/realsense/color/image_raw"
ROS_DEPTH_TOPIC = "/mavros/realsense/aligned_depth_to_color/image_raw"
ROS_INFO_TOPIC = "/mavros/realsense/color/camera_info"


def compressed_to_numpy(msg) -> np.ndarray:
    """sensor_msgs/CompressedImage from image_transport -> RGB uint8, or depth float32 metres.
    'compressed' = JPEG/PNG colour; 'compressedDepth' = a 12-byte ConfigHeader + a 16-bit PNG (millimetres)."""
    fmt = msg.format.lower()
    buf = np.frombuffer(msg.data, np.uint8)
    if "compresseddepth" in fmt:
        raw = bytes(msg.data[:64])
        k = raw.find(b"\x89PNG")
        if k < 0:
            raise ValueError(f"compressedDepth without a PNG payload ({msg.format!r})")
        d = cv2.imdecode(buf[k:], cv2.IMREAD_UNCHANGED)
        if d is None or d.dtype != np.uint16:
            raise ValueError(f"unsupported compressedDepth payload ({msg.format!r}): only 16UC1 (mm) is handled")
        return d.astype(np.float32) * 0.001
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)                 # BGR
    if img is None:
        raise ValueError(f"could not decode compressed image ({msg.format!r})")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def image_to_numpy(msg) -> np.ndarray:
    """sensor_msgs/Image -> RGB uint8 (HxWx3) or depth float32 metres (HxW)."""
    h, w, enc = msg.height, msg.width, msg.encoding.lower()
    buf = np.frombuffer(msg.data, np.uint8)
    if enc in ("rgb8", "bgr8"):
        img = buf.reshape(h, msg.step)[:, : w * 3].reshape(h, w, 3)
        return np.ascontiguousarray(img[..., ::-1]) if enc == "bgr8" else img.copy()
    if enc in ("16uc1", "mono16"):
        d = buf.view("<u2" if not msg.is_bigendian else ">u2").reshape(h, msg.step // 2)[:, :w]
        return d.astype(np.float32) * 0.001                  # realsense depth units: millimetres
    if enc == "32fc1":
        d = buf.view("<f4" if not msg.is_bigendian else ">f4").reshape(h, msg.step // 4)[:, :w]
        return np.nan_to_num(d.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    raise ValueError(f"unsupported image encoding {msg.encoding!r}")


OWN_CLOCK_S = 5.0      # a frame stamped this far from its arrival comes from a source with its own clock


class StampGuard:
    """The capture time of a ROS camera frame, on this computer's clock.

    realsense2_camera stamps a frame with the camera's hardware clock mapped onto the system clock (librealsense
    "global time"). From that stamp to the frame's arrival here takes a steady time: on the bench on 2026-11-12
    (compressed, via the drone console) colour 106 +- 1 ms, depth 101 +- 1 ms. When the system clock is stepped
    (NTP: outdoors the Jetson re-syncs whenever the router's or hotspot's internet comes back, 5 times in 22 min
    that day), the driver's mapping lags the step for a minute or two, so its stamps run ahead of or behind the
    clock that poses and LiDAR scans are stamped on (10:47-10:50 that day: up to 0.6 s in the future). That would
    put frames at the wrong pose. A stamp in the future is replaced by its arrival time minus the usual latency
    (the median latency of the stamps accepted in the last `window` frames; `nominal_s` until there are enough). A
    stamp more than `tol_s` older than usual is replaced only when the system clock was seen stepping recently
    (`clock_stepped`): otherwise the frame was just delivered late (this process busy, e.g. loading YOLO and Molmo2
    at start-up, measured 5 of the first 600 frames 0.17 s late) and the driver's stamp is the right one."""

    def __init__(self, nominal_s: float = 0.1, tol_s: float = 0.15, window: int = 900):
        self.nominal, self.tol = float(nominal_s), float(tol_s)
        self._lat: deque = deque(maxlen=int(window))
        self.accepted = self.replaced = self.late = 0
        self.offset_s = 0.0          # the last replaced stamp minus the time used instead (+ = the stamp was ahead)
        self.replacing = False       # the latest frame's stamp was replaced

    def typical_s(self) -> float:
        if len(self._lat) < 15:
            return self.nominal
        return min(0.3, max(0.02, statistics.median(self._lat)))

    def capture_time(self, stamp: float, arrival: float, clock_stepped: bool = False) -> float:
        typ = self.typical_s()
        lat = arrival - stamp
        if abs(lat) > OWN_CLOCK_S:
            # a camera on a clock of its own (Gazebo's simulated time): its stamps say nothing about the system clock
            self.replaced += 1
            self.replacing = True
            self.offset_s = stamp - (arrival - typ)
            return arrival - typ
        if lat >= -0.005 and abs(lat - typ) <= self.tol:
            self._lat.append(lat)
            self.accepted += 1
            self.replacing = False
            return stamp
        if lat > typ and not clock_stepped:              # delivered late, the stamp itself is fine
            self.late += 1
            self.replacing = False
            return stamp
        self.replaced += 1
        self.replacing = True
        corrected = arrival - typ
        self.offset_s = stamp - corrected
        return corrected

    def info(self) -> dict:
        return {"typical_latency_s": round(self.typical_s(), 3), "accepted": self.accepted, "late": self.late,
                "replaced": self.replaced, "replacing": self.replacing, "last_offset_s": round(self.offset_s, 3)}


class ClockWatch:
    """Notices steps of the system clock (NTP) by comparing it with the monotonic clock. Slewing (a few hundred
    ppm at most) stays far below `min_step_s` between two checks."""

    def __init__(self, min_step_s: float = 0.05):
        self.min_step = float(min_step_s)
        self._off = time.time() - time.monotonic()
        self.steps: list = []        # [time after the step, step in s], the last 20
        self._last_step = None       # monotonic time of the last step seen

    def check(self) -> float | None:
        off = time.time() - time.monotonic()
        step, self._off = off - self._off, off
        if abs(step) < self.min_step:
            return None
        self.steps.append([round(time.time(), 2), round(step, 3)])
        del self.steps[:-20]
        self._last_step = time.monotonic()
        return step

    def stepped_within(self, s: float) -> bool:
        return self._last_step is not None and time.monotonic() - self._last_step <= s


RESTART_HINT = ("restart the sensors on the drone console page (port 8080 of this Jetson: Stop sensors, then "
                "Start sensors)")


class RosCameraSource(FrameSource):
    """Colour + depth aligned to colour from a running realsense2_camera node, instead of opening the device.

    transport 'compressed' (default) subscribes to image_transport's JPEG colour (<colour>/compressed) and PNG
    depth (<depth>/compressedDepth): 5-20x smaller messages, which survive UDP between the console's container
    (UDP-only Fast DDS) and this process even with the kernel's default 208 KB socket buffers. 'raw' needs a large
    net.core.rmem_max (sudo bash sudo_setup.sh --udp-buffers) or most frames are lost in fragments.

    On the drone the console (docker, ROS 2 Jazzy) owns the RealSense and publishes it; only one program can
    open the camera, so agentic_nav reads those topics. Subscriber-only node with rosout and parameter services
    off: no data publishers (only rclpy's built-in /parameter_events channel, silent since no parameter changes). Colour and depth are paired by header stamp (the driver stamps both
    from the same frameset) and downscaled by `scale` (1280x720 -> 640x360 by default: the same map and YOLO
    cost as the 640x480 USB source). Stamps are the driver's capture time on the shared system clock, checked
    against arrival time (StampGuard).

    Health: when no frame is made for `stall_s` the state becomes "stalled", fps 0, and `error` says why, from what
    still arrives, the ROS graph and the process list (diagnose()). On 2026-11-12 outdoors the console's
    RealSense RGB USB stream stalled (kernel: realsense2_camera called USBDEVFS_CLEAR_HALT on endpoint 0x84, the
    RGB stream) and its colour publisher vanished for ~15 min: colour, aligned depth and camera_info all stopped.
    On the bench the same stall recovers within seconds (6.4 s blackout at 00:31). Stalls and recoveries are
    printed ("camera: ..."), so they land in logs/agentic-nav.log."""
    name = "ros"

    def __init__(self, color_topic=ROS_COLOR_TOPIC, depth_topic=ROS_DEPTH_TOPIC, info_topic=ROS_INFO_TOPIC,
                 width=640, transport="compressed", sync_tol_s=0.012, stall_s=2.0):
        super().__init__()
        if transport not in ("compressed", "raw"):
            raise ValueError(f"transport must be compressed or raw, not {transport!r}")
        self.transport = transport
        if transport == "compressed":
            color_topic, depth_topic = color_topic + "/compressed", depth_topic + "/compressedDepth"
        self.topics = (color_topic, depth_topic, info_topic)
        self.width, self.sync_tol, self.stall_s = int(width), float(sync_tol_s), float(stall_s)
        self._color, self._depth = {}, {}                  # stamp -> (msg, arrival), a few each
        self._info = None
        self._pair_lock = threading.Lock()
        self._stop = threading.Event()
        self.node = None
        self.counts = {"color": 0, "depth": 0, "paired": 0, "dropped": 0, "bad": 0}
        self.convert_ms = 0.0
        self.guard = StampGuard()
        self.clock = ClockWatch()
        self._seen = {"color": None, "depth": None, "info": None}   # monotonic arrival of the last message of each
        self._bad = None                     # (monotonic, error) of the last pair that could not be converted
        self._last_frame = None              # monotonic time of the last frame made
        self._stall_t0 = None                # monotonic start of the current stall (None: frames are flowing)
        self._next_diag = 0.0
        self._said, self._said_t = None, -1e9  # the last reason printed, and when
        self._stall_printed = False          # the current stall has been printed
        self.reason = None                   # why no frames are made (while starting or stalled)
        self.stalls, self.longest_stall_s = 0, 0.0

    def start(self, timeout=20.0, progress_s=5.0):
        """Subscribe and wait up to `timeout` s for the first frame, printing why it is missing every `progress_s`
        s. Raises RuntimeError with the diagnosis if none comes."""
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, CompressedImage, Image
        msg_type = CompressedImage if self.transport == "compressed" else Image
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("agentic_nav_camera", enable_rosout=False, start_parameter_services=False)
        c, d, i = self.topics
        self.node.create_subscription(msg_type, c, lambda m: self._on_image(m, "color"), qos_profile_sensor_data)
        self.node.create_subscription(msg_type, d, lambda m: self._on_image(m, "depth"), qos_profile_sensor_data)
        self.node.create_subscription(CameraInfo, i, self._on_info, qos_profile_sensor_data)
        self._exec = SingleThreadedExecutor()
        self._exec.add_node(self.node)
        self._thread = threading.Thread(target=self._spin, daemon=True, name="ros-camera")
        self._thread.start()
        self.state = "waiting for topics"
        t0 = time.monotonic()
        next_note = t0 + progress_s
        while self._latest is None and time.monotonic() - t0 < timeout:
            if time.monotonic() >= next_note:
                next_note += progress_s
                print(f"camera: waiting for frames ({time.monotonic() - t0:.0f} s of {timeout:.0f} s): "
                      f"{self.reason or 'starting'}", flush=True)
            time.sleep(0.05)
        if self._latest is None:
            reason = self.reason or self.diagnose()
            got = ", ".join(f"{k} {v}" for k, v in self.counts.items())
            self.stop()
            raise RuntimeError(f"no RGB-D frames from {c} + {d} within {timeout:.0f} s: {reason} (received {got}; "
                               f"camera_info {'yes' if self._info else 'no'})")
        return self

    def _spin(self):
        next_watch = 0.0
        while not self._stop.is_set():
            try:
                self._exec.spin_once(timeout_sec=0.1)
            except Exception as exc:
                if not self._stop.is_set():
                    self.error = repr(exc)
                    time.sleep(0.1)
            now = time.monotonic()
            if now >= next_watch and not self._stop.is_set():
                next_watch = now + 0.5
                try:
                    self._watch(now)
                except Exception as exc:                  # the watchdog must never stop the camera thread
                    self.error = f"camera watchdog: {exc!r}"

    def _watch(self, now: float):
        """Runs in the spin thread (the callbacks' thread) every 0.5 s: clock steps, stalls, the diagnosis."""
        step = self.clock.check()
        if step is not None:
            print(f"camera: the system clock was stepped by {step:+.3f} s (NTP?); frame stamps are checked against "
                  "arrival time", flush=True)
        if self._last_frame is not None and now - self._last_frame < self.stall_s:
            return
        if self._last_frame is not None and self._stall_t0 is None:     # frames just stopped
            self._stall_t0 = self._last_frame
            self.state, self.measured_fps = "stalled", 0.0
            self._next_diag = 0.0
        if now < self._next_diag:
            return
        self._next_diag = now + 2.5
        self.reason = self.diagnose(now)
        if self._stall_t0 is None:                                       # still starting: start() reports it
            return
        gap = now - self._stall_t0
        self.error = f"no frames for {gap:.0f} s: {self.reason}"
        if self.reason != self._said or now - self._said_t >= 30.0:      # a flapping stream: once per 30 s
            print(f"camera: {self.error}", flush=True)
            self._said, self._said_t, self._stall_printed = self.reason, now, True

    def _on_info(self, msg):
        self._seen["info"] = time.monotonic()
        if self._info is None:
            self._info = msg

    @staticmethod
    def _stamp(msg) -> float:
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def _on_image(self, msg, kind):
        arrival = time.time()
        self._seen[kind] = time.monotonic()
        self.counts[kind] += 1
        t = self._stamp(msg)
        with self._pair_lock:
            mine, other = (self._color, self._depth) if kind == "color" else (self._depth, self._color)
            match = min(other, key=lambda s: abs(s - t), default=None)
            if match is not None and abs(match - t) <= self.sync_tol:
                partner, partner_arrival = other.pop(match)
                for s in [s for s in other if s < match]:     # older unmatched ones will never pair now
                    other.pop(s)
                    self.counts["dropped"] += 1
                color, depth = (msg, partner) if kind == "color" else (partner, msg)
                arrival = max(arrival, partner_arrival)       # the frame is complete when its second half arrives
            else:
                mine[t] = (msg, arrival)
                while len(mine) > 4:
                    mine.pop(min(mine))
                    self.counts["dropped"] += 1
                return
        if self._info is None:
            return
        try:
            self._make_frame(color, depth, self.guard.capture_time(t, arrival, self.clock.stepped_within(300.0)))
        except Exception as exc:
            self.counts["bad"] += 1
            self._bad = (time.monotonic(), repr(exc))
            self.state, self.error = "error", repr(exc)

    def _make_frame(self, cmsg, dmsg, stamp):
        t0 = time.perf_counter()
        conv = compressed_to_numpy if self.transport == "compressed" else image_to_numpy
        rgb, depth = conv(cmsg), conv(dmsg)
        if depth.shape != rgb.shape[:2]:
            raise ValueError(f"depth {depth.shape} is not aligned to colour {rgb.shape[:2]} "
                             f"(subscribe to aligned_depth_to_color)")
        k = self._info.k
        h, w = rgb.shape[:2]
        s = min(1.0, self.width / w)                       # never upscale
        if s != 1.0:
            W, H = int(round(w * s)), int(round(h * s))
            rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
            depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST)    # never blend across edges
            sx, sy = W / w, H / h
        else:
            W, H, sx, sy = w, h, 1.0, 1.0
        # pixel centres: x' + 0.5 = (x + 0.5) * s
        K = {"fx": k[0] * sx, "fy": k[4] * sy, "cx": (k[2] + 0.5) * sx - 0.5, "cy": (k[5] + 0.5) * sy - 0.5,
             "width": W, "height": H}
        if self.K is None:
            self.K = K
        self.convert_ms = (time.perf_counter() - t0) * 1000
        self.counts["paired"] += 1
        now = time.monotonic()
        if self._stall_t0 is not None:                    # frames again after a stall
            dur = now - self._stall_t0
            self.stalls += 1
            self.longest_stall_s = max(self.longest_stall_s, dur)
            if self._stall_printed:
                print(f"camera: frames again after {dur:.1f} s without", flush=True)
            self._stall_t0, self._stall_printed = None, False
            self._fps_t, self._fps_n = time.time(), self.n_frames     # the next fps is measured from here
        self._last_frame = now
        self.state, self.error, self.reason = "ready", None, None
        self._publish(Frame(rgb, depth, stamp, self.n_frames, self.K))

    def diagnose(self, now: float | None = None) -> str:
        """Why no RGB-D frames are being made: from what still arrives, the ROS graph (publisher counts come from
        DDS discovery, which works between this Humble host and the console's Jazzy container even though the
        node names do not) and the process list. Cheap enough to call every few seconds."""
        now = time.monotonic() if now is None else now
        node = self.node
        if node is None:
            return "not subscribed"
        c, d, i = self.topics
        fresh = {k: t is not None and now - t < max(self.stall_s, 1.0) for k, t in self._seen.items()}

        def ago(kind):
            t = self._seen[kind]
            return "never received by this program" if t is None else f"last one {now - t:.0f} s ago"

        if self._bad is not None and now - self._bad[0] < 5.0:
            return f"frames arrive but cannot be converted: {self._bad[1]}"
        if fresh["color"] and fresh["depth"]:
            if self._info is None:
                return f"colour and depth arrive but no camera_info on {i} ({ago('info')})"
            return (f"colour and depth arrive but never pair: their stamps differ by more than "
                    f"{self.sync_tol * 1000:.0f} ms (is enable_sync on in the drone console's RealSense settings?)")
        pubs = {k: node.count_publishers(t) for k, t in zip(("color", "depth", "info"), self.topics)}
        if not any(pubs.values()):
            from agentic_nav.drone_console import console_processes
            running = console_processes().get("drivers", {}).get("RealSense", 0) > 0
            root = "/" + c.strip("/").split("/")[0] + "/"
            others = [t for t, _ in node.get_topic_names_and_types() if t.startswith(root) and t not in self.topics]
            graph = any(node.count_publishers(t) > 0 for t in others[:80])
            dom = os.environ.get("ROS_DOMAIN_ID", "0")
            if not graph:
                return (f"nothing under {root} has a publisher in this ROS graph (ROS_DOMAIN_ID={dom}"
                        f"{', ROS_LOCALHOST_ONLY=1' if os.environ.get('ROS_LOCALHOST_ONLY') == '1' else ''}): "
                        + ("a RealSense driver runs, so check that it uses this ROS_DOMAIN_ID" if running else
                           "is the drone console up, with its sensors started?"))
            if not running:
                return "no RealSense driver is running: start the sensors on the drone console page (port 8080)"
            return (f"the RealSense driver runs but publishes none of {c}, {d}, {i}: it lost the camera or its "
                    f"streams stopped; {RESTART_HINT}")
        if pubs["color"] == 0:
            return (f"the RealSense colour stream has stopped: no publisher on {c} (aligned depth "
                    f"{'still has one' if pubs['depth'] else 'has none either'}). The D435i's RGB USB stream stalls "
                    f"now and then; when it does not come back by itself, {RESTART_HINT}")
        if pubs["depth"] == 0:
            return (f"no publisher on {d} (colour has one): is align_depth on in the drone console's RealSense "
                    f"settings?")
        if not fresh["color"] and not fresh["depth"]:
            return (f"the RealSense topics have publishers but no frames arrive (colour {ago('color')}): its stream "
                    f"is stalled; {RESTART_HINT}")
        if not fresh["color"]:
            return f"aligned depth arrives but colour does not ({ago('color')}): the RGB stream is stalled; {RESTART_HINT}"
        return f"colour arrives but aligned depth does not ({ago('depth')}); {RESTART_HINT}"

    def info(self):
        d = super().info()
        d.update(topics=list(self.topics), counts=dict(self.counts), convert_ms=round(self.convert_ms, 1),
                 transport=self.transport, width=self.width, stalls=self.stalls,
                 longest_stall_s=round(self.longest_stall_s, 1),
                 stalled_s=None if self._stall_t0 is None else round(time.monotonic() - self._stall_t0, 1),
                 stamps=self.guard.info(), clock_steps=list(self.clock.steps))
        return d

    def stop(self):
        self._stop.set()
        if getattr(self, "_thread", None):
            self._thread.join(timeout=2)
        if self.node is not None:
            try:
                self._exec.shutdown()
                self.node.destroy_node()
            except Exception:
                pass
            self.node = None
