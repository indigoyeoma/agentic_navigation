"""Camera frame sources: RealSense D435i, a recorded RGB-D directory, or a USB webcam.

No ROS here. Every source returns ``CameraFrame`` objects with the same
contract: an RGB uint8 image, an optional depth image in millimetres already
aligned to the colour pixels, the pinhole intrinsics of the colour stream and
a host-clock capture time. ``calibrated`` says whether the intrinsics came
from the device (RealSense, recording) or from a nominal field of view
(webcam); range estimates from an uncalibrated source are for display only.

Sources never raise from ``read`` because a camera dropped off the bus: they
return ``None`` and reconnect on a later call, so the caller's loop survives a
USB glitch in flight.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import numpy as np

from .types import Camera


@dataclass(frozen=True)
class CameraFrame:
    stamp_s: float                 # host clock (UNIX epoch seconds) at exposure, best estimate
    rgb: np.ndarray                # H x W x 3 uint8, RGB order
    depth_mm: object               # H x W uint16 aligned to rgb, 0 = no measurement; or None
    intrinsics: Camera
    calibrated: bool
    sequence: int
    stamp_source: str              # 'device', 'arrival' or 'replay'


def _check(rgb, depth_mm, intrinsics):
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or
            rgb.shape[2] != 3 or rgb.shape[:2] != (intrinsics.height, intrinsics.width)):
        raise ValueError('colour frame does not match the declared intrinsics')
    if depth_mm is not None and (not isinstance(depth_mm, np.ndarray) or
                                 depth_mm.dtype != np.uint16 or depth_mm.shape != rgb.shape[:2]):
        raise ValueError('depth frame must be uint16 millimetres aligned to the colour frame')


class ReplaySource:
    """Recorded RGB-D frames played back at their recorded pace.

    Layout: ``meta.json`` with ``K = {fx, fy, cx, cy, width, height}`` and
    ``frames.jsonl`` with one ``{"stamp", "color", "depth"}`` object per line,
    paths relative to the directory; colour as 8-bit PNG/JPEG, depth as 16-bit
    PNG in millimetres. Capture times are re-based to the current clock, so
    downstream freshness checks see a live stream.
    """
    def __init__(self, directory, *, loop=True, rate_scale=1., clock=time.time, sleep=time.sleep):
        import cv2
        self._cv2 = cv2
        self.directory = Path(directory)
        meta = json.loads((self.directory/'meta.json').read_text())
        k = meta['K']
        self.intrinsics = Camera(int(k['width']), int(k['height']), float(k['fx']), float(k['fy']),
                                 float(k['cx']), float(k['cy']))
        self.frames = [json.loads(line) for line in
                       (self.directory/'frames.jsonl').read_text().splitlines() if line.strip()]
        if (not self.frames or type(rate_scale) not in (int, float) or not .05 <= rate_scale <= 20 or
                any(b['stamp'] <= a['stamp'] for a, b in zip(self.frames, self.frames[1:]))):
            raise ValueError('recording needs increasing stamps and a rate scale within 0.05..20')
        self.loop, self.rate_scale = loop, float(rate_scale)
        self._clock, self._sleep = clock, sleep
        self._index = self._sequence = 0
        self._origin = None            # (clock time, recorded stamp) of the current pass

    def read(self, timeout_s=1.):
        if self._index >= len(self.frames):
            if not self.loop:
                return None
            self._index, self._origin = 0, None
        entry = self.frames[self._index]
        now = self._clock()
        if self._origin is None:
            self._origin = (now, entry['stamp'])
        due = self._origin[0] + (entry['stamp']-self._origin[1])/self.rate_scale
        if due > now:
            if due-now > timeout_s:
                self._sleep(timeout_s)
                return None
            self._sleep(due-now)
        bgr = self._cv2.imread(str(self.directory/entry['color']), self._cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"unreadable colour frame {entry['color']}")
        depth = None
        if entry.get('depth'):
            depth = self._cv2.imread(str(self.directory/entry['depth']), self._cv2.IMREAD_UNCHANGED)
            if depth is None:
                raise ValueError(f"unreadable depth frame {entry['depth']}")
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        _check(rgb, depth, self.intrinsics)
        self._index += 1
        self._sequence += 1
        return CameraFrame(max(due, now), rgb, depth, self.intrinsics, True, self._sequence, 'replay')

    def close(self):
        pass


class RealSenseSource:
    """Intel RealSense colour stream with depth aligned to colour (D435i).

    The pipeline is opened lazily and re-opened after a failure, at most once
    per ``retry_s``. Capture time uses the device's host-synchronised global
    timestamp when the driver provides it, otherwise the arrival time.
    """
    def __init__(self, *, width=640, height=480, fps=30, depth=True, serial='', retry_s=2.,
                 clock=time.time):
        if (type(width) is not int or type(height) is not int or type(fps) is not int or
                not 160 <= width <= 1920 or not 120 <= height <= 1080 or not 6 <= fps <= 90):
            raise ValueError('unsupported RealSense stream profile')
        self.width, self.height, self.fps = width, height, fps
        self.depth, self.serial, self.retry_s = bool(depth), str(serial), float(retry_s)
        self._clock = clock
        self._pipeline = self._align = self.intrinsics = self._context = None
        self._next_try = 0.
        self._sequence = 0
        self.restarts = 0
        self.last_error = None
        self.device = None

    def _open(self):
        import pyrealsense2 as rs
        self._rs = rs
        if self._context is None:
            self._context = rs.context()
        # pipeline.start() blocks for seconds (holding the interpreter lock)
        # when nothing is plugged in; ask the context first, which is instant.
        serials = [d.get_info(rs.camera_info.serial_number) for d in self._context.query_devices()]
        if not serials or (self.serial and self.serial not in serials):
            raise RuntimeError('no RealSense device connected' if not serials else
                               f'RealSense {self.serial} not connected (found {serials})')
        config = rs.config()
        if self.serial:
            config.enable_device(self.serial)
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.rgb8, self.fps)
        if self.depth:
            config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        pipeline = rs.pipeline(self._context)
        profile = pipeline.start(config)
        try:
            device = profile.get_device()
            self.device = {'name': device.get_info(rs.camera_info.name),
                           'serial': device.get_info(rs.camera_info.serial_number),
                           'firmware': device.get_info(rs.camera_info.firmware_version)}
            for sensor in device.query_sensors():
                if sensor.supports(rs.option.global_time_enabled):
                    sensor.set_option(rs.option.global_time_enabled, 1)
            k = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            self.intrinsics = Camera(int(k.width), int(k.height), float(k.fx), float(k.fy),
                                     float(k.ppx), float(k.ppy))
            self._depth_scale_mm = 1.
            if self.depth:
                self._depth_scale_mm = device.first_depth_sensor().get_depth_scale()*1000.
                self._align = rs.align(rs.stream.color)
        except Exception:
            pipeline.stop()
            raise
        self._pipeline = pipeline

    def read(self, timeout_s=1.):
        now = self._clock()
        if self._pipeline is None:
            if now < self._next_try:
                time.sleep(min(timeout_s, self._next_try-now))
                return None
            self._next_try = now + self.retry_s
            try:
                self._open()
            except Exception as exc:                     # no device, busy, USB error
                self.last_error = f'{type(exc).__name__}: {exc}'
                if 'power state' in str(exc) or 'busy' in str(exc).lower():
                    self.last_error += ' (the camera is open in another program, e.g. a running realsense2_camera node)'
                return None
        try:
            frames = self._pipeline.wait_for_frames(int(max(.05, timeout_s)*1000))
            if self._align is not None:
                frames = self._align.process(frames)
            color = frames.get_color_frame()
            if not color:
                return None
            rgb = np.ascontiguousarray(np.asanyarray(color.get_data()))
            depth_mm = None
            if self.depth:
                depth = frames.get_depth_frame()
                if depth:
                    raw = np.asanyarray(depth.get_data())
                    depth_mm = (raw if abs(self._depth_scale_mm-1.) < 1e-6 else
                                np.clip(raw*self._depth_scale_mm, 0, 65535).astype(np.uint16))
                    depth_mm = np.ascontiguousarray(depth_mm)
            arrival = self._clock()
            domain = str(color.get_frame_timestamp_domain()).split('.')[-1]
            device_s = color.get_timestamp()/1000.
            # Trust the device stamp only when it is in the host clock and plausible.
            if domain in ('global_time', 'system_time') and -.02 <= arrival-device_s <= .5:
                stamp, source = device_s, 'device'
            else:
                stamp, source = arrival, 'arrival'
            _check(rgb, depth_mm, self.intrinsics)
        except Exception as exc:                         # camera fell off the bus
            self.last_error = f'{type(exc).__name__}: {exc}'
            self.close()
            self.restarts += 1
            return None
        self._sequence += 1
        return CameraFrame(stamp, rgb, depth_mm, self.intrinsics, True, self._sequence, source)

    def close(self):
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:
                pass
        self._pipeline = self._align = None


class WebcamSource:
    """Plain USB camera: RGB only, nominal intrinsics from a horizontal field of view.

    For bench demonstrations of detection and tracking. ``calibrated`` is
    False: metric range derived from these frames is not trustworthy.
    """
    def __init__(self, *, device='/dev/video0', width=640, height=480, fps=30, hfov_deg=78.,
                 retry_s=2., clock=time.time):
        if (not isinstance(device, (str, int)) or type(width) is not int or type(height) is not int or
                type(hfov_deg) not in (int, float) or not 20 <= hfov_deg <= 150):
            raise ValueError('invalid webcam configuration')
        self.device, self.width, self.height, self.fps = device, width, height, fps
        fx = (width/2)/math.tan(math.radians(hfov_deg)/2)
        self.intrinsics = Camera(width, height, fx, fx, width/2, height/2)
        self.retry_s, self._clock = float(retry_s), clock
        self._capture = None
        self._next_try = 0.
        self._sequence = 0
        self.restarts = 0
        self.last_error = None

    def read(self, timeout_s=1.):
        import cv2
        now = self._clock()
        if self._capture is None:
            if now < self._next_try:
                time.sleep(min(timeout_s, self._next_try-now))
                return None
            self._next_try = now + self.retry_s
            capture = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            capture.set(cv2.CAP_PROP_FPS, self.fps)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not capture.isOpened():
                capture.release()
                self.last_error = f'cannot open {self.device}'
                return None
            self._capture = capture
        ok, bgr = self._capture.read()
        arrival = self._clock()
        if not ok or bgr is None:
            self.last_error = 'webcam read failed'
            self.close()
            self.restarts += 1
            return None
        if bgr.shape[:2] != (self.height, self.width):
            bgr = cv2.resize(bgr, (self.width, self.height), interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        self._sequence += 1
        return CameraFrame(arrival, rgb, None, self.intrinsics, False, self._sequence, 'arrival')

    def close(self):
        if self._capture is not None:
            self._capture.release()
        self._capture = None
