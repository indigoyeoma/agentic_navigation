"""Bounded ROS-independent RGB/depth/detection association and fusion.

Source stamps and `now_ns` must use the same clock. Calibration and alignment
attestations, exact observation-time TF and correct frame names remain the
caller's responsibility. No sensor driver or ROS transport is implemented here.
"""
from collections import deque
from dataclasses import dataclass
import threading

import numpy as np

from .depth import DepthConfig, fuse_depth
from .detector import Detection, DetectionResult
from .types import Camera, RigidTransform, valid_frame, valid_ns


@dataclass(frozen=True)
class FusedBatch:
    measurements: tuple
    # Source stamp of the paired depth message, or None if none matched.
    # Presence does not establish valid ranges, calibration, or sensor health.
    depth_stamp_ns: int | None


class RgbdSynchronizer:
    """Keep bounded snapshots and fuse each RGB detection batch at most once.

    Streams must each be in source-time order. Nearest available depth within
    the configured time slop is consumed once. Without a match, return a
    bearing-only observation. Delayed results for an evicted RGB frame fail
    closed. This associates already aligned data; it does not align images.
    """
    def __init__(self, max_frames=4, max_sync_ns=50_000_000):
        if (type(max_frames) is not int or not 1 <= max_frames <= 64 or
                type(max_sync_ns) is not int or not 0 <= max_sync_ns <= 1_000_000_000):
            raise ValueError('invalid synchronization bounds')
        self.max_frames, self.max_sync_ns = max_frames, max_sync_ns
        self._rgb, self._depth = deque(), deque()
        self._rgb_stamp = self._depth_stamp = self._processed_stamp = 0
        self._lock = threading.Lock()

    @staticmethod
    def _stamp_frame(stamp_ns, frame):
        if not valid_ns(stamp_ns) or not valid_frame(frame):
            raise ValueError('invalid timestamp or optical frame')

    def add_rgb(self, stamp_ns, frame, rgb):
        self._stamp_frame(stamp_ns, frame)
        if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or
                rgb.shape[2] != 3 or not 0 < rgb.shape[0] <= 8192 or not 0 < rgb.shape[1] <= 8192):
            raise ValueError('expected uint8 RGB image')
        with self._lock:
            if stamp_ns <= self._rgb_stamp:
                raise ValueError('replayed or out-of-order RGB frame')
            self._rgb.append((stamp_ns, frame, np.array(rgb, copy=True, order='C')))
            self._rgb_stamp = stamp_ns
            if len(self._rgb) > self.max_frames:
                self._rgb.popleft()

    def add_depth(self, stamp_ns, frame, depth, encoding):
        self._stamp_frame(stamp_ns, frame)
        if (not isinstance(depth, np.ndarray) or depth.ndim != 2 or
                not 0 < depth.shape[0] <= 8192 or not 0 < depth.shape[1] <= 8192 or
                encoding not in ('16UC1', '32FC1') or
                (encoding == '16UC1' and depth.dtype != np.uint16) or
                (encoding == '32FC1' and depth.dtype != np.float32)):
            raise ValueError('expected supported single-channel depth image')
        with self._lock:
            if stamp_ns <= self._depth_stamp:
                raise ValueError('replayed or out-of-order depth frame')
            self._depth.append((stamp_ns, frame, np.array(depth, copy=True, order='C'), encoding))
            self._depth_stamp = stamp_ns
            if len(self._depth) > self.max_frames:
                self._depth.popleft()

    def fuse(self, result, **kwargs):
        """Return measurements; use fuse_batch when pairing provenance is needed."""
        return self.fuse_batch(result, **kwargs).measurements

    def fuse_batch(self, result, *, now_ns, camera, optical_frame, world_frame,
             world_from_camera, transform_stamp_ns, calibration_validated,
             alignment_validated, config=DepthConfig()):
        if (not isinstance(result, DetectionResult) or result.error is not None or
                not valid_ns(result.stamp_ns) or type(result.sequence) is not int or result.sequence <= 0 or
                not isinstance(result.detections, tuple) or len(result.detections) > 256 or
                any(not isinstance(d, Detection) for d in result.detections) or
                not isinstance(camera, Camera) or not isinstance(world_from_camera, RigidTransform) or
                not valid_frame(optical_frame) or not valid_frame(world_frame) or
                not isinstance(config, DepthConfig) or not valid_ns(now_ns) or
                calibration_validated is not True or alignment_validated is not True or
                result.stamp_ns != transform_stamp_ns or
                not 0 <= now_ns-result.stamp_ns <= config.max_age_ns):
            raise ValueError('invalid detector result, calibration, transform or time')
        with self._lock:
            stamp = result.stamp_ns
            if stamp <= self._processed_stamp:
                raise ValueError('replayed or out-of-order detection result')
            rgb_entry = next((entry for entry in self._rgb if entry[0] == stamp), None)
            if rgb_entry is None:
                raise LookupError('matching RGB frame missing or evicted')
            _, rgb_frame, rgb = rgb_entry
            if rgb_frame != optical_frame or rgb.shape != (camera.height, camera.width, 3):
                raise ValueError('RGB frame or dimensions disagree with calibration')
            candidates = [entry for entry in self._depth if abs(entry[0]-stamp) <= min(self.max_sync_ns, config.max_sync_ns)
                          and entry[0] <= now_ns]
            selected = min(candidates, key=lambda entry: (abs(entry[0]-stamp), entry[0])) if candidates else None
            if selected is None:
                # Invalid depth values yield position=None; they are never a
                # fabricated distance. Fusion still extracts appearance.
                depth = (np.zeros((camera.height, camera.width), dtype=np.uint16)
                         if result.detections else None)
                depth_stamp, encoding = stamp, '16UC1'
            else:
                depth_stamp, depth_frame, depth, encoding = selected
                if depth_frame != optical_frame:
                    raise ValueError('aligned depth frame disagrees with RGB optical frame')
                if depth.shape != (camera.height, camera.width):
                    raise ValueError('depth dimensions differ from camera')
            measurements = tuple(fuse_depth(depth, detection.box, camera, world_from_camera,
                stamp_ns=stamp, depth_stamp_ns=depth_stamp, now_ns=now_ns,
                transform_stamp_ns=transform_stamp_ns, encoding=encoding, frame=world_frame,
                image=rgb, confidence=detection.confidence, detector_id=detection.detector_id,
                calibration_validated=calibration_validated, alignment_validated=alignment_validated,
                config=config) for detection in result.detections)
            self._processed_stamp = stamp
            self._rgb = deque(entry for entry in self._rgb if entry[0] > stamp)
            self._depth = deque(entry for entry in self._depth if entry is not selected and
                                entry[0] >= stamp - self.max_sync_ns)
            return FusedBatch(measurements, depth_stamp if selected is not None else None)
