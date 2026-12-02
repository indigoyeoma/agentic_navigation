"""Conservative aligned RGB-D person measurements in a calibrated world frame.

Depth and RGB must already be rectified and registered; the caller must obtain
world_from_camera at the observation time and attest to both calibrations.
Ambiguous depth returns a bearing-only measurement (position=None).
"""
from dataclasses import dataclass
import math
import numpy as np

from .types import Camera, PersonMeasurement, RigidTransform, finite_vector, valid_ns


@dataclass(frozen=True)
class DepthConfig:
    min_depth_m: float = 0.25
    max_depth_m: float = 12.0
    max_sync_ns: int = 50_000_000
    max_age_ns: int = 250_000_000
    min_pixels: int = 12
    min_valid_fraction: float = 0.1
    layer_gap_m: float = 0.35
    ambiguity_ratio: float = 0.5
    variance_m2: float = 0.04

    def __post_init__(self):
        vals = (self.min_depth_m, self.max_depth_m, self.min_valid_fraction,
                self.layer_gap_m, self.ambiguity_ratio, self.variance_m2)
        if (not all(type(v) in (int, float) and math.isfinite(v) for v in vals)
                or not 0 < self.min_depth_m < self.max_depth_m
                or not 0 < self.min_valid_fraction <= 1 or self.layer_gap_m <= 0
                or not 0 < self.ambiguity_ratio <= 1 or self.variance_m2 <= 0
                or type(self.min_pixels) is not int or self.min_pixels < 1
                or type(self.max_sync_ns) is not int or self.max_sync_ns < 0
                or type(self.max_age_ns) is not int or self.max_age_ns < 0):
            raise ValueError('invalid depth configuration')


def _rotate(v, q):
    # q v q^-1; q is validated as unit quaternion in RigidTransform.
    xyz = np.asarray(q[:3], dtype=float)
    v = np.asarray(v, dtype=float)
    t = 2 * np.cross(xyz, v)
    return v + q[3] * t + np.cross(xyz, t)


def fuse_depth(depth, box, camera, world_from_camera, *, stamp_ns,
               depth_stamp_ns, now_ns, transform_stamp_ns, encoding='16UC1',
               frame='world', image=None, confidence=1.0, detector_id='',
               calibration_validated=False, alignment_validated=False,
               config=DepthConfig()):
    """Project a single registered depth layer, rejecting competing layers.

    box is (x1,y1,x2,y2) in RGB pixels. The central half of the box is
    sampled to reduce edge/background contamination. Variance is a fixed
    conservative tuning parameter, not a sensor-calibrated covariance.
    """
    if not isinstance(camera, Camera) or not isinstance(world_from_camera, RigidTransform):
        raise ValueError('camera and calibrated transform required')
    if calibration_validated is not True or alignment_validated is not True:
        raise ValueError('camera calibration and depth alignment must be verified')
    if not all(valid_ns(v) for v in (stamp_ns, depth_stamp_ns, now_ns, transform_stamp_ns)):
        raise ValueError('invalid timestamp')
    if (abs(stamp_ns-depth_stamp_ns) > config.max_sync_ns or
            stamp_ns != transform_stamp_ns or
            now_ns < max(stamp_ns, depth_stamp_ns, transform_stamp_ns) or
            now_ns - stamp_ns > config.max_age_ns):
        raise ValueError('stale or unsynchronized observation or transform')
    if not finite_vector(box, 4) or not (0 <= box[0] < box[2] <= camera.width and
                                         0 <= box[1] < box[3] <= camera.height):
        raise ValueError('box outside calibrated image')
    if not isinstance(depth, np.ndarray) or depth.shape != (camera.height, camera.width):
        raise ValueError('depth dimensions differ from camera')
    if (encoding == '16UC1' and depth.dtype != np.uint16 or
            encoding == '32FC1' and depth.dtype != np.float32 or
            encoding not in ('16UC1', '32FC1')):
        raise ValueError('unsupported depth encoding or dtype')
    appearance = ()
    if image is not None:
        if not isinstance(image, np.ndarray) or image.shape != (camera.height, camera.width, 3) or image.dtype != np.uint8:
            raise ValueError('expected registered uint8 RGB image')
        x1, y1, x2, y2 = (int(math.floor(box[0])), int(math.floor(box[1])),
                           int(math.ceil(box[2])), int(math.ceil(box[3])))
        crop = image[y1:y2, x1:x2]
        # RGB marginal histograms; compatible only across consistent lighting.
        h = np.concatenate([np.histogram(crop[..., i], bins=8, range=(0, 256))[0] for i in range(3)]).astype(float)
        appearance = tuple((h / h.sum()).tolist())
    x1 = max(0, int(math.floor(box[0] + (box[2]-box[0])*0.25)))
    x2 = min(camera.width, int(math.ceil(box[2] - (box[2]-box[0])*0.25)))
    y1 = max(0, int(math.floor(box[1] + (box[3]-box[1])*0.25)))
    y2 = min(camera.height, int(math.ceil(box[3] - (box[3]-box[1])*0.25)))
    patch = depth[y1:y2, x1:x2].astype(float)
    if encoding == '16UC1':
        patch *= 0.001
    valid = np.isfinite(patch) & (patch >= config.min_depth_m) & (patch <= config.max_depth_m)
    yy, xx = np.nonzero(valid)
    values = patch[valid]
    position = None
    if len(values) >= max(config.min_pixels, math.ceil(patch.size * config.min_valid_fraction)):
        order = np.argsort(values)
        layers = np.split(order, np.flatnonzero(np.diff(values[order]) > config.layer_gap_m) + 1)
        layers.sort(key=len, reverse=True)
        if ((len(layers) == 1 or len(layers[1]) < len(layers[0]) * config.ambiguity_ratio)
                and all(values[layer].min() >= values[layers[0]].min() for layer in layers[1:])):
            chosen = layers[0]
            z = float(np.median(values[chosen]))
            u = float(np.median(xx[chosen] + x1))
            v = float(np.median(yy[chosen] + y1))
            camera_point = ((u-camera.cx)*z/camera.fx, (v-camera.cy)*z/camera.fy, z)
            position = tuple(float(v) for v in _rotate(camera_point, world_from_camera.rotation) + world_from_camera.translation)
    # The centre of the detector box defines a calibrated camera ray.  The
    # source transform is evaluated at stamp_ns, so both ray and point use the
    # same world frame and time.  A ray alone does not determine range.
    u, v = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    ray = np.asarray(((u-camera.cx)/camera.fx, (v-camera.cy)/camera.fy, 1.), dtype=float)
    ray /= np.linalg.norm(ray)
    world_ray = _rotate(ray, world_from_camera.rotation)
    world_ray /= np.linalg.norm(world_ray)
    return PersonMeasurement(stamp_ns, frame, position, (config.variance_m2,)*3,
                             appearance, confidence, tuple(box), detector_id,
                             world_from_camera.translation, tuple(map(float, world_ray)))
