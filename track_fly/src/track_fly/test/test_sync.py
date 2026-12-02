import numpy as np
import pytest

from track_fly.depth import DepthConfig
from track_fly.detector import Detection, DetectionResult
from track_fly.sync import RgbdSynchronizer
from track_fly.types import Camera, RigidTransform

T = 1_000_000_000
CAMERA = Camera(8, 8, 4., 4., 4., 4.)
TF = RigidTransform((1., 2., 3.), (0., 0., 0., 1.))
DETECTION = Detection((0., 0., 8., 8.), .9, 'id')


def rgb():
    return np.full((8, 8, 3), 128, dtype=np.uint8)


def depth(z):
    return np.full((8, 8), z, dtype=np.uint16)


def fuse(sync, stamp=T, **kwargs):
    args = dict(now_ns=stamp+10, camera=CAMERA, optical_frame='optical', world_frame='map',
                world_from_camera=TF, transform_stamp_ns=stamp, calibration_validated=True,
                alignment_validated=True, config=DepthConfig(min_pixels=1))
    args.update(kwargs)
    return sync.fuse(DetectionResult(1, stamp, (DETECTION,)), **args)


def test_nearest_depth_is_snapshotted_and_consumed_once():
    sync = RgbdSynchronizer(max_sync_ns=20)
    image = rgb()
    nearer = depth(2000)
    sync.add_rgb(T, 'optical', image)
    sync.add_depth(T-5, 'optical', depth(4000), '16UC1')
    sync.add_depth(T+2, 'optical', nearer, '16UC1')
    image[:] = 0
    nearer[:] = 0
    measurement, = fuse(sync)
    assert measurement.position[2] == pytest.approx(5.)
    assert measurement.frame == 'map' and measurement.appearance
    with pytest.raises(ValueError, match='replayed'):
        fuse(sync)


def test_missing_depth_yields_bearing_only_and_previous_depth_cannot_be_reused():
    sync = RgbdSynchronizer(max_sync_ns=10)
    sync.add_rgb(T, 'optical', rgb())
    sync.add_depth(T, 'optical', depth(1000), '16UC1')
    assert fuse(sync)[0].position is not None
    sync.add_rgb(T+1, 'optical', rgb())
    assert fuse(sync, T+1)[0].position is None


def test_eviction_and_out_of_order_are_rejected():
    sync = RgbdSynchronizer(max_frames=1)
    sync.add_rgb(T, 'optical', rgb())
    sync.add_rgb(T+1, 'optical', rgb())
    with pytest.raises(LookupError):
        fuse(sync)
    with pytest.raises(ValueError, match='out-of-order'):
        sync.add_rgb(T, 'optical', rgb())
    sync.add_depth(T, 'optical', depth(1000), '16UC1')
    with pytest.raises(ValueError, match='out-of-order'):
        sync.add_depth(T, 'optical', depth(1000), '16UC1')


def test_frame_calibration_timestamp_and_failure_fail_closed():
    sync = RgbdSynchronizer()
    sync.add_rgb(T, 'optical', rgb())
    sync.add_depth(T, 'wrong', depth(1000), '16UC1')
    for changes in (dict(optical_frame='wrong'), dict(transform_stamp_ns=T+1),
                    dict(calibration_validated=False), dict(now_ns=T-1),
                    dict(now_ns=T+1_000_000_000)):
        with pytest.raises(ValueError):
            fuse(sync, **changes)
    with pytest.raises(ValueError, match='aligned depth frame'):
        fuse(sync)
    with pytest.raises(ValueError):
        sync.fuse(DetectionResult(1, T, (), 'backend failed'), now_ns=T, camera=CAMERA,
                  optical_frame='optical', world_frame='map', world_from_camera=TF,
                  transform_stamp_ns=T, calibration_validated=True, alignment_validated=True)


def test_empty_batch_reports_depth_pairing_and_rejects_wrong_dimensions():
    def run(sync):
        return sync.fuse_batch(DetectionResult(1, T, ()), now_ns=T+10, camera=CAMERA,
            optical_frame='optical', world_frame='map', world_from_camera=TF,
            transform_stamp_ns=T, calibration_validated=True, alignment_validated=True)
    sync = RgbdSynchronizer()
    sync.add_rgb(T, 'optical', rgb())
    result = run(sync)
    assert result.measurements == () and result.depth_stamp_ns is None
    sync = RgbdSynchronizer()
    sync.add_rgb(T, 'optical', rgb())
    sync.add_depth(T-1, 'optical', depth(1000), '16UC1')
    result = run(sync)
    assert result.measurements == () and result.depth_stamp_ns == T-1
    sync = RgbdSynchronizer()
    sync.add_rgb(T, 'optical', rgb())
    sync.add_depth(T, 'optical', np.zeros((4, 4), np.uint16), '16UC1')
    with pytest.raises(ValueError, match='depth dimensions'):
        run(sync)
