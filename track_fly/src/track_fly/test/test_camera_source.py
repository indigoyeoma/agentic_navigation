import json

import numpy as np
import pytest

from track_fly.camera_source import CameraFrame, RealSenseSource, ReplaySource, WebcamSource

cv2 = pytest.importorskip('cv2')


class FakeTime:
    def __init__(self, start=1000.):
        self.now = start
        self.slept = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def recording(tmp_path, stamps=(10., 10.2, 10.5), depth=True, width=64, height=48):
    (tmp_path/'color').mkdir()
    (tmp_path/'depth').mkdir()
    (tmp_path/'meta.json').write_text(json.dumps({'K': dict(
        fx=60., fy=61., cx=31.5, cy=23.5, width=width, height=height)}))
    lines = []
    for i, stamp in enumerate(stamps):
        bgr = np.zeros((height, width, 3), np.uint8)
        bgr[..., 0], bgr[..., 2] = 10+i, 200          # blue channel 10+i, red channel 200
        cv2.imwrite(str(tmp_path/f'color/{i}.png'), bgr)
        entry = {'stamp': stamp, 'color': f'color/{i}.png'}
        if depth:
            cv2.imwrite(str(tmp_path/f'depth/{i}.png'), np.full((height, width), 1500+i, np.uint16))
            entry['depth'] = f'depth/{i}.png'
        lines.append(json.dumps(entry))
    (tmp_path/'frames.jsonl').write_text('\n'.join(lines)+'\n')
    return tmp_path


def test_replay_returns_rgb_order_depth_and_recorded_intrinsics(tmp_path):
    fake = FakeTime()
    source = ReplaySource(recording(tmp_path), loop=False, clock=fake.clock, sleep=fake.sleep)
    frame = source.read()
    assert isinstance(frame, CameraFrame) and frame.calibrated and frame.stamp_source == 'replay'
    assert frame.rgb.shape == (48, 64, 3) and frame.rgb.dtype == np.uint8
    assert tuple(frame.rgb[0, 0]) == (200, 0, 10)          # stored BGR, returned RGB
    assert frame.depth_mm.dtype == np.uint16 and frame.depth_mm[0, 0] == 1500
    assert (frame.intrinsics.fx, frame.intrinsics.cy) == (60., 23.5)
    assert frame.stamp_s == 1000. and frame.sequence == 1


def test_replay_follows_recorded_spacing_and_stops_or_loops(tmp_path):
    fake = FakeTime()
    source = ReplaySource(recording(tmp_path), loop=False, clock=fake.clock, sleep=fake.sleep)
    stamps = [source.read().stamp_s for _ in range(3)]
    assert stamps == pytest.approx([1000., 1000.2, 1000.5])
    assert source.read() is None                           # finished, not looping
    looping = ReplaySource(tmp_path, loop=True, rate_scale=2., clock=fake.clock, sleep=fake.sleep)
    first = [looping.read().stamp_s for _ in range(4)]
    assert first[1]-first[0] == pytest.approx(.1)          # twice the recorded rate
    assert first[3] >= first[2]                            # wrapped around and kept going


def test_replay_waits_no_longer_than_the_timeout(tmp_path):
    fake = FakeTime()
    source = ReplaySource(recording(tmp_path, stamps=(1., 9.)), clock=fake.clock, sleep=fake.sleep)
    assert source.read() is not None
    assert source.read(timeout_s=.5) is None and fake.slept[-1] == .5
    assert source.read(timeout_s=10.) is not None


def test_replay_rejects_bad_recordings(tmp_path):
    with pytest.raises(ValueError):
        ReplaySource(recording(tmp_path, stamps=(2., 1.)))
    other = tmp_path/'rgb_only'
    other.mkdir()
    source = ReplaySource(recording(other, depth=False), clock=FakeTime().clock)
    assert source.read().depth_mm is None
    (other/'depth/0.png').write_bytes(cv2.imencode('.png', np.zeros((10, 10), np.uint16))[1].tobytes())
    lines = (other/'frames.jsonl').read_text().splitlines()
    (other/'frames.jsonl').write_text(json.dumps(dict(json.loads(lines[0]), depth='depth/0.png'))+'\n')
    with pytest.raises(ValueError):
        ReplaySource(other, clock=FakeTime().clock).read()   # depth size differs from colour


def test_missing_devices_return_none_and_record_the_error():
    webcam = WebcamSource(device='/dev/video-does-not-exist', retry_s=60.)
    assert webcam.read(timeout_s=0.) is None and 'cannot open' in webcam.last_error
    assert not webcam.intrinsics.fx <= 0
    with pytest.raises(ValueError):
        WebcamSource(hfov_deg=5.)
    with pytest.raises(ValueError):
        RealSenseSource(width=10)


def test_webcam_nominal_intrinsics_follow_the_field_of_view():
    camera = WebcamSource(width=640, height=480, hfov_deg=90.).intrinsics
    assert camera.fx == pytest.approx(320.) and camera.fy == camera.fx
    assert (camera.cx, camera.cy) == (320., 240.)
