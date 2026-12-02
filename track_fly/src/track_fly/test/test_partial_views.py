"""People seen only in part: range cues, full covariance and body-part appearance.

Synthetic pinhole geometry with known truth: a painted person (red upper body,
blue legs, 1.75 m tall, 0.5 m wide) is projected into a D435i-like camera.
"""
from dataclasses import replace
import math

import numpy as np
import pytest

from track_fly.belief import appearance_distance
from track_fly.monocular import (PART_DESCRIPTOR_LENGTH, LidarRange, MonocularConfig, monocular_measurement,
                                 part_appearance)
from track_fly.mounts import camera_mount
from track_fly.types import Camera, PersonMeasurement, RigidTransform

CAMERA = Camera(640, 480, 603.8, 603.2, 320., 240.)
LEGACY = MonocularConfig(allow_top_crop=True)
PARTIAL = MonocularConfig(allow_top_crop=True, partial_view_ranging=True, appearance_parts=True)
RED, BLUE, GREEN, GRAY = (200, 40, 40), (40, 40, 200), (40, 190, 60), (120, 120, 120)


def pose(height, pitch_deg=0., yaw_deg=0., xy=(0., 0.)):
    mount = camera_mount({'frame': 'cam', 'translation_m': [0., 0., 0.], 'pitch_down_deg': pitch_deg,
                          'yaw_deg': yaw_deg})
    return RigidTransform((xy[0], xy[1], height), mount.base_from_sensor.rotation)


def project(world_from_camera, point):
    q = world_from_camera.rotation
    x, y, z, w = q
    rotation = np.array(((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)),
                         (2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)),
                         (2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y))))
    local = rotation.T @ (np.asarray(point, dtype=float)-np.asarray(world_from_camera.translation))
    return CAMERA.cx+CAMERA.fx*local[0]/local[2], CAMERA.cy+CAMERA.fy*local[1]/local[2]


def scene(world_from_camera, person_xy, *, height=1.75, width=.5, waist=.9, shirt=RED, legs=BLUE,
          visible_bottom=0.):
    """(box clipped to the image, RGB image) of a person standing at person_xy."""
    origin = np.asarray(world_from_camera.translation)
    away = np.array((person_xy[0]-origin[0], person_xy[1]-origin[1]))
    away /= np.linalg.norm(away)
    side = np.array((-away[1], away[0]))*width/2
    corners = [project(world_from_camera, (person_xy[0]+s*side[0], person_xy[1]+s*side[1], z))
               for s in (-1, 1) for z in (visible_bottom, height)]
    us, vs = [float(c[0]) for c in corners], [float(c[1]) for c in corners]
    box = (max(0., min(us)), max(0., min(vs)), min(640., max(us)), min(480., max(vs)))
    image = np.full((480, 640, 3), GRAY, np.uint8)
    v_waist = project(world_from_camera, (person_xy[0], person_xy[1], waist))[1]
    left, right = int(math.floor(box[0])), int(math.ceil(box[2]))
    top, bottom = int(math.floor(box[1])), int(math.ceil(box[3]))
    split = int(round(min(max(v_waist, top), bottom)))
    image[top:split, left:right] = shirt
    image[split:bottom, left:right] = legs
    return box, image


def measure(world_from_camera, box, image, config=PARTIAL, **changes):
    args = dict(stamp_ns=10**9, now_ns=1_100_000_000, transform_stamp_ns=10**9, image=image, confidence=.9,
                frame='world', calibration_validated=True, flat_ground_assumed=True, config=config)
    args.update(changes)
    return monocular_measurement(box, CAMERA, world_from_camera, **args)


def horizontal_range(result, world_from_camera):
    p, o = result.measurement.position, world_from_camera.translation
    return math.hypot(p[0]-o[0], p[1]-o[1])


def covariance(result):
    return np.asarray(result.measurement.position_covariance).reshape(3, 3)


def test_full_view_keeps_the_original_feet_ray_and_adds_its_covariance():
    camera = pose(1.7, 16.)
    box, image = scene(camera, (5., .4))
    legacy, partial = measure(camera, box, image, LEGACY), measure(camera, box, image)
    assert legacy.geometry_status == partial.geometry_status == 'flat_ground_foot_ray'
    assert partial.measurement.position == legacy.measurement.position
    assert partial.measurement.position_variance == legacy.measurement.position_variance
    assert legacy.measurement.position_covariance is None and legacy.measurement.range_source == 'feet'
    assert partial.measurement.range_source == 'feet'
    c = covariance(partial)
    assert np.allclose(c, c.T) and np.all(np.diag(c) <= np.asarray(partial.measurement.position_variance)+1e-12)
    assert horizontal_range(partial, camera) == pytest.approx(5.016, abs=.15)


def test_feet_below_the_image_from_above_head_height_uses_head_and_width():
    camera = pose(3., 0.)
    box, image = scene(camera, (4., 0.))
    assert box[3] == 480.                                      # feet out of the image
    assert measure(camera, box, image, LEGACY).measurement.position is None
    result = measure(camera, box, image)
    assert result.geometry_status == 'partial_view_head_size'
    assert result.measurement.range_source == 'head+size'
    assert horizontal_range(result, camera) == pytest.approx(4., rel=.1)
    PersonMeasurement(**{**result.measurement.__dict__})       # the contract accepts it


def test_feet_below_the_image_at_head_height_falls_back_to_the_width_alone():
    camera = pose(1.7, 0.)
    box, image = scene(camera, (3., 0.))
    assert box[3] == 480.
    result = measure(camera, box, image)
    assert result.geometry_status == 'partial_view_size' and result.measurement.range_source == 'size'
    assert horizontal_range(result, camera) == pytest.approx(3., rel=.1)
    c = covariance(result)
    # Uncertain along the viewing ray (x here), certain across it (y).
    assert c[0, 0] > 25*c[1, 1]
    assert math.sqrt(c[0, 0]) == pytest.approx(.3*3., rel=.15)


def test_feet_too_close_to_the_horizon_use_the_apparent_height():
    camera = pose(.6, 0.)
    box, image = scene(camera, (9., 0.))
    assert measure(camera, box, image, LEGACY).geometry_status == 'near_horizon_or_invalid_floor_intersection'
    result = measure(camera, box, image)
    assert result.geometry_status == 'partial_view_height_size'
    assert horizontal_range(result, camera) == pytest.approx(9., rel=.1)


def test_lidar_range_wins_and_fuses_with_agreeing_feet():
    camera = pose(1.7, 16.)
    box, image = scene(camera, (5., 0.))
    agreeing = measure(camera, box, image, lidar_range=LidarRange(5.05, .1, 40))
    assert agreeing.geometry_status == 'lidar_and_foot_ray' and agreeing.measurement.range_source == 'lidar+feet'
    disagreeing = measure(camera, box, image, lidar_range=LidarRange(7., .1, 40))
    assert disagreeing.geometry_status == 'lidar_range' and disagreeing.measurement.range_source == 'lidar'
    assert horizontal_range(disagreeing, camera) == pytest.approx(7.)
    # The LiDAR also ranges a box the image cues cannot range at all (cut on both sides).
    narrow = (0., 100., 640., 480.)
    assert measure(camera, narrow, image).measurement.position is None
    assert measure(camera, narrow, image, lidar_range=LidarRange(2., .1, 40)).geometry_status == 'lidar_range'
    # Even the legacy configuration uses a LiDAR range when it is given one.
    assert measure(camera, box, image, LEGACY, lidar_range=LidarRange(6., .1, 9)).measurement.range_source == 'lidar'
    with pytest.raises(ValueError):
        measure(camera, box, image, lidar_range=(5., .1))


def test_a_box_whose_bottom_is_not_the_feet_is_not_ranged():
    """Legs hidden behind something: the box ends at the waist, inside the image."""
    camera = pose(1.7, 16.)
    box, image = scene(camera, (5., 0.), visible_bottom=1.)
    assert box[3] < 470.
    legacy = measure(camera, box, image, LEGACY)
    assert legacy.measurement.position is None or horizontal_range(legacy, camera) > 9.
    result = measure(camera, box, image)
    assert result.measurement.position is None
    assert result.geometry_status == 'inconsistent_range_cues'
    assert sum(v*v for v in result.measurement.bearing_direction) == pytest.approx(1.)


def test_body_part_descriptor_survives_losing_the_legs():
    camera = pose(1.7, 0.)
    full_box, full_image = scene(pose(1.7, 16.), (5., 0.))
    whole = measure(pose(1.7, 16.), full_box, full_image)
    cut_box, cut_image = scene(camera, (3., 0.))
    cut = measure(camera, cut_box, cut_image)
    assert len(whole.measurement.appearance) == len(cut.measurement.appearance) == PART_DESCRIPTOR_LENGTH
    assert sum(cut.measurement.appearance[24:]) == 0.          # no legs seen
    same = appearance_distance(whole.measurement.appearance, cut.measurement.appearance)
    assert same is not None and same < .1
    # The whole-box histogram of the same two views changes much more.
    legacy = appearance_distance(measure(pose(1.7, 16.), full_box, full_image, LEGACY).measurement.appearance,
                                 measure(camera, cut_box, cut_image, LEGACY).measurement.appearance)
    assert legacy > 3*same
    other_box, other_image = scene(camera, (3., 0.), shirt=GREEN)
    other = measure(camera, other_box, other_image)
    assert appearance_distance(whole.measurement.appearance, other.measurement.appearance) > .5


def test_part_appearance_needs_a_visible_head_or_feet():
    image = np.full((480, 640, 3), GRAY, np.uint8)
    assert part_appearance(image, (100., 0., 200., 480.), top_clipped=True, bottom_clipped=True,
                           full_height_px=600.) == ()
    values = part_appearance(image, (100., 50., 200., 480.), top_clipped=False, bottom_clipped=True,
                             full_height_px=600.)
    assert len(values) == PART_DESCRIPTOR_LENGTH and sum(values) == pytest.approx(1.)
    assert sum(values[:24]) == pytest.approx(1.) and sum(values[24:]) == 0.


def test_new_configuration_values_are_validated():
    for changes in ({'partial_view_ranging': 1}, {'appearance_parts': 'yes'}, {'person_height_m': .5},
                    {'person_width_std_m': 0.}, {'cue_consistency_sigma': .5}, {'max_relative_range_std': 0.},
                    {'side_clip_lateral_std_m': -.1}, {'min_head_ray_slope': 0.}):
        with pytest.raises(ValueError):
            replace(PARTIAL, **changes)
    with pytest.raises(ValueError):
        LidarRange(float('nan'), .1)
    with pytest.raises(ValueError):
        LidarRange(5., 0.)
