"""LiDAR helpers for people: the range inside a detection box, and person-sized shapes.

Synthetic world-frame clouds with known truth: a person (half cylinder facing
the sensor), the ground, a wall behind, an object in front, pillars, poles.
"""
import math

import numpy as np
import pytest

from track_fly.lidar_person import LidarPersonConfig, find_person_shapes
from track_fly.lidar_ranging import LidarRangingConfig, box_range, project_cloud
from test_partial_views import CAMERA, pose, scene

def person_points(xy, sensor_xy=(0., 0.), *, count=160, radius=.25, height=1.75, seed=3):
    rng = np.random.default_rng(seed)
    toward = math.atan2(sensor_xy[1]-xy[1], sensor_xy[0]-xy[0])
    angle = toward + rng.uniform(-math.pi/2, math.pi/2, count)
    z = rng.uniform(.05, height, count)
    return np.stack([xy[0]+radius*np.cos(angle), xy[1]+radius*np.sin(angle), z], axis=1)


def ground(extent=12., step=.25):
    g = np.arange(-extent, extent, step)
    x, y = np.meshgrid(g, g)
    return np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], axis=1)


def wall(x, y_range=(-4., 4.), z_range=(0., 3.), step=.1):
    y, z = np.meshgrid(np.arange(*y_range, step), np.arange(*z_range, step))
    return np.stack([np.full(y.size, x), y.ravel(), z.ravel()], axis=1)


def cylinder(xy, radius, z_top, count=400, seed=5):
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, 2*math.pi, count)
    return np.stack([xy[0]+radius*np.cos(angle), xy[1]+radius*np.sin(angle),
                     rng.uniform(.05, z_top, count)], axis=1)


def seen_up_to(points, sensor, max_elevation_deg):
    """The points a sensor with that upper field-of-view edge returns."""
    distance = np.hypot(points[:, 0]-sensor[0], points[:, 1]-sensor[1])
    return points[points[:, 2] <= sensor[2]+distance*math.tan(math.radians(max_elevation_deg))]


# ---- range inside a detection box ---------------------------------------------------------------
def ranged(points, camera_pose, box, **kwargs):
    projected = project_cloud(points, CAMERA, camera_pose)
    return box_range(projected, box, CAMERA, camera_pose, ground_z_m=0., **kwargs)


def test_projection_puts_a_point_on_the_optical_axis_at_the_principal_point():
    camera = pose(1.7, 0.)
    projected = project_cloud(np.array([[5., 0., 1.7], [-5., 0., 1.7], [5., 30., 1.7]]), CAMERA, camera)
    assert len(projected) == 1                                   # behind and out of view are dropped
    assert projected.u[0] == pytest.approx(CAMERA.cx) and projected.v[0] == pytest.approx(CAMERA.cy)
    assert projected.horizontal_m[0] == pytest.approx(5.)


def test_the_person_is_ranged_in_front_of_the_wall_behind_them():
    camera = pose(1.7, 0.)
    box, _ = scene(camera, (5., 0.))
    cloud = np.vstack([person_points((5., 0.)), wall(9.), ground()])
    result, status = ranged(cloud, camera, box)
    assert status == 'lidar_range'
    assert result.range_m == pytest.approx(5., abs=.15) and result.std_m < .2 and result.points > 20


def test_a_partly_visible_person_is_ranged_too():
    camera = pose(1.7, 0.)
    box, _ = scene(camera, (3., 0.))                             # legs below the image
    assert box[3] == 480.
    result, status = ranged(np.vstack([person_points((3., 0.)), wall(9.), ground()]), camera, box)
    assert status == 'lidar_range' and result.range_m == pytest.approx(3., abs=.15)


def test_something_in_front_of_the_legs_is_not_taken_for_the_person():
    camera = pose(1.7, 0.)
    box, _ = scene(camera, (5., 0.))
    bonnet = wall(3., y_range=(-.6, .6), z_range=(0., .8), step=.05)
    result, status = ranged(np.vstack([bonnet, person_points((5., 0.)), wall(9.), ground()]), camera, box)
    assert status == 'lidar_range' and result.range_m == pytest.approx(5., abs=.2)


def test_background_alone_does_not_make_a_person_sized_box():
    camera = pose(1.7, 0.)
    box, _ = scene(camera, (5., 0.))
    result, status = ranged(np.vstack([wall(9.), ground()]), camera, box)
    assert result is None and status == 'lidar_surface_makes_the_box_the_wrong_height'
    result, status = ranged(np.zeros((0, 3)), camera, box)
    assert result is None and status == 'no_lidar_points'
    sparse = person_points((5., 0.), count=4)
    assert ranged(sparse, camera, box)[1] == 'too_few_lidar_points_in_box'


def test_time_offset_widens_the_uncertainty():
    camera = pose(1.7, 0.)
    box, _ = scene(camera, (5., 0.))
    cloud = np.vstack([person_points((5., 0.)), ground()])
    now, _ = ranged(cloud, camera, box)
    late, _ = ranged(cloud, camera, box, time_offset_s=.2)
    assert late.std_m > now.std_m+.1
    with pytest.raises(ValueError):
        LidarRangingConfig(min_points=1)


# ---- person-sized shapes ------------------------------------------------------------------------
SENSOR = (0., 0., 1.8)
UPRIGHT = LidarPersonConfig(max_elevation_rad=math.radians(52.))


def test_a_person_is_found_near_the_prediction():
    cloud = np.vstack([person_points((5., 1.)), ground()])
    shapes = find_person_shapes(cloud, center_xy=(5., 1.), radius_m=2., sensor_origin=SENSOR, config=UPRIGHT)
    assert len(shapes) == 1
    shape = shapes[0]
    assert (shape.x, shape.y) == pytest.approx((5., 1.), abs=.2)
    assert shape.top_m == pytest.approx(1.75, abs=.1) and .2 <= shape.width_m <= 1.1


def test_pillars_walls_and_poles_are_not_people():
    clutter = np.vstack([cylinder((5., -2.), .22, 4.), wall(9.), cylinder((4., 2.), .03, 1.6), ground()])
    shapes = find_person_shapes(clutter, center_xy=(5., 0.), radius_m=6., sensor_origin=SENSOR, config=UPRIGHT)
    assert shapes == []
    # A tall pillar whose top is out of the sensor's view (seen up to 2.17 m at 3 m) looks
    # person-high: not trusted either, because the sensor could not have seen above it.
    inverted = LidarPersonConfig()                               # MID-360 upside down: sees up to +7 deg
    clipped = np.vstack([seen_up_to(cylinder((3., 0.), .22, 4.), SENSOR, 7.), ground()])
    assert find_person_shapes(clipped, center_xy=(3., 0.), radius_m=2., sensor_origin=SENSOR,
                              config=inverted) == []
    # Within about 1.6 m the sensor cannot see 0.25 m above a 1.75 m head, so a person there
    # cannot be told from a pillar either; at 2 m it can.
    near = np.vstack([seen_up_to(person_points((1.2, 0.)), SENSOR, 7.), ground()])
    assert find_person_shapes(near, center_xy=(1.2, 0.), radius_m=1., sensor_origin=SENSOR, config=inverted) == []
    farther = np.vstack([seen_up_to(person_points((2., 0.)), SENSOR, 7.), ground()])
    assert len(find_person_shapes(farther, center_xy=(2., 0.), radius_m=1., sensor_origin=SENSOR,
                                  config=inverted)) == 1
    # The same geometry far enough away that the sensor sees above it is a person-sized shape.
    assert len(find_person_shapes(np.vstack([person_points((6., 0.)), ground()]), center_xy=(6., 0.),
                                  radius_m=2., sensor_origin=SENSOR, config=inverted)) == 1


def test_two_people_are_two_shapes_nearest_first():
    cloud = np.vstack([person_points((6., 0.)), person_points((4.5, 1.5)), ground()])
    shapes = find_person_shapes(cloud, center_xy=(4.5, 1.2), radius_m=4., sensor_origin=SENSOR, config=UPRIGHT)
    assert len(shapes) == 2 and (shapes[0].x, shapes[0].y) == pytest.approx((4.5, 1.5), abs=.25)


def test_shapes_outside_the_search_radius_are_ignored_and_inputs_are_checked():
    cloud = np.vstack([person_points((9., 0.)), ground()])
    assert find_person_shapes(cloud, center_xy=(3., 0.), radius_m=2., sensor_origin=SENSOR, config=UPRIGHT) == []
    with pytest.raises(ValueError):
        find_person_shapes(cloud, center_xy=(3., math.nan), radius_m=2., sensor_origin=SENSOR)
    with pytest.raises(ValueError):
        find_person_shapes(cloud[:, :2], center_xy=(3., 0.), radius_m=2., sensor_origin=SENSOR)
    with pytest.raises(ValueError):
        LidarPersonConfig(min_width_m=2., max_width_m=1.)


def test_a_lidar_that_only_sees_low_still_ranges_the_legs():
    """MID-360 upside down near the ground (console recording test_1): legs only."""
    camera = pose(1.7, 0.)
    box, _ = scene(camera, (4., 0.))
    legs = person_points((4., 0.))
    legs = legs[legs[:, 2] < .6]
    result, status = ranged(np.vstack([legs, ground()]), camera, box)
    assert status == 'lidar_range' and result.range_m == pytest.approx(4., abs=.2)
    # With the upper body seen as background, a low surface alone is still refused.
    bonnet = wall(3., y_range=(-.6, .6), z_range=(0., .8), step=.05)
    result, status = ranged(np.vstack([bonnet, wall(9.), ground()]), camera, box)
    assert result is None
