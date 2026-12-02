"""Scene-only validation, not a following or collision-safety claim."""
import math
from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from scripts.gazebo_courses import configure_course, spacious_pillar_positions

WORLD = Path(__file__).resolve().parents[1] / 'gazebo/worlds/person_follow.sdf'


def test_requested_following_gap_sets_initial_body_position_without_changing_person_route():
    original = ET.parse(WORLD)
    configure_course(original, 'spacious')
    scene = ET.parse(WORLD)
    configure_course(scene, 'spacious', standoff_m=5.)
    world = scene.getroot().find('world')
    drone = tuple(map(float, world.find("include[name='track_fly_drone']/pose").text.split()))
    assert drone == pytest.approx((2., 3.6, 1.5, 0., 0., 0.))
    assert math.dist(drone[:2], (7., 3.6)) == pytest.approx(5.)
    assert ET.tostring(world.find("actor[@name='person']")) == ET.tostring(
        original.getroot().find("world/actor[@name='person']"))
    for distance in (float('nan'), .85, 8., True):
        with pytest.raises(ValueError, match='standoff'):
            configure_course(ET.parse(WORLD), 'spacious', standoff_m=distance)


def test_crossing_profile_is_unchanged_and_unknown_profile_fails():
    tree = ET.parse(WORLD)
    original = ET.tostring(tree.getroot())
    configure_course(tree, 'crossing')
    assert ET.tostring(tree.getroot()) == original
    with pytest.raises(ValueError, match='unknown'):
        configure_course(tree, 'unknown')
    assert ET.tostring(tree.getroot()) == original


def test_corridor_profile_preserves_pillars_and_has_bounded_closed_motion():
    tree = ET.parse(WORLD)
    world = tree.getroot().find('world')
    pillars_before = ET.tostring(world.find("model[@name='pillar_course']"))
    configure_course(tree, 'corridor')
    assert world.get('name') == 'track_fly_world'
    assert ET.tostring(world.find("model[@name='pillar_course']")) == pillars_before
    pillars = world.findall("model[@name='pillar_course']/link")
    assert len(pillars) == 25
    drone = world.find("include[name='track_fly_drone']/pose")
    assert tuple(map(float, drone.text.split())) == (0., 1., 1.5, 0., 0., 0.)
    trajectory = world.find("actor[@name='person']/script/trajectory")
    assert trajectory.get('tension') == '1'
    waypoints = trajectory.findall('waypoint')
    times = [float(w.find('time').text) for w in waypoints]
    poses = [tuple(map(float, w.find('pose').text.split())) for w in waypoints]
    assert times == [0., 4., 64., 74., 134., 144.]
    assert [p[0] for p in poses] == [3.4, 3.4, 12.4, 12.4, 3.4, 3.4]
    assert all(p[1:5] == (1., 1., 0., 0.) for p in poses)
    assert poses[0] == poses[-1]
    assert poses[2][-1] == 0. and math.isclose(poses[3][-1], math.pi)
    assert math.isclose(poses[4][-1], math.pi) and poses[5][-1] == 0.
    assert max(1.5*math.dist(a[:2], b[:2])/(tb-ta)
               for a, b, ta, tb in zip(poses, poses[1:], times, times[1:])) == pytest.approx(.225)
    # Centerline stays at least 1 m from all pillar axes; after the 0.22 m
    # cylinder and 0.55 m vehicle radius the ideal horizontal margin is .23 m.
    assert min(abs(float(p.find('pose').text.split()[1])-1.) for p in pillars) == 1.
    assert 1. - .22 - .55 == pytest.approx(.23)


def test_spacious_profile_geometry_and_clockwise_spiral_clearance():
    tree = ET.parse(WORLD)
    world = tree.getroot().find('world')
    template = world.find("model[@name='pillar_course']/link")
    expected_collision = deepcopy(template.find('collision'))
    expected_collision.find('geometry/cylinder/length').text = '5.0'
    expected_visual = deepcopy(template.find('visual'))
    expected_visual.find('geometry/cylinder/length').text = '5.0'
    configure_course(tree, 'spacious')

    assert world.get('name') == 'track_fly_world'
    pillars = world.findall("model[@name='pillar_course']/link")
    assert len(pillars) == 25
    assert len({p.get('name') for p in pillars}) == 25
    assert all(ET.tostring(p.find('collision')) == ET.tostring(expected_collision) for p in pillars)
    assert all(ET.tostring(p.find('visual')) == ET.tostring(expected_visual) for p in pillars)
    positions = [tuple(map(float, p.find('pose').text.split())) for p in pillars]
    assert [(p[0], p[1]) for p in positions] == list(spacious_pillar_positions())
    # Reproducible irregular placement: the loose row/column structure remains,
    # but adjacent gaps vary and individual pillars no longer share grid axes.
    assert len({p[0] for p in positions}) > 5
    assert len({p[1] for p in positions}) > 5
    assert all(positions[5*c+r][1] < positions[5*c+r+1][1]
               for c in range(5) for r in range(4))
    assert all(positions[5*c+r][0] < positions[5*(c+1)+r][0]
               for c in range(4) for r in range(5))
    gaps = [math.dist(a[:2], b[:2]) for i, a in enumerate(positions) for b in positions[i+1:]]
    assert min(gaps) >= 3.
    neighbor_gaps = [math.dist(positions[5*c+r][:2], positions[5*c+r+1][:2])
                     for c in range(5) for r in range(4)]
    assert max(neighbor_gaps)-min(neighbor_gaps) > 2.
    repeated = ET.parse(WORLD)
    configure_course(repeated, 'spacious')
    assert ET.tostring(repeated.getroot()) == ET.tostring(tree.getroot())
    assert all(p[2:] == (2.5, 0., 0., 0.) for p in positions)
    cylinder = pillars[0].find('collision/geometry/cylinder')
    assert float(cylinder.find('radius').text) == .22
    assert float(cylinder.find('length').text) == 5.
    for kind in ('collision', 'visual'):
        size = world.find(f"model[@name='ground']/link/{kind}/geometry/plane/size")
        assert tuple(map(float, size.text.split())) == (50., 36.)
    drone_pose = tuple(map(float, world.find("include[name='track_fly_drone']/pose").text.split()))
    assert drone_pose == pytest.approx((4.6, 3.6, 1.5, 0., 0., 0.))
    camera = tuple(map(float, world.find("model[@name='overview_camera']/pose").text.split()))
    assert camera == pytest.approx((10., -25., 18., 0., .624, math.pi/2))

    trajectory = world.find("actor[@name='person']/script/trajectory")
    assert trajectory.get('tension') == '1'
    waypoints = trajectory.findall('waypoint')
    times = [float(w.find('time').text) for w in waypoints]
    poses = [tuple(map(float, w.find('pose').text.split())) for w in waypoints]
    assert times[:2] == [0., 4.]
    assert all(b > a for a, b in zip(times, times[1:]))
    assert times[-2] == pytest.approx(128.2564102564)
    assert times[-1]-times[-2] == 3600.
    assert times[-1] > 600.+40.  # maximum runner duration plus startup budget
    assert all(p[2:5] == (1., 0., 0.) for p in poses)
    assert poses[0][:2] == (7., 3.6)
    assert poses[-1][:2] == (9.4, 0.)
    assert poses[-1] == poses[-2]  # final hold in the central corridor
    assert world.findtext("actor[@name='person']/script/loop") == 'true'
    assert max(1.5*math.dist(a[:2], b[:2])/(tb-ta)
               for a, b, ta, tb in zip(poses, poses[1:], times, times[1:])) == pytest.approx(.702)
    # Both start in the left interior, with the drone 2.4 m directly behind
    # the person's first walking direction, rather than beside the person.
    assert min(p[0] for p in positions) < drone_pose[0] < poses[0][0]
    assert all(min(q[0] for q in positions) < p[0] < max(q[0] for q in positions) and
               min(q[1] for q in positions) < p[1] < max(q[1] for q in positions) for p in poses)
    assert math.dist(drone_pose[:2], poses[0][:2]) == pytest.approx(2.4)
    assert drone_pose[1] == poses[0][1]
    assert math.cos(drone_pose[-1]) == pytest.approx(1.)
    assert math.sin(drone_pose[-1]) == pytest.approx(0.)

    moving_legs = [(a, b) for a, b in zip(poses, poses[1:]) if a[:2] != b[:2]]
    assert len(moving_legs) == 8
    vectors = [(b[0]-a[0], b[1]-a[1]) for a, b in moving_legs]
    assert all((dx == 0) != (dy == 0) for dx, dy in vectors)
    turns = [a[0]*b[1]-a[1]*b[0] for a, b in zip(vectors, vectors[1:])]
    assert all(turn < 0 for turn in turns)  # clockwise from the inside-left start

    def segment_distance(point, a, b):
        dx, dy = b[0]-a[0], b[1]-a[1]
        fraction = max(0., min(1., ((point[0]-a[0])*dx+(point[1]-a[1])*dy)/(dx*dx+dy*dy)))
        return math.hypot(point[0]-a[0]-fraction*dx, point[1]-a[1]-fraction*dy)

    clearance = min(segment_distance(p, a, b) for p in positions for a, b in moving_legs)
    assert clearance >= 1.15-1e-9
    assert clearance-.22-.55 >= .38-1e-9
