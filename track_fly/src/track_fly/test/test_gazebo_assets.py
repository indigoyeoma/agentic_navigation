"""Static asset contracts; these checks do not run Gazebo or validate flight."""
import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest


ROOT = Path(__file__).resolve().parents[3]
GAZEBO = ROOT / 'gazebo'


def test_world_uses_pinned_local_animated_human_and_moving_trajectory():
    mesh = GAZEBO / 'models/track_fly_person/meshes/walk.dae'
    assert hashlib.sha256(mesh.read_bytes()).hexdigest() == '49af0df3a319d1cb8ca2cebf02dbd00f625e5d5bec820bc5e109925b18b65c6e'
    assert 'Creative Commons Attribution 4.0' in (mesh.parents[1] / 'README.md').read_text()
    world = ET.parse(GAZEBO / 'worlds/person_follow.sdf').getroot().find('world')
    assert world.attrib['name'] == 'track_fly_world'
    assert world.find('include/uri').text == 'model://track_fly_drone'
    actor = world.find("actor[@name='person']")
    assert actor.find('skin/filename').text == 'model://track_fly_person/meshes/walk.dae'
    assert actor.find('animation/filename').text == actor.find('skin/filename').text
    waypoints = actor.findall('script/trajectory/waypoint')
    assert len(waypoints) >= 3
    assert len({tuple(w.find('pose').text.split()[:3]) for w in waypoints}) >= 2
    assert actor.find('script/trajectory').attrib['tension'] == '1'


def test_pillar_course_is_physical_dense_and_waypoints_have_clearance():
    world = ET.parse(GAZEBO / 'worlds/person_follow.sdf').getroot().find('world')
    course = world.find("model[@name='pillar_course']")
    assert course.find('static').text == 'true'
    pillars = course.findall('link')
    assert len(pillars) == 25
    centers = []
    for link in pillars:
        pose = tuple(float(v) for v in link.find('pose').text.split())
        collision = link.find('collision/geometry/cylinder')
        visual = link.find('visual/geometry/cylinder')
        assert float(collision.find('radius').text) == float(visual.find('radius').text) == .22
        assert float(collision.find('length').text) == float(visual.find('length').text) == 2.6
        assert pose[2] == 1.3
        centers.append(pose[:2])
    assert set(x for x, _ in centers) == {3., 5., 7., 9., 11.}
    assert set(y for _, y in centers) == {-4., -2., 0., 2., 4.}
    actor = world.find("actor[@name='person']")
    points = [tuple(float(v) for v in w.find('pose').text.split()[:2])
              for w in actor.findall('script/trajectory/waypoint')]
    def distance_to_segment(point, a, b):
        delta = (b[0]-a[0], b[1]-a[1])
        length = delta[0]**2 + delta[1]**2
        t = 0. if length == 0 else max(0., min(1., ((point[0]-a[0])*delta[0] + (point[1]-a[1])*delta[1])/length))
        return math.dist(point, (a[0]+t*delta[0], a[1]+t*delta[1]))
    # These are path-center distances, not actor mesh or trajectory physics tests.
    assert min(distance_to_segment(p, a, b) for p in centers for a, b in zip(points, points[1:])) >= 1.-1e-9
    assert points[0] == points[-1] == (3.4, 1.)
    times = [float(w.find('time').text) for w in actor.findall('script/trajectory/waypoint')]
    assert times[:3] == [0., 4., 8.] and times[-1] == 236.
    assert all(t2 > t1 for t1, t2 in zip(times, times[1:]))
    # With tension 1 the position spline has zero endpoint tangents. Its
    # peak speed is 1.5 times the segment mean, not merely mean distance/time.
    peak_speeds = [1.5*math.dist(a, b)/(tb-ta)
                   for a, b, ta, tb in zip(points, points[1:], times, times[1:])]
    assert max(peak_speeds) <= .25
    assert math.isclose(max(peak_speeds), .225, abs_tol=1e-12)
    # Initial actor bounding approximation is in the RGB-D sensor's view and
    # line of sight is not blocked by the pillars; real mesh/render may vary.
    camera_xy = (.22, 0.)
    assert all(distance_to_segment(p, camera_xy, points[0]) > .22 for p in centers)
    horizontal_fov = 1.211
    vertical_fov = 2 * math.atan(math.tan(horizontal_fov/2) * 480/640)
    forward = points[0][0] - camera_xy[0]
    pitch = math.radians(16.)
    for lateral in (.7, 1.3):
        for height in (0.,1.9):
            up = height-1.5
            camera_forward = math.cos(pitch)*forward-math.sin(pitch)*up
            assert abs(math.atan2(lateral, camera_forward)) < horizontal_fov/2
    for height in (0., 1.9):
        up = height-1.5
        camera_forward = math.cos(pitch)*forward-math.sin(pitch)*up
        camera_up = math.sin(pitch)*forward+math.cos(pitch)*up
        assert abs(math.atan2(camera_up, camera_forward)) < vertical_fov/2


def test_overview_camera_is_fixed_and_sees_pillar_grid():
    world = ET.parse(GAZEBO / 'worlds/person_follow.sdf').getroot().find('world')
    model = world.find("model[@name='overview_camera']")
    assert model.find('static').text == 'true'
    camera = model.find("link/sensor[@name='overview']")
    assert camera.attrib['type'] == 'camera'
    assert camera.find('topic').text == '/track_fly/overview/image'
    assert camera.find('camera/image/width').text == '960'
    assert camera.find('camera/image/height').text == '540'
    assert float(camera.find('update_rate').text) == 10.
    px, py, pz, _, pitch, yaw = (float(v) for v in model.find('pose').text.split())
    hfov = float(camera.find('camera/horizontal_fov').text)
    vfov = 2*math.atan(math.tan(hfov/2)*540/960)
    # Camera's +X forward convention, checked against all grid corner tops/bases.
    for x in (3., 11.):
        for y in (-4., 4.):
            for z in (0., 2.6):
                dx, dy, dz = x-px, y-py, z-pz
                forward = math.cos(yaw)*dx + math.sin(yaw)*dy
                right = -math.sin(yaw)*dx + math.cos(yaw)*dy
                cam_x = math.cos(pitch)*forward - math.sin(pitch)*dz
                cam_z = math.sin(pitch)*forward + math.cos(pitch)*dz
                assert cam_x > 0
                assert abs(math.atan2(right, cam_x)) < hfov/2
                assert abs(math.atan2(cam_z, cam_x)) < vfov/2


def test_drone_sensor_and_simulated_control_contracts():
    model = ET.parse(GAZEBO / 'models/track_fly_drone/model.sdf').getroot().find('model')
    body = model.find("link[@name='base_link']")
    assert body.find('gravity').text == 'false'
    camera = body.find("sensor[@name='rgbd']")
    assert camera.attrib['type'] == 'rgbd_camera'
    pose = list(map(float,camera.findtext('pose').split()))
    assert pose[:4] == [.22,0.,0.,0.] and pose[-1] == 0.
    assert math.isclose(pose[4],math.radians(16.),abs_tol=1e-15)
    assert camera.find('topic').text == '/track_fly/rgbd'
    assert camera.find('camera/optical_frame_id').text == 'camera_color_optical_frame'
    lidar = body.find("sensor[@name='lidar']")
    assert lidar.attrib['type'] == 'gpu_lidar' and lidar.find('topic').text == '/track_fly/lidar'
    assert float(lidar.find('lidar/range/min').text) == .1      # the MID-360's blind zone
    angles = lidar.find('lidar/scan/horizontal')
    assert int(angles.find('samples').text) == 360
    assert math.isclose(float(angles.find('max_angle').text)-float(angles.find('min_angle').text), 2*math.pi)
    vertical = lidar.find('lidar/scan/vertical')
    layers = int(vertical.find('samples').text)
    assert layers == 56 and 360 * layers == 20160                # a MID-360 scan is about 20,000 points
    # The MID-360's own view; mounted upside down it is -52..+7 degrees.
    assert float(vertical.find('min_angle').text) == pytest.approx(math.radians(-7.), abs=1e-4)
    assert float(vertical.find('max_angle').text) == pytest.approx(math.radians(52.), abs=1e-4)
    assert float(lidar.find('lidar/range/max').text) == 40.
    plugins = {p.attrib['name']: p for p in model.findall('plugin')}
    assert plugins['gz::sim::systems::VelocityControl'].find('topic').text == '/track_fly/drone/cmd_vel'
    odometry = plugins['gz::sim::systems::OdometryPublisher']
    assert odometry.find('odom_topic').text == '/track_fly/ground_truth/odometry'
    assert odometry.find('odom_frame').text == 'track_fly_world'
    assert odometry.find('robot_base_frame').text == 'base_link'


def test_collision_envelope_covers_body_arms_and_rotor_discs():
    model = ET.parse(GAZEBO / 'models/track_fly_drone/model.sdf').getroot().find('model')
    body = model.find("link[@name='base_link']")
    collisions = body.findall('collision')
    assert len(collisions) == 1 and collisions[0].attrib['name'] == 'swept_envelope'
    cylinder = collisions[0].find('geometry/cylinder')
    radius = float(cylinder.find('radius').text)
    half_height = float(cylinder.find('length').text) / 2
    assert radius == .55 and half_height == .08
    # Body corner and arm corners are inside the fixed cylinder for any yaw.
    for name in ('body_visual', 'arm_diagonal_a', 'arm_diagonal_b'):
        visual = body.find(f"visual[@name='{name}']")
        length, width, height = map(float, visual.find('geometry/box/size').text.split())
        assert math.hypot(length / 2, width / 2) <= radius
        assert height / 2 <= half_height
    for index in range(4):
        rotor = body.find(f"visual[@name='rotor_{index}']")
        x, y, z, _, _, _ = map(float, rotor.find('pose').text.split())
        disc = rotor.find('geometry/cylinder')
        assert math.hypot(x, y) + float(disc.find('radius').text) <= radius
        assert abs(z) + float(disc.find('length').text) / 2 <= half_height


def test_lidar_visibility_mask_excludes_only_rig_visuals():
    model = ET.parse(GAZEBO / 'models/track_fly_drone/model.sdf').getroot().find('model')
    body = model.find("link[@name='base_link']")
    mask = int(body.find("sensor[@name='lidar']/lidar/visibility_mask").text, 0)
    assert mask == 0x01
    visuals = body.findall('visual')
    assert len(visuals) == 7
    assert all(int(visual.find('visibility_flags').text, 0) == 0x02 for visual in visuals)
    assert all(not (mask & int(visual.find('visibility_flags').text, 0)) for visual in visuals)
    # The standard sensor defaults retain all bits: neither RGB-D nor overview
    # receives a narrowing mask. World pillar visuals retain all default bits.
    assert body.find("sensor[@name='rgbd']/camera/visibility_mask") is None
    world = ET.parse(GAZEBO / 'worlds/person_follow.sdf').getroot().find('world')
    assert world.find("model[@name='overview_camera']/link/sensor/camera/visibility_mask") is None
    assert all(v.find('visibility_flags') is None
               for v in world.findall("model[@name='pillar_course']/link/visual"))


def test_evasion_course_keeps_its_clearances_and_is_never_a_follower_input():
    import sys
    sys.path.insert(0, str(ROOT/'scripts'))
    from gazebo_courses import (EVASION_MIN_PILLAR_CLEARANCE_M, _segment_distance, configure_course,
                                evasion_route, spacious_pillar_positions)
    route, pillars = evasion_route(), spacious_pillar_positions()
    assert min(_segment_distance(p, a, b) for a, b in zip(route, route[1:]) for p in pillars) >= \
        EVASION_MIN_PILLAR_CLEARANCE_M
    tree = ET.parse(GAZEBO/'worlds/person_follow.sdf')
    configure_course(tree, 'evasion', standoff_m=5.)
    world = tree.getroot().find('world')
    assert world.find("include[name='track_fly_drone']/pose").text.startswith('2 3.6 1.5')
    poses = [tuple(float(v) for v in w.find('pose').text.split()[:2])
             for w in world.findall("actor[@name='person']/script/trajectory/waypoint")]
    times = [float(w.find('time').text) for w in world.findall("actor[@name='person']/script/trajectory/waypoint")]
    assert poses[0] == (7., 3.6) and poses[-1] == (14., 3.4) and all(b >= a for a, b in zip(times, times[1:]))
    assert 50. < times[-2] < 70. and len(world.findall("model[@name='pillar_course']/link")) == 25
    # The course module only edits scene assets; Track Fly code never imports it.
    for path in (ROOT/'src/track_fly/track_fly').glob('*.py'):
        assert 'gazebo_courses' not in path.read_text(), path.name
