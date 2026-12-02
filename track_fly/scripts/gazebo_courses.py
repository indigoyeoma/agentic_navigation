"""Configure the isolated Gazebo person course; actor poses are simulation truth.

The follower receives only its existing sensor-derived target belief. This
module changes scene assets and never publishes target poses to a policy.
"""
import math
import random
from copy import deepcopy
import xml.etree.ElementTree as ET


COURSES = ('crossing', 'corridor', 'spacious', 'evasion')
SPACIOUS_ROUTE = ((7., 3.6), (16.6, 3.6),
                  (16.6, -3.6), (4.6, -3.6), (4.6, 1.2), (14.2, 1.2),
                  (14.2, -1.2), (9.4, -1.2), (9.4, 0.))
SPACIOUS_LAYOUT_SEED = 41
# The same pillar world, a route made to lose the follower (simulation truth,
# never a follower input): east, south past a pillar, a hairpin behind that
# pillar (10.57, -0.05) heading west, a U-turn back towards the trailing
# drone, a fast sideways dash north, then standing still.
# (end point, designed peak speed m/s, seconds to turn before the leg)
EVASION_LEGS = (((12.6, 3.6), .7, 0.), ((12.6, -1.3), .7, 1.), ((8., -1.3), .7, 1.),
                ((14., -1.3), .8, 2.), ((14., 3.4), 1.2, 1.))
EVASION_MIN_PILLAR_CLEARANCE_M = 1.15


def _segment_distance(point, a, b):
    dx, dy = b[0]-a[0], b[1]-a[1]
    fraction = max(0., min(1., ((point[0]-a[0])*dx+(point[1]-a[1])*dy)/(dx*dx+dy*dy)))
    return math.hypot(point[0]-a[0]-fraction*dx, point[1]-a[1]-fraction*dy)


def spacious_pillar_positions():
    """A reproducible loose grid with wider, unequal gaps and per-post offsets.

    Scene-generation checks keep the existing actor animation and initial
    camera view clear; these coordinates never enter perception or planning.
    """
    rng = random.Random(SPACIOUS_LAYOUT_SEED)
    positions = []
    for x in (1.2, 6., 10.8, 15.4, 21.):
        for y in (-9., -5.4, 0., 5.4, 9.4):
            for _ in range(1024):
                point = (round(x+rng.uniform(-.45, .45), 3),
                         round(y+rng.uniform(-.4, .4), 3))
                if (any(math.dist(point, other) < 3. for other in positions) or
                        any(_segment_distance(point, a, b) < 1.15
                            for a, b in zip(SPACIOUS_ROUTE, SPACIOUS_ROUTE[1:])) or
                        math.dist(point, (4.6, 3.6)) < 1.2 or
                        _segment_distance(point, (4.82, 3.6), SPACIOUS_ROUTE[0]) < .6):
                    continue
                positions.append(point)
                break
            else:
                raise ValueError('could not place a pillar with the configured scene clearances')
    return tuple(positions)


def _spacious_spiral_points(human_speed_m_s):
    # Start in the left interior aisle and turn clockwise through successively
    # smaller rectangles. Every leg uses a gap inside the pillar grid.
    route = SPACIOUS_ROUTE
    seconds, yaw = 4., 0.
    points = [(0., *route[0], yaw), (seconds, *route[0], yaw)]
    for start, end in zip(route, route[1:]):
        heading = math.atan2(end[1]-start[1], end[0]-start[0])
        turn = math.atan2(math.sin(heading-yaw), math.cos(heading-yaw))
        if abs(turn) > 1e-9:
            yaw += turn
            seconds = round(seconds+2., 10)
            points.append((seconds, *start, yaw))
        # A tension-1 leg has zero endpoint velocity and a smooth peak 1.5
        # times its mean; keep turn/selection holds independent of walk speed.
        seconds = round(seconds+1.5*math.dist(start, end)/human_speed_m_s, 10)
        points.append((seconds, *end, yaw))
    # Gazebo Sim 8's non-looping SDF actor path stalls its renderer at startup.
    # Use a one-hour stationary tail; the runner's maximum duration is 600 s,
    # so a supported run finishes before the script can wrap to its start.
    points.append((round(seconds+3600., 10), *route[-1], yaw))
    return points


def evasion_route():
    return (SPACIOUS_ROUTE[0],) + tuple(end for end, _, _ in EVASION_LEGS)


def _evasion_points():
    """Waypoints (seconds, x, y, yaw) of the evasion route; legs have their own peak speeds."""
    start = SPACIOUS_ROUTE[0]
    seconds, yaw = 4., 0.
    points = [(0., *start, yaw), (seconds, *start, yaw)]
    for end, peak, turn_s in EVASION_LEGS:
        heading = math.atan2(end[1]-start[1], end[0]-start[0])
        turn = math.atan2(math.sin(heading-yaw), math.cos(heading-yaw))
        if abs(turn) > 1e-9:
            yaw += turn
            seconds = round(seconds+turn_s, 10)
            points.append((seconds, *start, yaw))
        # Tension-1 legs: the peak speed is 1.5 times the mean.
        seconds = round(seconds+1.5*math.dist(start, end)/peak, 10)
        points.append((seconds, *end, yaw))
        start = end
    points.append((round(seconds+3600., 10), *start, yaw))
    return points


def configure_course(tree, course, *, human_speed_m_s=.702, standoff_m=None):
    """Modify an ElementTree in place; crossing leaves the original scene intact."""
    if course not in COURSES:
        raise ValueError(f'unknown Gazebo course: {course!r}')
    if (type(human_speed_m_s) not in (int, float) or not math.isfinite(human_speed_m_s)
            or not 0 < human_speed_m_s <= 1.5):
        raise ValueError('human speed must be finite, positive and at most 1.5 m/s')
    if standoff_m is not None and (type(standoff_m) not in (int, float) or
            not math.isfinite(standoff_m) or not .85 < standoff_m < 8.):
        raise ValueError('following standoff must be finite and between .85 and 8 m')
    if course == 'crossing':
        return
    root = tree.getroot()
    world = root.find('world')
    if world is None or world.get('name') != 'track_fly_world':
        raise ValueError('expected the Track Fly Gazebo world')
    drone = world.find("include[name='track_fly_drone']/pose")
    trajectory = world.find("actor[@name='person']/script/trajectory")
    if drone is None or trajectory is None or trajectory.get('tension') != '1':
        raise ValueError('expected the Track Fly drone and bounded actor spline')
    if course in ('spacious', 'evasion'):
        pillar_course = world.find("model[@name='pillar_course']")
        ground_collision = world.find("model[@name='ground']/link/collision/geometry/plane/size")
        ground_visual = world.find("model[@name='ground']/link/visual/geometry/plane/size")
        overview = world.find("model[@name='overview_camera']/pose")
        template = None if pillar_course is None else pillar_course.find('link')
        if any(element is None for element in (pillar_course, ground_collision, ground_visual, overview, template)):
            raise ValueError('expected Track Fly pillar, ground and overview assets')
        # Preserve each pillar's original collision and visual geometry while
        # changing only its name and position in the wider course.
        for pillar in pillar_course.findall('link'):
            pillar_course.remove(pillar)
        for index, (x, y) in enumerate(spacious_pillar_positions()):
            pillar = deepcopy(template)
            pillar.set('name', f'pillar_{index//5}_{index%5}')
            pillar.find('pose').text = f'{x:.3f} {y:.3f} 2.5 0 0 0'
            for kind in ('collision', 'visual'):
                pillar.find(f'{kind}/geometry/cylinder/length').text = '5.0'
            pillar_course.append(pillar)
        ground_collision.text = ground_visual.text = '50 36'
        overview.text = f'10 -25 18 0 0.624 {math.pi/2:.11f}'
        # The follower runner supplies its requested initial horizontal gap.
        # Scene-only callers retain the earlier 2.4 m inspection position.
        distance = 2.4 if standoff_m is None else standoff_m
        drone.text = f'{SPACIOUS_ROUTE[0][0]-distance:g} 3.6 1.5 0 0 0'
        points = _spacious_spiral_points(human_speed_m_s) if course == 'spacious' else _evasion_points()
        # Keep looping enabled for the renderer, with the stationary tail
        # preventing a wrap during any supported experiment duration.
        world.find("actor[@name='person']/script/loop").text = 'true'
    else:
        drone.text = '0 1 1.5 0 0 0'
        # Each 9 m segment has mean speed 0.15 m/s; tension 1 yields 0.225 m/s peak.
        points = ((0, 3.4, 1., 0.), (4, 3.4, 1., 0.), (64, 12.4, 1., 0.),
                  (74, 12.4, 1., math.pi), (134, 3.4, 1., math.pi), (144, 3.4, 1., 0.))
    for waypoint in trajectory.findall('waypoint'):
        trajectory.remove(waypoint)
    for seconds, x, y, yaw in points:
        waypoint = ET.SubElement(trajectory, 'waypoint')
        ET.SubElement(waypoint, 'time').text = str(seconds)
        ET.SubElement(waypoint, 'pose').text = f'{x} {y:g} 1 0 0 {yaw:.11f}'
