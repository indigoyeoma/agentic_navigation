#!/usr/bin/env python3
"""Generate repeatable provisional scenarios from a rea super SDF world.

These fixtures do not establish sensor or vehicle performance.  Dynamic target
motion requires the Gazebo Sim TrajectoryFollower system and working physics.
"""
import argparse
import copy
from pathlib import Path
import xml.etree.ElementTree as ET


SCENARIOS = ('solid_wall', 'doorway', 'blocked_doorway', 'corridor', 'moving_target')


def _box(world, name, pose, size, *, static=True):
    model = ET.SubElement(world, 'model', {'name': name})
    ET.SubElement(model, 'static').text = 'true' if static else 'false'
    ET.SubElement(model, 'pose').text = ' '.join(map(str, pose))
    link = ET.SubElement(model, 'link', {'name': 'link'})
    if not static:
        mass = 1.0
        inertia = ET.SubElement(ET.SubElement(link, 'inertial'), 'inertia')
        x, y, z = size
        for key, value in (('ixx', mass * (y*y + z*z) / 12), ('iyy', mass * (x*x + z*z) / 12),
                           ('izz', mass * (x*x + y*y) / 12), ('ixy', 0), ('ixz', 0), ('iyz', 0)):
            ET.SubElement(inertia, key).text = str(value)
        ET.SubElement(link.find('inertial'), 'mass').text = str(mass)
    for tag in ('collision', 'visual'):
        element = ET.SubElement(link, tag, {'name': tag})
        geometry = ET.SubElement(element, 'geometry')
        box = ET.SubElement(geometry, 'box')
        ET.SubElement(box, 'size').text = ' '.join(map(str, size))
        if tag == 'visual' and name == 'target':
            material = ET.SubElement(element, 'material')
            ET.SubElement(material, 'ambient').text = '0.8 0.15 0.1 1'
            ET.SubElement(material, 'diffuse').text = '0.8 0.15 0.1 1'
    return model


def generate(source, scenario):
    """Return a new SDF tree; never mutate the supplied source tree."""
    if scenario not in SCENARIOS:
        raise ValueError('unknown scenario')
    root = copy.deepcopy(source.getroot())
    world = root.find('world')
    if world is None or world.find("model[@name='ground']") is None:
        raise ValueError('expected rea super source world with ground')
    for model in list(world.findall('model')):
        if model.get('name') in ('wall_left', 'wall_right', 'target'):
            world.remove(model)
    if scenario == 'solid_wall':
        _box(world, 'wall', (5, 0, 1.5, 0, 0, 0), (0.2, 6, 3))
    elif scenario in ('doorway', 'blocked_doorway', 'moving_target'):
        _box(world, 'wall_left', (5, 2, 1.5, 0, 0, 0), (0.2, 2, 3))
        _box(world, 'wall_right', (5, -2, 1.5, 0, 0, 0), (0.2, 2, 3))
        _box(world, 'lintel', (5, 0, 2.7, 0, 0, 0), (0.2, 2, 0.6))
        if scenario == 'blocked_doorway':
            _box(world, 'door_obstacle', (5, 0, 1.2, 0, 0, 0), (0.4, 1.8, 2.4))
    else:
        _box(world, 'corridor_left', (6, 1.5, 1.5, 0, 0, 0), (12, 0.2, 3))
        _box(world, 'corridor_right', (6, -1.5, 1.5, 0, 0, 0), (12, 0.2, 3))
        _box(world, 'corridor_end', (12, 0, 1.5, 0, 0, 0), (0.2, 3.2, 3))
        _box(world, 'corridor_obstacle', (8, 0.65, 0.5, 0, 0, 0), (0.8, 0.8, 1))
    if scenario == 'moving_target':
        target = _box(world, 'target', (8, -0.8, 0.5, 0, 0, 0), (0.6, 0.6, 1), static=False)
        follower = ET.SubElement(target, 'plugin', {'filename': 'gz-sim-trajectory-follower-system',
                                                   'name': 'gz::sim::systems::TrajectoryFollower'})
        for tag, value in (('link_name', 'link'), ('loop', 'true'), ('force', '5'), ('torque', '5')):
            ET.SubElement(follower, tag).text = value
        waypoints = ET.SubElement(follower, 'waypoints')
        for waypoint in ('8 -0.8', '8 0.8'):
            ET.SubElement(waypoints, 'waypoint').text = waypoint
    ET.indent(root)
    return ET.ElementTree(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='sensor bench or generated vehicle SDF')
    parser.add_argument('--scenario', choices=SCENARIOS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--force', action='store_true', help='overwrite an existing output file')
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error('output must differ from input')
    if args.output.exists() and not args.force:
        parser.error('output already exists; choose another path or pass --force')
    tree = generate(ET.parse(args.input), args.scenario)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tree.write(args.output, encoding='utf-8', xml_declaration=True)


if __name__ == '__main__':
    main()
