"""Agentic Navigation's own Gazebo scene (scripts/run_gazebo.py --course hidden_person), built on Track Fly's world.

hidden_person  the user's reference scene, "the box and the human behind it" (simulation/hidden_person_shell_world.py
    with square_block=True, inside simulation/research_green_arena.py), rebuilt with this project's rig, bridges and
    launch. Same coordinates and sizes as the reference:

      a dark block (RGB about 10,10,10)   x 1.65..4.15, y -2.5..2.5, z 0..2.2 m (2.5 m deep, 5 m wide, 2.2 m high)
      a standing person (static mesh)     at (5.5, 0, 0), behind the block; collider 1.0 x 1.0 x 2.2 m (the
                                          reference's conservative box around the mesh)
      a green perimeter arena             interior x -13..17, y -15..15, walls 5 m high, 0.25 m thick
      the vehicle                         at the origin, facing +x (the block's near face is 1.65 m ahead), hovering
                                          at 1.5 m (this project's rig, config/gazebo.yaml)

    The reference's geometry proxy has the person hidden from the start and visible from about (3.7, 4.0): after
    going round the block's +y side. What differs from the reference: the vehicle is Track Fly's rig (camera 0.22 m
    ahead, pitched 16 deg down; the reference's camera is 0.35 m ahead, level), not the reference's provisional
    hexarotor with rotor dynamics and its controllers (a later option, simulation/rea_super_sim); there is no
    walking actor; the ground is Track Fly's (40 x 40 m here). The flight band is this stack's (0.8..4.0 m by
    default), so SUPER may plan OVER the 2.2 m block (it needs about 2.8 m: robot_r 0.55 m, obstacles inflated
    0.6 m): legitimate 3-D planning, not forbidden here.

The positions are simulation truth: they go into run.json (scene_truth) for scripts/analyze_gazebo.py, never to the
core, the map, the model or Track Fly.
"""
import math
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / 'sim_assets'
SCENES = ('hidden_person',)
BLOCK_LOWER, BLOCK_UPPER = (1.65, -2.5, 0.0), (4.15, 2.5, 2.2)          # hidden_person_shell_world.SQUARE_BLOCK_*
PERSON_POSITION = (5.5, 0.0, 0.0)                                         # ... SQUARE_PERSON_POSITION
COLLIDER_SIZE, COLLIDER_CENTER = (1.0, 1.0, 2.2), (0.0, 0.0, 1.0)         # ... COLLIDER_SIZE / COLLIDER_CENTER
ARENA_BOUNDS, WALL_HEIGHT, WALL_THICKNESS = (-13.0, 17.0, -15.0, 15.0), 5.0, 0.25   # research_green_arena.py
GUI_CONFIG = ASSETS / 'gui' / 'hidden_person_focus.config'
MODEL_PATH = ASSETS / 'models'


def _text(values):
    return ' '.join(f'{float(v):g}' for v in values)


def _add_box(world, name, lower, upper, ambient, diffuse):
    model = ET.SubElement(world, 'model', name=name)
    ET.SubElement(model, 'static').text = 'true'
    ET.SubElement(model, 'pose').text = _text((*((a + b) / 2 for a, b in zip(lower, upper)), 0, 0, 0))
    link = ET.SubElement(model, 'link', name='body')
    for kind in ('collision', 'visual'):
        el = ET.SubElement(link, kind, name=kind)
        ET.SubElement(ET.SubElement(ET.SubElement(el, 'geometry'), 'box'), 'size').text = _text(
            b - a for a, b in zip(lower, upper))
        if kind == 'visual':
            mat = ET.SubElement(el, 'material')
            ET.SubElement(mat, 'ambient').text = ambient
            ET.SubElement(mat, 'diffuse').text = diffuse
    return model


def configure_scene(tree, scene):
    """Change Track Fly's person_follow.sdf (an ElementTree) in place into the named scene; returns its truth."""
    if scene not in SCENES:
        raise ValueError(f'unknown scene {scene!r}')
    world = tree.getroot().find('world')
    if world is None or world.get('name') != 'track_fly_world':
        raise ValueError('expected the Track Fly Gazebo world')
    for name in ('pillar_course',):
        m = world.find(f"model[@name='{name}']")
        if m is not None:
            world.remove(m)
    actor = world.find("actor[@name='person']")
    if actor is not None:
        world.remove(actor)                                 # the reference's person stands still: a static mesh
    drone = world.find("include[name='track_fly_drone']/pose")
    if drone is None:
        raise ValueError('expected the Track Fly drone')
    drone.text = '0 0 1.5 0 0 0'
    for size in world.findall("model[@name='ground']/link/*/geometry/plane/size"):
        size.text = '40 40'
    # the dark block (hidden_person_shell_world._add_box with the square-block material)
    _add_box(world, 'shell_occlusion_wall', BLOCK_LOWER, BLOCK_UPPER, '.025 .025 .025 1', '.04 .04 .04 1')
    # the person: static, the reference's conservative collider and its visual pose (net Rx(.04), yaw 0)
    person = ET.SubElement(world, 'model', name='shell_person')
    ET.SubElement(person, 'static').text = 'true'
    ET.SubElement(person, 'pose').text = _text((*PERSON_POSITION, 0, 0, 0))
    link = ET.SubElement(person, 'link', name='body')
    col = ET.SubElement(link, 'collision', name='conservative_person_box')
    ET.SubElement(col, 'pose').text = _text((*COLLIDER_CENTER, 0, 0, 0))
    ET.SubElement(ET.SubElement(ET.SubElement(col, 'geometry'), 'box'), 'size').text = _text(COLLIDER_SIZE)
    vis = ET.SubElement(link, 'visual', name='person_visual')
    ET.SubElement(vis, 'pose').text = '0 0 0.02 0.04 0 0'
    ET.SubElement(ET.SubElement(ET.SubElement(vis, 'geometry'), 'mesh'), 'uri').text = \
        'model://person_standing/meshes/standing.dae'
    world.append(ET.Comment('Standing-person visual: Marina Kollmitz, Open Robotics gazebo_models, CC BY 3.0; see '
                            'sim_assets/models/person_standing/LICENSE.'))
    # the green arena (research_green_arena.add_green_arena: four solid walls, sealed corners)
    xmin, xmax, ymin, ymax = ARENA_BOUNDS
    t, h = WALL_THICKNESS, WALL_HEIGHT
    walls = (((xmin - t, ymin - t, 0), (xmin, ymax + t, h)), ((xmax, ymin - t, 0), (xmax + t, ymax + t, h)),
             ((xmin - t, ymin - t, 0), (xmax + t, ymin, h)), ((xmin - t, ymax, 0), (xmax + t, ymax + t, h)))
    for side, (lo, hi) in zip(('west', 'east', 'south', 'north'), walls):
        _add_box(world, 'research_green_wall_' + side, lo, hi, '.05 .45 .05 1', '.1 .8 .1 1')
    center = tuple((a + b) / 2 for a, b in zip(BLOCK_LOWER, BLOCK_UPPER))
    return {'scene': scene, 'source': 'simulation/hidden_person_shell_world.py (square_block) + '
                                      'simulation/research_green_arena.py',
            'drone_start_xyz_yaw': [0.0, 0.0, 1.5, 0.0],
            'box': {'center_xyz': list(center), 'size_xyz': [b - a for a, b in zip(BLOCK_LOWER, BLOCK_UPPER)]},
            'person_xy': list(PERSON_POSITION[:2]), 'person_collider_size_xyz': list(COLLIDER_SIZE),
            'arena_interior': list(ARENA_BOUNDS)}


def box_distance(xy, center, size):
    """Horizontal distance from a point to a box's footprint (0 inside)."""
    dx = max(abs(xy[0] - center[0]) - size[0] / 2, 0.0)
    dy = max(abs(xy[1] - center[1]) - size[1] / 2, 0.0)
    return math.hypot(dx, dy)
