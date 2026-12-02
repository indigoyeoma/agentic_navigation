#!/usr/bin/env python3
"""Create a provisional, self-contained hexarotor scene from the sensor bench."""
import argparse
import copy
import json
import math
import re
from pathlib import Path
import xml.etree.ElementTree as ET


def scalar(parent, name, value):
    ET.SubElement(parent, name).text = str(value)


def vector(values):
    return ' '.join(f'{v:.9g}' for v in values)


def inertial(link, mass, moments):
    section = ET.SubElement(link, 'inertial')
    scalar(section, 'mass', mass)
    inertia = ET.SubElement(section, 'inertia')
    for name, value in zip(('ixx', 'iyy', 'izz', 'ixy', 'ixz', 'iyz'), (*moments, 0, 0, 0)):
        scalar(inertia, name, value)


def box_geometry(parent, size):
    geometry = ET.SubElement(parent, 'geometry')
    box = ET.SubElement(geometry, 'box')
    scalar(box, 'size', vector(size))


def validate(config):
    for key in ('body_mass_kg', 'arm_radius_m', 'rotor_mass_kg', 'rotor_radius_m',
                'motor_force_constant', 'motor_moment_constant', 'max_rot_velocity_rad_s',
                'time_constant_up_s', 'time_constant_down_s'):
        if not isinstance(config[key], (int, float)) or not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f'{key} must be finite and positive')
    for key, length in (('body_size_m', 3), ('initial_pose', 6),
                        ('max_linear_velocity_m_s', 3), ('max_linear_acceleration_m_s2', 3),
                        ('max_angular_velocity_rad_s', 3), ('velocity_gain', 3),
                        ('attitude_gain', 3), ('angular_rate_gain', 3)):
        values = config[key]
        if len(values) != length or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
            raise ValueError(f'{key} must contain {length} finite numbers')
        if key != 'initial_pose' and any(v <= 0 for v in values):
            raise ValueError(f'{key} must be positive')
    for key, default in (('ground_truth_odom_frame', 'world'), ('ground_truth_body_frame', 'base_link')):
        value = config.get(key, default)
        if not isinstance(value, str) or re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*(?:/[A-Za-z][A-Za-z0-9_]*)*', value) is None:
            raise ValueError(f'{key} must be a nonempty relative frame name')
    topic = config.get('ground_truth_odom_topic', '/model/provisional_hexarotor/odometry')
    if not isinstance(topic, str) or re.fullmatch(r'/(?:[A-Za-z][A-Za-z0-9_]*)(?:/[A-Za-z][A-Za-z0-9_]*)*', topic) is None:
        raise ValueError('ground_truth_odom_topic must be an absolute topic name')
    rate = config.get('ground_truth_odom_rate_hz', 50.0)
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
        raise ValueError('ground_truth_odom_rate_hz must be finite and positive')
    mid_enabled = config.get('mid360_enabled', True)
    forward = config.get('forward_lidar', {'enabled': False})
    if type(mid_enabled) is not bool or not isinstance(forward, dict) or type(forward.get('enabled')) is not bool:
        raise ValueError('sensor enabled flags must be booleans')
    if not mid_enabled and not forward['enabled']:
        raise ValueError('at least one simulated LiDAR must be enabled')
    if forward['enabled']:
        pose = forward.get('pose')
        if not isinstance(pose, list) or len(pose) != 6 or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in pose):
            raise ValueError('forward_lidar.pose must contain six finite values')
        for key, low, high in (('horizontal_fov_rad', 0, 2 * math.pi),
                               ('vertical_fov_rad', 0, math.pi),
                               ('rate_hz', 0, 200), ('range_min_m', 0, 1000),
                               ('range_max_m', 0, 1000), ('noise_stddev_m', -1e-300, 100)):
            value = forward.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low < value <= high:
                raise ValueError(f'invalid forward_lidar.{key}')
        if forward['range_min_m'] >= forward['range_max_m']:
            raise ValueError('forward lidar minimum range must be below maximum')
        for key, maximum in (('horizontal_samples', 4096), ('vertical_samples', 1024)):
            value = forward.get(key)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f'invalid forward_lidar.{key}')
        if forward['horizontal_samples'] * forward['vertical_samples'] > 1_000_000:
            raise ValueError('forward lidar sample count is excessive')


def forward_lidar(config):
    """Build a generic forward GPU lidar, not a Livox scan-pattern model."""
    sensor = ET.Element('sensor', {'name': 'forward_lidar', 'type': 'gpu_lidar'})
    scalar(sensor, 'pose', vector(config['pose']))
    scalar(sensor, 'topic', '/rea/forward_lidar/scan')
    scalar(sensor, 'update_rate', config['rate_hz'])
    scalar(sensor, 'always_on', 'true')
    lidar = ET.SubElement(sensor, 'lidar')
    scan = ET.SubElement(lidar, 'scan')
    for axis, fov, samples in (('horizontal', config['horizontal_fov_rad'], config['horizontal_samples']),
                                ('vertical', config['vertical_fov_rad'], config['vertical_samples'])):
        section = ET.SubElement(scan, axis)
        scalar(section, 'samples', samples)
        scalar(section, 'resolution', 1)
        scalar(section, 'min_angle', -fov / 2)
        scalar(section, 'max_angle', fov / 2)
    distance = ET.SubElement(lidar, 'range')
    scalar(distance, 'min', config['range_min_m'])
    scalar(distance, 'max', config['range_max_m'])
    scalar(distance, 'resolution', 0.02)
    noise = ET.SubElement(lidar, 'noise')
    scalar(noise, 'type', 'gaussian')
    scalar(noise, 'mean', 0)
    scalar(noise, 'stddev', config['noise_stddev_m'])
    return sensor


def generate(config, fixture):
    validate(config)
    root = ET.parse(fixture).getroot()
    world = root.find('world')
    old = world.find("model[@name='x6_sensor_bench']")
    if old is None:
        raise ValueError('fixture model missing')
    sensor_link = old.find("link[@name='base_link']")
    sensors = [copy.deepcopy(sensor) for sensor in sensor_link.findall('sensor')
               if sensor.get('name') != 'mid360_like' or config.get('mid360_enabled', True)]
    if config.get('forward_lidar', {}).get('enabled', False):
        sensors.append(forward_lidar(config['forward_lidar']))
    world.remove(old)
    model = ET.SubElement(world, 'model', {'name': 'provisional_hexarotor'})
    scalar(model, 'pose', vector(config['initial_pose']))
    body = ET.SubElement(model, 'link', {'name': 'base_link'})
    mass = config['body_mass_kg']
    x, y, z = config['body_size_m']
    # Uniform box inertia, provisional rather than measured aircraft values.
    inertial(body, mass, (mass*(y*y+z*z)/12, mass*(x*x+z*z)/12, mass*(x*x+y*y)/12))
    box_geometry(ET.SubElement(body, 'collision', {'name': 'body_collision'}), (x, y, z))
    box_geometry(ET.SubElement(body, 'visual', {'name': 'body_visual'}), (x, y, z))
    body.extend(sensors)

    controller = ET.SubElement(model, 'plugin', {
        'filename': 'gz-sim-multicopter-control-system',
        'name': 'gz::sim::systems::MulticopterVelocityControl'})
    for name, value in (('robotNamespace', 'rea_sim'), ('commandSubTopic', 'command/twist'),
                        ('enableSubTopic', 'enable'), ('comLinkName', 'base_link'),
                        ('velocityGain', vector(config['velocity_gain'])),
                        ('attitudeGain', vector(config['attitude_gain'])),
                        ('angularRateGain', vector(config['angular_rate_gain'])),
                        ('maximumLinearVelocity', vector(config['max_linear_velocity_m_s'])),
                        ('maximumLinearAcceleration', vector(config['max_linear_acceleration_m_s2'])),
                        ('maximumAngularVelocity', vector(config['max_angular_velocity_rad_s']))):
        scalar(controller, name, value)
    rotor_configuration = ET.SubElement(controller, 'rotorConfiguration')
    radius = config['arm_radius_m']
    rotor_radius = config['rotor_radius_m']
    rotor_mass = config['rotor_mass_kg']
    thickness = 0.01
    for i in range(6):
        angle = math.pi * i / 3
        rotor = ET.SubElement(model, 'link', {'name': f'rotor_{i}'})
        scalar(rotor, 'pose', vector((radius*math.cos(angle), radius*math.sin(angle), 0.05, 0, 0, 0)))
        # Thin solid cylinder approximation; rotors are visual/inertial, not collision geometry.
        transverse = rotor_mass*(3*rotor_radius**2+thickness**2)/12
        inertial(rotor, rotor_mass, (transverse, transverse, rotor_mass*rotor_radius**2/2))
        visual = ET.SubElement(rotor, 'visual', {'name': f'rotor_{i}_visual'})
        geometry = ET.SubElement(visual, 'geometry')
        cylinder = ET.SubElement(geometry, 'cylinder')
        scalar(cylinder, 'radius', rotor_radius)
        scalar(cylinder, 'length', thickness)
        joint = ET.SubElement(model, 'joint', {'name': f'rotor_{i}_joint', 'type': 'revolute'})
        scalar(joint, 'parent', 'base_link')
        scalar(joint, 'child', f'rotor_{i}')
        axis = ET.SubElement(joint, 'axis')
        scalar(axis, 'xyz', '0 0 1')
        limit = ET.SubElement(axis, 'limit')
        scalar(limit, 'lower', '-1e16')
        scalar(limit, 'upper', '1e16')
        motor = ET.SubElement(model, 'plugin', {
            'filename': 'gz-sim-multicopter-motor-model-system',
            'name': 'gz::sim::systems::MulticopterMotorModel'})
        for name, value in (
            ('robotNamespace', 'rea_sim'), ('jointName', f'rotor_{i}_joint'),
            ('linkName', f'rotor_{i}'), ('turningDirection', 'ccw' if i % 2 == 0 else 'cw'),
            ('timeConstantUp', config['time_constant_up_s']), ('timeConstantDown', config['time_constant_down_s']),
            ('maxRotVelocity', config['max_rot_velocity_rad_s']), ('motorConstant', config['motor_force_constant']),
            ('momentConstant', config['motor_moment_constant']), ('commandSubTopic', 'command/motor_speed'),
            ('actuator_number', i), ('rotorDragCoefficient', 0), ('rollingMomentCoefficient', 0),
            ('motorSpeedPubTopic', f'motor_speed/{i}'), ('rotorVelocitySlowdownSim', 2), ('motorType', 'velocity')):
            scalar(motor, name, value)
        rotor_spec = ET.SubElement(rotor_configuration, 'rotor')
        for name, value in (('jointName', f'rotor_{i}_joint'), ('forceConstant', config['motor_force_constant']),
                            ('momentConstant', config['motor_moment_constant']), ('direction', 1 if i % 2 == 0 else -1)):
            scalar(rotor_spec, name, value)
    odom = ET.SubElement(model, 'plugin', {'filename': 'gz-sim-odometry-publisher-system',
                                           'name': 'gz::sim::systems::OdometryPublisher'})
    scalar(odom, 'dimensions', 3)
    scalar(odom, 'odom_frame', config.get('ground_truth_odom_frame', 'world'))
    scalar(odom, 'robot_base_frame', config.get('ground_truth_body_frame', 'base_link'))
    scalar(odom, 'odom_topic', config.get('ground_truth_odom_topic', '/model/provisional_hexarotor/odometry'))
    scalar(odom, 'odom_publish_frequency', config.get('ground_truth_odom_rate_hz', 50.0))
    ET.indent(root)
    return ET.ElementTree(root)


def main():
    package = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=package / 'config/provisional_multirotor.json')
    parser.add_argument('--fixture', type=Path, default=package / 'worlds/sensor_bench.sdf')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--enable-forward-lidar', action='store_true', help='enable the provisional forward lidar')
    parser.add_argument('--disable-mid360', action='store_true', help='disable the provisional surrounding lidar')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.enable_forward_lidar:
        if 'forward_lidar' not in config:
            parser.error('forward_lidar configuration is missing')
        config['forward_lidar']['enabled'] = True
    if args.disable_mid360:
        config['mid360_enabled'] = False
    tree = generate(config, args.fixture)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tree.write(args.output, encoding='utf-8', xml_declaration=True)


if __name__ == '__main__':
    main()
