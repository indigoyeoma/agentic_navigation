"""Explicitly gated simulator-only sensor -> SUPER -> velocity experiment.

This is not a flight supervisor or a validated localization pipeline.
"""
import math
import os
from pathlib import Path
import re
import secrets
import subprocess
import xml.etree.ElementTree as ET

import yaml
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction, Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _boolean(value, name):
    if value not in ('true', 'false'):
        raise ValueError(f'{name} must be true or false')
    return value == 'true'


def _sensor_pose(world_path, sensor_name, sensor_type, topic):
    """Read a simple body-relative SDF sensor pose; do not guess other frames."""
    root = ET.parse(world_path).getroot()
    body = root.find("./world/model[@name='provisional_hexarotor']/link[@name='base_link']")
    if body is None:
        raise ValueError('provisional base_link is missing')
    body_pose = body.find('pose')
    if body_pose is not None and (body_pose.attrib or
            [float(x) for x in (body_pose.text or '').split()] != [0., 0., 0., 0., 0., 0.]):
        raise ValueError('nonzero or relative base_link pose is unsupported')
    sensor = body.find(f"sensor[@name='{sensor_name}']")
    if sensor is None or sensor.get('type') != sensor_type or sensor.findtext('topic') != topic:
        raise ValueError(f'expected provisional {sensor_name} and topic are missing')
    pose = sensor.find('pose')
    if pose is None or pose.attrib:
        raise ValueError('sensor must have a plain body-relative pose')
    values = [float(x) for x in (pose.text or '').split()]
    if len(values) != 6 or not all(math.isfinite(x) for x in values):
        raise ValueError('invalid sensor pose')
    x, y, z, roll, pitch, yaw = values
    cr, sr = math.cos(roll/2), math.sin(roll/2)
    cp, sp = math.cos(pitch/2), math.sin(pitch/2)
    cy, sy = math.cos(yaw/2), math.sin(yaw/2)
    return [x, y, z], [sr*cp*cy-cr*sp*sy, cr*sp*cy+sr*cp*sy,
                       cr*cp*sy-sr*sp*cy, cr*cp*cy+sr*sp*sy]


def _offset(world_path):
    return _sensor_pose(world_path, 'mid360_like', 'gpu_lidar', '/rea/mid360/scan')


def _camera_optical_frame(world_path):
    """Return the camera's declared optical ID, never its +X sensor frame."""
    root = ET.parse(world_path).getroot()
    camera = root.find("./world/model[@name='provisional_hexarotor']/link[@name='base_link']/sensor[@name='front_camera']/camera")
    frame = camera.findtext('optical_frame_id', '') if camera is not None else ''
    if (not re.fullmatch(r'[A-Za-z][A-Za-z0-9_/]*', frame) or
            frame.endswith('/') or '//' in frame):
        raise ValueError('camera must declare a valid optical_frame_id in the SDF')
    return frame


def _config(directory, name):
    if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*\.yaml', name) or '..' in name:
        raise ValueError('super_config_name must be a YAML basename')
    base = Path(directory)
    if not base.is_absolute() or not base.is_dir():
        raise ValueError('super_config_directory must be an absolute directory')
    base = base.resolve(strict=True)
    config_path = (base / name).resolve(strict=True)
    if config_path.parent != base or not config_path.is_file():
        raise ValueError('config must resolve to a regular file within the supplied directory')
    config = yaml.safe_load(config_path.read_text())
    try:
        fsm = config['fsm']
        mapping = config['rog_map']
        click_height = float(fsm['click_height'])
        expected = (fsm['click_goal_en'] is True and fsm['timer_en'] is True and
                    fsm['click_goal_topic'] == '/goal_pose' and
                    fsm['cmd_topic'] == '/planning/pos_cmd' and
                    fsm['mpc_cmd_topic'] == '/planning_cmd/poly_traj' and
                    math.isfinite(click_height) and click_height <= -5 and
                    config['super_planner']['frontend_in_known_free'] is True and
                    mapping['ros_callback']['enable'] is True and
                    mapping['ros_callback']['cloud_topic'] == '/cloud_registered' and
                    mapping['ros_callback']['odom_topic'] == '/lidar_slam/odom' and
                    mapping['raycasting']['enable'] is True)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('SUPER configuration is incomplete') from exc
    if not expected:
        raise ValueError('SUPER configuration must use the documented topics, 3D goals, raycasting and known-free frontend')
    return config_path


def _planner_executable(domain, run_id):
    """Check the exact installed executable before any ROS control is launched."""
    executable = (Path(get_package_prefix('super_planner')) / 'lib/super_planner/fsm_node').resolve(strict=True)
    marker = b'REA_SUPER_CONFIG_PATH_V1'
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError('SUPER executable is missing or not executable')
    # An old unpatched executable must never be started as a capability probe:
    # it could initialize ROS and use its default configuration instead.
    with executable.open('rb') as source:
        overlap = b''
        while True:
            chunk = source.read(1024 * 1024)
            if not chunk:
                raise ValueError('SUPER does not support the explicit config path; rebuild it with the config-path patch')
            if marker in overlap + chunk:
                break
            overlap = (overlap + chunk)[-(len(marker) - 1):]
    env = dict(os.environ, ROS_DOMAIN_ID=domain, ROS_LOCALHOST_ONLY='1', GZ_PARTITION=run_id)
    try:
        result = subprocess.run([str(executable), '--rea-config-path-support'],
                                capture_output=True, timeout=3, check=False, env=env)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError('SUPER config-path capability probe failed') from exc
    if result.returncode != 0 or result.stdout.strip() != marker:
        raise ValueError('SUPER config-path capability probe did not pass')
    return executable


def topic_remappings(run_id):
    prefix = '/' + run_id
    return {
        'sync': [('/rea/sim/sync_cloud_debug', prefix + '/sync_cloud'),
                 ('/rea/sim/sync_odom_debug', prefix + '/sync_odom')],
        'super': [('/cloud_registered', prefix + '/sync_cloud'),
                  ('/lidar_slam/odom', prefix + '/sync_odom'),
                  ('/goal_pose', prefix + '/goal_pose'),
                  ('/planning/pos_cmd', prefix + '/planning/pos_cmd'),
                  ('/planning_cmd/poly_traj', prefix + '/planning/poly_traj')],
    }


def make_actions(context):
    share = get_package_share_directory('rea_super_sim')
    get = lambda name: LaunchConfiguration(name).perform(context)
    active = _boolean(get('enable_experiment'), 'enable_experiment')
    enable_tf = _boolean(get('enable_sim_tf'), 'enable_sim_tf')
    enable_gui = _boolean(get('enable_camera_gui'), 'enable_camera_gui')
    run_id = get('run_id')
    world = get('world')
    domain = get('simulation_ros_domain')
    if not re.fullmatch(r'rea_sim_[0-9a-f]{16}', run_id):
        raise ValueError('invalid run_id')
    if not Path(world).is_absolute() or not Path(world).is_file():
        raise ValueError('world must be an absolute path to the generated SDF')
    args = {'world': world, 'run_id': run_id, 'simulation_ros_domain': domain,
            'enable_sim_control': 'true' if active else 'false', 'guarded_commands': 'true',
            'gz_args': get('gz_args')}
    if not active:
        if enable_tf or enable_gui:
            raise ValueError('simulation TF and camera GUI require enable_experiment')
        return [IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'provisional_flight.launch.py')),
            launch_arguments=args.items())]
    if not domain.isdecimal() or not 0 <= int(domain) <= 101:
        raise ValueError('an explicit isolated ROS domain in 0..101 is required')
    for flag in ('ground_truth_asserted', 'instantaneous_asserted', 'extrinsic_asserted',
                 'super_build_verified', 'configuration_reviewed', 'interlock_bounds_verified'):
        if not _boolean(get(flag), flag):
            raise ValueError(f'{flag} must explicitly be true for the experiment')
    interpolate = _boolean(get('interpolation_enabled'), 'interpolation_enabled')
    if interpolate and not _boolean(get('interpolation_verified'), 'interpolation_verified'):
        raise ValueError('interpolation needs an explicit verified accuracy assertion')
    sensor_frame = get('sensor_frame')
    if (not re.fullmatch(r'[A-Za-z][A-Za-z0-9_/]*', sensor_frame) or
            sensor_frame in ('world', 'base_link') or sensor_frame.endswith('/') or '//' in sensor_frame):
        raise ValueError('supply the actual simulated LiDAR frame ID')
    if enable_gui and not enable_tf:
        raise ValueError('camera GUI candidate path requires enable_sim_tf')
    optical_frame = get('camera_optical_frame')
    if enable_tf:
        if (not re.fullmatch(r'[A-Za-z][A-Za-z0-9_/]*', optical_frame) or
                optical_frame in ('world', 'base_link', sensor_frame) or
                optical_frame.endswith('/') or '//' in optical_frame):
            raise ValueError('supply the actual, distinct camera optical frame ID')
        if not _boolean(get('camera_pose_asserted'), 'camera_pose_asserted'):
            raise ValueError('camera_pose_asserted must be true to publish simulation TF')
        if optical_frame != _camera_optical_frame(world):
            raise ValueError('camera optical frame must match the SDF optical_frame_id')
    if enable_gui:
        for flag in ('camera_calibration_asserted', 'camera_rectified_asserted'):
            if not _boolean(get(flag), flag):
                raise ValueError(f'{flag} must be true for camera candidate output')
    config_path = _config(get('super_config_directory'), get('super_config_name'))
    translation, rotation = _offset(world)
    if enable_tf:
        camera_translation, camera_rotation = _sensor_pose(world, 'front_camera', 'camera', '/rea/camera/image')
    root = ET.parse(world).getroot()
    odom = root.find("./world/model[@name='provisional_hexarotor']/plugin[@name='gz::sim::systems::OdometryPublisher']")
    if (odom is None or odom.findtext('odom_frame') != 'world' or
            odom.findtext('robot_base_frame') != 'base_link' or
            odom.findtext('odom_topic') != '/model/provisional_hexarotor/odometry'):
        raise ValueError('the expected provisional ground-truth odometry is required')
    executable = _planner_executable(domain, run_id)
    prefix = '/' + run_id
    try:
        bounds_min = yaml.safe_load(get('interlock_bounds_min'))
        bounds_max = yaml.safe_load(get('interlock_bounds_max'))
        clearance = float(get('interlock_clearance'))
        if (not isinstance(bounds_min, list) or not isinstance(bounds_max, list) or
                len(bounds_min) != 3 or len(bounds_max) != 3 or
                any(type(v) not in (int, float) or not math.isfinite(v)
                    for v in bounds_min + bounds_max) or
                any(a >= b for a, b in zip(bounds_min, bounds_max)) or
                not math.isfinite(clearance) or not 0 < clearance <= 10):
            raise ValueError('invalid bounds or clearance')
    except (TypeError, ValueError, yaml.YAMLError) as exc:
        raise ValueError('explicit finite interlock bounds and positive clearance are required') from exc
    value_limits_verified = _boolean(get('command_value_limits_verified'), 'command_value_limits_verified')
    value_names = ('command_position_tolerance', 'command_velocity_tolerance',
                   'command_acceleration_tolerance', 'command_jerk_tolerance', 'command_sample_delay_bound',
                   'command_yaw_tolerance', 'command_yaw_rate_tolerance')
    try:
        command_values = [float(get(name)) for name in value_names]
        if (value_limits_verified and
                (not all(math.isfinite(v) and 0 <= v <= cap
                         for v, cap in zip(command_values[:4], (.1, .2, .5, 2.))) or
                 not math.isfinite(command_values[4]) or not 0 <= command_values[4] <= .5 or
                 not all(math.isfinite(v) and 0 <= v <= .2 for v in command_values[5:]))):
            raise ValueError('invalid tolerances or sample delay')
    except (TypeError, ValueError) as exc:
        raise ValueError('command value limits must be finite and explicitly bounded when asserted') from exc
    remappings = topic_remappings(run_id)
    process_environment = {'ROS_DOMAIN_ID': domain, 'ROS_LOCALHOST_ONLY': '1', 'GZ_PARTITION': run_id}
    actions = [
        LogInfo(msg='SIMULATION ONLY: ground-truth pose and instantaneous scan assumptions; no automatic heartbeat or goal.'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'provisional_flight.launch.py')),
            launch_arguments=args.items()),
        Node(package='rea_super_sim_sync', executable='sim_sync', output='screen', additional_env=process_environment,
             parameters=[{'use_sim_time': True, 'enable_debug_output': True,
                          'ground_truth_asserted': True, 'instantaneous_asserted': True,
                          'extrinsic_asserted': True, 'sensor_frame': sensor_frame,
                          'sensor_translation': translation, 'sensor_rotation': rotation,
                          'interpolation_enabled': interpolate, 'odom_topic': prefix + '/odometry'}],
             remappings=remappings['sync'],
             on_exit=Shutdown(reason='simulation cloud synchronizer exited')),
        Node(executable=str(executable), output='screen', additional_env=process_environment,
             parameters=[{'use_sim_time': True, 'config_path': str(config_path),
                          'rea_sync_enabled': True, 'rea_sync_extrinsic_validated': True,
                          'rea_sync_cloud_deskewed': True, 'rea_sync_world_frame': 'world',
                          'rea_sync_body_frame': 'base_link', 'rea_sync_sensor_offset': translation}],
             remappings=remappings['super'],
             on_exit=Shutdown(reason='SUPER exited')),
        Node(package='rea_super_sim_interlock', executable='command_interlock', output='screen',
             additional_env=process_environment,
             parameters=[{'use_sim_time': True, 'enabled': True, 'simulation_only_asserted': True,
                          'bounds_verified': True, 'run_id': run_id,
                          'command_value_limits_verified': value_limits_verified,
                          **dict(zip(value_names, command_values)),
                          'bounds_min': [float(v) for v in bounds_min],
                          'bounds_max': [float(v) for v in bounds_max], 'clearance': clearance,
                          'command_topic': prefix + '/planning/pos_cmd',
                          'trajectory_topic': prefix + '/planning/poly_traj',
                          'map_topic': prefix + '/map/snapshot3d', 'health_topic': prefix + '/health'}],
             remappings=[('/rea/sim/interlock_status', prefix + '/interlock_status')],
             on_exit=Shutdown(reason='simulation command interlock exited')),
    ]
    if enable_tf:
        actions.append(Node(
            package='rea_super_sim_tf', executable='ground_truth_tf', output='screen',
            additional_env=process_environment,
            parameters=[{'use_sim_time': True, 'enable_debug_tf': True,
                         'ground_truth_asserted': True, 'mounts_asserted': True,
                         'lidar_frame': sensor_frame, 'camera_optical_frame': optical_frame,
                         'lidar_translation': translation, 'lidar_rotation': rotation,
                         'camera_translation': camera_translation, 'camera_mount_rotation': camera_rotation,
                         'odometry_topic': prefix + '/odometry'}],
            remappings=[('/rea/sim/tf_status', prefix + '/tf_status')],
            on_exit=Shutdown(reason='simulation TF publisher exited')))
    if enable_gui:
        actions.extend([
            Node(package='rea_super_operator', executable='camera_view', output='screen',
                 additional_env=process_environment,
                 parameters=[{'use_sim_time': True, 'image_topic': '/rea/camera/image',
                              'selection_topic': prefix + '/pixel_selection'}],
                 on_exit=Shutdown(reason='camera viewer exited')),
            Node(package='rea_super_camera', executable='camera_candidate', output='screen',
                 additional_env=process_environment,
                 parameters=[{'use_sim_time': True, 'rectified_verified': True,
                              'deskewed_verified': True, 'camera_pose_verified': True,
                              'selection_topic': prefix + '/pixel_selection',
                              'camera_info_topic': '/rea/camera/camera_info',
                              'cloud_topic': prefix + '/sync_cloud'}],
                 remappings=[('/rea/camera/unvalidated_candidate', prefix + '/camera/unvalidated_candidate'),
                             ('/rea/camera/candidate_status', prefix + '/camera/candidate_status')],
                 on_exit=Shutdown(reason='camera candidate node exited')),
        ])
    return actions


def generate_launch_description():
    args = [
        ('world', ''), ('run_id', 'rea_sim_' + secrets.token_hex(8)),
        ('gz_args', '-r -s --headless-rendering'), ('simulation_ros_domain', ''),
        ('enable_experiment', 'false'), ('sensor_frame', ''),
        ('super_config_directory', ''), ('super_config_name', ''),
        ('ground_truth_asserted', 'false'), ('instantaneous_asserted', 'false'),
        ('extrinsic_asserted', 'false'), ('super_build_verified', 'false'),
        ('configuration_reviewed', 'false'), ('interpolation_enabled', 'false'),
        ('interpolation_verified', 'false'),
        ('interlock_bounds_verified', 'false'), ('interlock_bounds_min', ''),
        ('interlock_bounds_max', ''), ('interlock_clearance', ''),
        ('command_value_limits_verified', 'false'),
        ('command_position_tolerance', '-1.0'), ('command_velocity_tolerance', '-1.0'),
        ('command_acceleration_tolerance', '-1.0'), ('command_jerk_tolerance', '-1.0'),
        ('command_sample_delay_bound', '-1.0'), ('command_yaw_tolerance', '-1.0'),
        ('command_yaw_rate_tolerance', '-1.0'),
        ('enable_sim_tf', 'false'), ('enable_camera_gui', 'false'),
        ('camera_optical_frame', ''), ('camera_pose_asserted', 'false'),
        ('camera_calibration_asserted', 'false'), ('camera_rectified_asserted', 'false'),
    ]
    return LaunchDescription([DeclareLaunchArgument(name, default_value=value) for name, value in args]
                             + [OpaqueFunction(function=make_actions)])
