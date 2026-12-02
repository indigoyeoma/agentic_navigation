"""Isolated, opt-in Gazebo control experiment; no real controller support."""
import os
from pathlib import Path
import re
import secrets
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            LogInfo, OpaqueFunction, SetEnvironmentVariable, Shutdown)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def validate_run(run_id, enabled, domain, world, guarded='false'):
    """Validate explicit simulation-only inputs before starting processes."""
    if not re.fullmatch(r'rea_sim_[0-9a-f]{16}', run_id):
        raise ValueError('run_id must match rea_sim_ followed by 16 lowercase hex digits')
    if enabled not in ('true', 'false'):
        raise ValueError('enable_sim_control must be true or false')
    if guarded not in ('true', 'false'):
        raise ValueError('guarded_commands must be true or false')
    world_path = Path(world)
    if not world_path.is_absolute() or not world_path.is_file():
        raise ValueError('world must be an absolute path to a generated SDF file')
    if enabled == 'true':
        if not domain.isdecimal() or not 0 <= int(domain) <= 101:
            raise ValueError('simulation_ros_domain must be explicitly set to an integer in 0..101')
        root = ET.parse(world_path).getroot()
        controller = root.find("./world/model[@name='provisional_hexarotor']/plugin[@name='gz::sim::systems::MulticopterVelocityControl']")
        if controller is None or controller.findtext('robotNamespace') != 'rea_sim' or controller.findtext('commandSubTopic') != 'command/twist':
            raise ValueError('world must contain the expected provisional Gazebo controller and topic')


def make_actions(context):
    share = get_package_share_directory('rea_super_sim')
    run_id = LaunchConfiguration('run_id').perform(context)
    enabled = LaunchConfiguration('enable_sim_control').perform(context).lower()
    domain = LaunchConfiguration('simulation_ros_domain').perform(context)
    world = LaunchConfiguration('world').perform(context)
    guarded = LaunchConfiguration('guarded_commands').perform(context).lower()
    validate_run(run_id, enabled, domain, world, guarded)
    actions = [SetEnvironmentVariable('GZ_PARTITION', run_id)]
    if enabled == 'true':
        actions.extend([
            SetEnvironmentVariable('ROS_DOMAIN_ID', domain),
            SetEnvironmentVariable('ROS_LOCALHOST_ONLY', '1'),
        ])
    actions.extend([
        LogInfo(msg=f'Gazebo partition: {run_id}; simulation control: {enabled}'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'sensor_bench.launch.py')),
            launch_arguments={'world': world, 'gz_args': LaunchConfiguration('gz_args'),
                              'shutdown_on_exit': 'true'}.items()),
    ])
    if enabled == 'true':
        prefix = '/' + run_id
        command_topic = prefix + ('/guarded_pos_cmd' if guarded == 'true' else '/planning/pos_cmd')
        actions.extend([
            LogInfo(msg=f'SIMULATION ONLY: adapter input {command_topic}; heartbeat {prefix}/enable_heartbeat; odometry {prefix}/odometry'),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'ground_truth_odom_bridge.launch.py')),
                launch_arguments={'ros_odom_topic': prefix + '/odometry', 'shutdown_on_exit': 'true'}.items()),
            Node(package='rea_super_sim_adapter', executable='sim_velocity_adapter',
                 parameters=[{'use_sim_time': True, 'enable_sim_output': True}],
                 remappings=[('/planning/pos_cmd', command_topic),
                             ('/rea/sim/odometry', prefix + '/odometry'),
                             ('/rea/sim/enable_heartbeat', prefix + '/enable_heartbeat'),
                             ('/rea/sim/velocity_proposal', prefix + '/velocity_proposal')],
                 output='screen', on_exit=Shutdown(reason='simulation adapter exited')),
            Node(package='ros_gz_bridge', executable='parameter_bridge',
                 parameters=[{'config_file': os.path.join(share, 'config', 'sim_command_bridge.yaml')}],
                 remappings=[('/rea/sim/velocity_proposal', prefix + '/velocity_proposal')],
                 output='screen', on_exit=Shutdown(reason='simulation command bridge exited')),
        ])
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('world', description='Absolute path to the generated provisional hexarotor SDF'),
        DeclareLaunchArgument('gz_args', default_value='-r -s --headless-rendering'),
        DeclareLaunchArgument('run_id', default_value='rea_sim_' + secrets.token_hex(8)),
        DeclareLaunchArgument('enable_sim_control', default_value='false'),
        DeclareLaunchArgument('guarded_commands', default_value='false'),
        DeclareLaunchArgument('simulation_ros_domain', default_value=''),
        OpaqueFunction(function=make_actions),
    ])
