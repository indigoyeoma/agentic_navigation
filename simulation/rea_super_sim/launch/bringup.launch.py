"""Launch the provisional sensor bench with optional observation tools."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('rea_super_sim')
    return LaunchDescription([
        DeclareLaunchArgument('world', default_value=os.path.join(share, 'worlds', 'sensor_bench.sdf')),
        DeclareLaunchArgument('gz_args', default_value='-r -s --headless-rendering'),
        DeclareLaunchArgument('operator', default_value='false'),
        DeclareLaunchArgument('health_monitor', default_value='false'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'sensor_bench.launch.py')),
            launch_arguments={'world': LaunchConfiguration('world'),
                              'gz_args': LaunchConfiguration('gz_args')}.items()),
        Node(package='rea_super_operator', executable='camera_view',
             condition=IfCondition(LaunchConfiguration('operator')),
             parameters=[{'use_sim_time': True}], output='screen'),
        Node(package='rea_super_safety', executable='health_monitor',
             condition=IfCondition(LaunchConfiguration('health_monitor')),
             parameters=[{'use_sim_time': True}], output='screen'),
    ])
