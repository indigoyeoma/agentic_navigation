"""Launch a stationary sensor fixture; no flight or planning is provided."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('rea_super_sim')
    gz_share = get_package_share_directory('ros_gz_sim')
    return LaunchDescription([
        DeclareLaunchArgument('world', default_value=os.path.join(share, 'worlds', 'sensor_bench.sdf')),
        DeclareLaunchArgument('gz_args', default_value='-r -s --headless-rendering'),
        DeclareLaunchArgument('shutdown_on_exit', default_value='false'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(gz_share, 'launch', 'gz_sim.launch.py')),
            launch_arguments={'gz_args': [LaunchConfiguration('gz_args'), ' ', LaunchConfiguration('world')],
                              'on_exit_shutdown': LaunchConfiguration('shutdown_on_exit')}.items(),
        ),
        Node(package='ros_gz_bridge', executable='parameter_bridge',
             parameters=[{'config_file': PathJoinSubstitution([share, 'config', 'bridge.yaml'])}],
             output='screen', on_exit=[EmitEvent(event=Shutdown(reason='sensor bridge exited'),
                                                  condition=IfCondition(LaunchConfiguration('shutdown_on_exit')))]),
    ])
