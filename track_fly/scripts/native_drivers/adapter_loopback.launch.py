"""The LiDAR path of shadow.launch.py on loopback (no hardware): mid360_driver (passive, 127.0.0.1) and the
Livox adapter, native (one process, intra-process; backend:=cuda|cpu|auto) or Python (two processes).
Started by run_adapter_loopback.sh with mid360_emulator.py and adapter_probe.py."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode


def _setup(context):
    adapter = context.launch_configurations['adapter']
    backend = context.launch_configurations['backend']
    share = get_package_share_directory('track_fly')
    driver = {'mode': 'passive', 'host_ip': '127.0.0.1', 'point_port': 57301, 'imu_port': 57401,
              'cloud_topic': '/livox/lidar', 'imu_topic': '/livox/imu', 'clock': 'auto'}
    lidar = {'enabled': True, 'mounts_file': os.path.join(share, 'config', 'vehicle_mounts.yaml'),
             'cloud_topic': '/livox/lidar'}
    if adapter == 'native':
        intra = [{'use_intra_process_comms': True}]
        return [ComposableNodeContainer(
            name='lidar_container', namespace='track_fly', package='rclcpp_components',
            executable='component_container_mt', output='screen', composable_node_descriptions=[
                ComposableNode(package='track_fly_drivers', plugin='track_fly_drivers::Mid360Driver',
                               name='livox_driver', namespace='track_fly', parameters=[driver], extra_arguments=intra),
                ComposableNode(package='track_fly_drivers', plugin='track_fly_drivers::LivoxAdapter',
                               name='lidar', namespace='track_fly', parameters=[{**lidar, 'backend': backend}],
                               extra_arguments=intra)])]
    return [Node(package='track_fly_drivers', executable='mid360_driver', name='livox_driver', namespace='track_fly',
                 output='screen', parameters=[driver]),
            Node(package='track_fly', executable='livox_adapter', name='lidar', namespace='track_fly', output='screen',
                 parameters=[lidar])]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument('adapter', default_value='native'),
                              DeclareLaunchArgument('backend', default_value='cuda'),
                              OpaqueFunction(function=_setup)])
