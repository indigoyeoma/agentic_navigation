"""The live MID-360 into the C++ adapter (voxel cloud, voxel world), on an isolated domain.

    ROS_DOMAIN_ID=96 ros2 launch scripts/native_drivers/live_lidar.launch.py [source:=native|console] [backend:=cuda]
        [voxel_m:=0.25] [world_radius_m:=25] [world_ttl_s:=0 (latest scan only)] [world_min_hits:=1]
        [band_below_m:=0.30] [band_above_m:=0.30] (2D flight band: /track_fly/lidar/flight_band, _grid)

source:=native   the C++ mid360_driver (passive: it only listens) and the adapter in one process. Needs the LiDAR to
                 itself: the console's Livox driver must not be receiving (the sensor's data ports)
source:=console  the adapter alone on /livox/lidar, fed by cloud_relay.py with the console's own scans
                 (/mavros/livox/lidar on domain 0): the console keeps the LiDAR

The LiDAR test path without the rest of Track Fly (lidar_view.py --bench-pose gives the adapter a pose). The
console's own Livox driver must not be receiving: passive mode binds the sensor's data ports (56301, 56401).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode


def _setup(context):
    share = get_package_share_directory('track_fly')
    arg = context.launch_configurations.__getitem__
    intra = [{'use_intra_process_comms': True}]
    driver = {'mode': 'passive', 'config_path': os.path.join(share, 'config', 'mid360_config.json'),
              'cloud_topic': '/livox/lidar', 'imu_topic': '/livox/imu', 'clock': 'auto'}
    lidar = {'enabled': True, 'mounts_file': os.path.join(share, 'config', 'vehicle_mounts.yaml'),
             'cloud_topic': '/livox/lidar', 'backend': arg('backend'), 'voxel_m': float(arg('voxel_m')),
             'world_radius_m': float(arg('world_radius_m')), 'world_hz': float(arg('world_hz')),
             'world_voxel_m': float(arg('voxel_m')), 'world_ttl_s': float(arg('world_ttl_s')),
             'world_min_hits': int(arg('world_min_hits')),
             'band_below_m': float(arg('band_below_m')), 'band_above_m': float(arg('band_above_m'))}
    if arg('source') not in ('native', 'console'):
        raise ValueError('source must be native or console')
    nodes = [ComposableNode(package='track_fly_drivers', plugin='track_fly_drivers::LivoxAdapter', name='lidar',
                            namespace='track_fly', parameters=[lidar], extra_arguments=intra)]
    if arg('source') == 'native':
        nodes.insert(0, ComposableNode(package='track_fly_drivers', plugin='track_fly_drivers::Mid360Driver',
                                       name='livox_driver', namespace='track_fly', parameters=[driver],
                                       extra_arguments=intra))
    return [ComposableNodeContainer(
        name='lidar_container', namespace='track_fly', package='rclcpp_components',
        executable='component_container_mt', output='screen', composable_node_descriptions=nodes)]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument('source', default_value='native'),
                              DeclareLaunchArgument('backend', default_value='cuda'),
                              DeclareLaunchArgument('voxel_m', default_value='0.25'),
                              DeclareLaunchArgument('world_ttl_s', default_value='0.0'),   # 0: latest scan only
                              DeclareLaunchArgument('world_min_hits', default_value='1'),
                              DeclareLaunchArgument('world_radius_m', default_value='25.0'),
                              DeclareLaunchArgument('world_hz', default_value='10.0'),
                              # the 2D flight band: cubes within this far below / above the vehicle, onto XY
                              DeclareLaunchArgument('band_below_m', default_value='0.30'),
                              DeclareLaunchArgument('band_above_m', default_value='0.30'),
                              OpaqueFunction(function=_setup)])
