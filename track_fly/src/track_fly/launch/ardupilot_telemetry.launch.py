"""ArduPilot telemetry, read-only: MAVROS (telemetry plugins only) + Track Fly adapter.

    ros2 launch track_fly ardupilot_telemetry.launch.py                       # CubeOrange+ on USB
    ros2 launch track_fly ardupilot_telemetry.launch.py fcu_url:=tcp://127.0.0.1:5760   # SITL

Nothing started here can arm the vehicle, change its mode or send a setpoint.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = get_package_share_directory('track_fly')
    args = [
        DeclareLaunchArgument('fcu_url', default_value='/dev/ttyACM0:115200',
                              description='MAVLink endpoint of the flight controller'),
        DeclareLaunchArgument('gcs_url', default_value='',
                              description='optional MAVLink forward for a ground station, e.g. udp://@14550'),
        DeclareLaunchArgument('mavros_config', default_value=os.path.join(share, 'config', 'mavros_apm_telemetry.yaml')),
        DeclareLaunchArgument('mounts_file', default_value=os.path.join(share, 'config', 'vehicle_mounts.yaml')),
        DeclareLaunchArgument('min_odometry_rate_hz', default_value='8.0'),
        DeclareLaunchArgument('min_battery_fraction', default_value='0.2'),
    ]
    mavros = Node(
        package='mavros', executable='mavros_node', output='screen',   # root namespace: topics are /mavros/...
        parameters=[LaunchConfiguration('mavros_config'), {
            'fcu_url': LaunchConfiguration('fcu_url'),
            'gcs_url': LaunchConfiguration('gcs_url'),
            'fcu_protocol': 'v2.0',
        }])
    adapter = Node(
        package='track_fly', executable='ardupilot_adapter', name='ardupilot', namespace='track_fly',
        output='screen', parameters=[{
            'enabled': True, 'mavros_ns': '/mavros',
            'mounts_file': LaunchConfiguration('mounts_file'),
            'min_odometry_rate_hz': ParameterValue(LaunchConfiguration('min_odometry_rate_hz'), value_type=float),
            'min_battery_fraction': ParameterValue(LaunchConfiguration('min_battery_fraction'), value_type=float),
        }])
    return LaunchDescription([*args, mavros, adapter])
