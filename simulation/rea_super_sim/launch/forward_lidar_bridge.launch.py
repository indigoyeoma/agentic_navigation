"""Bridge only the optional simulated forward lidar for diagnostic comparisons."""
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(package='ros_gz_bridge', executable='parameter_bridge',
             arguments=['/rea/forward_lidar/scan/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked'],
             remappings=[('/rea/forward_lidar/scan/points', '/rea/forward_lidar/points')],
             output='screen'),
    ])
