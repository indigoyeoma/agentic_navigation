"""Optional Gazebo-to-ROS ground-truth odometry bridge for diagnostics."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent
from launch.conditions import IfCondition
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    gz_topic = LaunchConfiguration('gz_odom_topic')
    ros_topic = LaunchConfiguration('ros_odom_topic')
    return LaunchDescription([
        DeclareLaunchArgument('gz_odom_topic', default_value='/model/provisional_hexarotor/odometry'),
        DeclareLaunchArgument('ros_odom_topic', default_value='/rea/sim/odometry'),
        DeclareLaunchArgument('shutdown_on_exit', default_value='false'),
        Node(package='ros_gz_bridge', executable='parameter_bridge',
             arguments=[[gz_topic, '@nav_msgs/msg/Odometry[gz.msgs.Odometry']],
             remappings=[(gz_topic, ros_topic)], output='screen',
             on_exit=[EmitEvent(event=Shutdown(reason='ground truth bridge exited'),
                                condition=IfCondition(LaunchConfiguration('shutdown_on_exit')))]),
    ])
