from setuptools import find_packages, setup
from glob import glob

package_name = 'track_fly'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml') + glob('config/*.json') + glob('config/*.parm') + glob('config/*.xml')),
    ],
    install_requires=['setuptools', 'numpy>=1.22,<3'],
    zip_safe=True,
    maintainer='Track Fly maintainers',
    maintainer_email='maintainers@example.org',
    description='Building blocks for calibrated person following and obstacle avoidance',
    license='License not specified',
    tests_require=['pytest'],
    entry_points={'console_scripts': [
        'rgbd_read_only = track_fly.ros_rgbd:main',
        'onnx_detector = track_fly.ros_detector:main',
        'person_tracker = track_fly.ros_tracker:main',
        'cloud_read_only = track_fly.ros_cloud_read_only:main',
        'gazebo_pose_adapter = track_fly.ros_gazebo_pose:main',
        'ardupilot_adapter = track_fly.ros_ardupilot:main',
        'camera_publisher = track_fly.ros_realsense:main',
        'livox_adapter = track_fly.ros_livox:main',
        # LiDAR-inertial odometry: FAST-LIO2's output as a vehicle pose (docs/lio.md).
        'lio_adapter = track_fly.ros_lio:main',
        'super_follow = track_fly.ros_super_follow:main',
        'dashboard = track_fly.ros_dashboard:main',
        'mono_read_only = track_fly.ros_mono:main',
        'bench_vehicle = track_fly.ros_bench:vehicle_main',
        'bench_lidar = track_fly.ros_bench:lidar_main',
        # The lab console (~/console): read-only link, pre-flight check, recording replay, mounts.
        'console_link = track_fly.ros_console_link:main',
        'console_check = track_fly.ros_console_link:check_main',
        'console_replay = track_fly.ros_console_replay:main',
        'estimate_mounts = track_fly.ros_mount_estimate:main',
    ]},
)
