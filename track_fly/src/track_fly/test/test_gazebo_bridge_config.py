from pathlib import Path

import pytest


def test_gazebo_bridge_directions_and_message_types():
    yaml = pytest.importorskip('yaml')
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / 'config/gazebo_bridges.yaml').read_text())
    entries = {item['gz_topic_name']: item for item in config}
    assert len(entries) == len(config)
    assert all(item['direction'] in ('ROS_TO_GZ', 'GZ_TO_ROS') for item in config)
    assert {topic for topic, item in entries.items() if item['direction'] == 'ROS_TO_GZ'} == {
        '/track_fly/drone/cmd_vel'}
    cmd = entries['/track_fly/drone/cmd_vel']
    assert (cmd['ros_type_name'], cmd['gz_type_name']) == ('geometry_msgs/msg/Twist', 'gz.msgs.Twist')
    for topic in ('/track_fly/rgbd/image', '/track_fly/rgbd/depth_image'):
        item = entries[topic]
        assert (item['direction'], item['ros_type_name'], item['gz_type_name']) == (
            'GZ_TO_ROS', 'sensor_msgs/msg/Image', 'gz.msgs.Image')
    assert entries['/clock']['direction'] == 'GZ_TO_ROS'
    lidar = entries['/track_fly/lidar/points']
    assert (lidar['direction'], lidar['ros_type_name'], lidar['gz_type_name']) == (
        'GZ_TO_ROS', 'sensor_msgs/msg/PointCloud2', 'gz.msgs.PointCloudPacked')
    # The sensors appear under external-driver names, never under Track Fly's own.
    assert lidar['ros_topic_name'] == '/sim/livox/lidar'
    assert entries['/track_fly/rgbd/image']['ros_topic_name'] == '/sim/camera/color/image_raw'


def test_the_persons_true_pose_is_read_by_the_recorder_only():
    root = Path(__file__).resolve().parents[1]
    for path in sorted((root/'track_fly').glob('*.py'))+sorted((root/'launch').glob('*.py')):
        assert 'evaluation/actor_pose' not in path.read_text(), path.name
