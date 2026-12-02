"""Actual ROS message headers, bounded source ordering and RGB-only interfaces."""
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest
pytest.importorskip('rclpy')
from cv_bridge import CvBridge
from vision_msgs.msg import Detection2DArray

from track_fly.monocular import MonocularConfig
from track_fly.ros_mono import MonoReadOnly
from track_fly.ros_rgbd import CameraInfoHistory


def image(stamp=10**9,value=0):
    msg=CvBridge().cv2_to_imgmsg(np.full((480,640,3),value,np.uint8),'rgb8')
    msg.header.frame_id='camera_color_optical_frame'
    msg.header.stamp.sec,msg.header.stamp.nanosec=divmod(stamp,10**9)
    return msg


def test_actual_rgb_header_replay_cannot_replace_exact_source_pixels():
    errors=[]
    obj=SimpleNamespace(last_rgb_stamp=0,images=OrderedDict(),bridge=CvBridge(),reject=errors.append)
    MonoReadOnly.on_rgb(obj,image(value=20))
    assert obj.last_rgb_stamp==10**9 and obj.images[10**9][1][0,0,0]==20
    MonoReadOnly.on_rgb(obj,image(value=200))
    MonoReadOnly.on_rgb(obj,image(stamp=900_000_000,value=100))
    assert len(errors)==2 and obj.images[10**9][1][0,0,0]==20


def test_actual_detection_header_retry_and_stale_replay_are_bounded():
    errors,retries,processed=[],[],[]
    now=[1_100_000_000]
    obj=SimpleNamespace(last_detection_stamp=0,last_retry_now=0,config=MonocularConfig(),pending=None,
        label='person',reject=errors.append,on_retry=lambda:retries.append(True),
        get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=now[0])),
        _process_detection=lambda msg,current:processed.append((msg,current)))
    msg=Detection2DArray();msg.header=image().header
    MonoReadOnly.on_detection(obj,msg)
    assert obj.pending==msg and obj.last_detection_stamp==10**9 and retries==[True]
    MonoReadOnly.on_retry(obj)
    assert processed==[(msg,now[0])] and obj.pending is None
    MonoReadOnly.on_detection(obj,msg)
    old=Detection2DArray();old.header=image(800_000_000).header
    MonoReadOnly.on_detection(obj,old)
    assert len(errors)==2 and len(retries)==1


def test_retry_clock_reversal_clears_cached_sources():
    errors=[]
    obj=SimpleNamespace(last_retry_now=2_000_000_000,last_rgb_stamp=2_000_000_000,
        last_detection_stamp=2_000_000_000,pending=Detection2DArray(),images={10**9:None},
        info_history=CameraInfoHistory(12),reject=errors.append,
        get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=10**9)))
    MonoReadOnly.on_retry(obj)
    assert obj.pending is None and not obj.images
    assert obj.last_rgb_stamp==obj.last_detection_stamp==0 and errors


@pytest.mark.parametrize('allow_top_crop',[False,True])
def test_enabled_interfaces_require_ground_assumption_and_subscribe_to_no_depth_or_actor(allow_top_crop):
    import rclpy
    args=['--ros-args','-p','enabled:=true','-p','calibration_validated:=true',
          '-p','flat_ground_assumed:=true','-p','rgb_topic:=/mono_test/rgb',
          '-p','camera_info_topic:=/mono_test/camera_info','-p','detections_topic:=/mono_test/detections',
          '-p','world_frame:=world','-p','allow_top_crop:='+str(allow_top_crop).lower()]
    rclpy.init(args=args)
    node=MonoReadOnly()
    try:
        assert node.config.allow_top_crop is allow_top_crop
        subscriptions=node.get_subscriber_names_and_types_by_node(node.get_name(),node.get_namespace())
        types={kind for _,kinds in subscriptions for kind in kinds}
        assert {'sensor_msgs/msg/Image','sensor_msgs/msg/CameraInfo','vision_msgs/msg/Detection2DArray'}<=types
        assert not types&{'sensor_msgs/msg/PointCloud2','geometry_msgs/msg/PoseStamped','nav_msgs/msg/Odometry'}
        assert not any('depth' in name or 'actor' in name or 'lidar' in name for name,_ in subscriptions)
    finally:
        node.destroy_node();rclpy.shutdown()


def test_floor_comes_from_a_fresh_lidar_ground_height_and_falls_back_to_the_parameter():
    obj=SimpleNamespace(config=MonocularConfig(ground_z_m=0.),ground=(10**10,-.3),ground_max_age_ns=2*10**9)
    config,source=MonoReadOnly._floor(obj,10**10+5*10**8)
    assert source=='lidar' and config.ground_z_m==-.3 and obj.config.ground_z_m==0.
    config,source=MonoReadOnly._floor(obj,10**10+3*10**9)
    assert source=='parameter' and config.ground_z_m==0.
    obj.ground=None
    assert MonoReadOnly._floor(obj,10**10)[1]=='parameter'
