"""Opt-in RGB person bridge: image detections -> calibrated person measurements.

Inputs are RGB, its CameraInfo, image detections and source-time camera pose.
There is no depth, actor-pose or Gazebo-world-geometry subscription.

Range comes from the feet ray on an explicit flat floor. Two opt-ins extend it
for people seen only in part (see ``monocular.py``): ``partial_view_ranging``
(head, height and width cues) and ``lidar_ranging``, which subscribes to the
world-frame LiDAR cloud and measures the range inside each box
(``lidar_ranging.py``). The LiDAR never detects or identifies anyone here; it
only measures how far away an RGB detection is.

``ground_topic`` (opt-in) replaces the fixed ``ground_z_m`` with the ground
height the LiDAR measures around the vehicle (``ground_estimate.py``) while that
is fresh: in the autopilot's frame the ground is not at z = 0 (landed height of
base_link, barometer drift), and every 0.1 m of floor error moves a feet-ray
range by about 6 % at 5 m. Each batch reports which floor it used.
"""
from collections import OrderedDict, deque
from copy import deepcopy
from dataclasses import asdict, replace
import json

from cv_bridge import CvBridge,CvBridgeError
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo,Image
from std_msgs.msg import String
from tf2_ros import Buffer,TransformException,TransformListener
from vision_msgs.msg import Detection2DArray

from .lidar_ranging import LidarRangingConfig,box_range,project_cloud
from .monocular import MonocularConfig,monocular_measurement
from .ros_rgbd import AwaitingCameraInfo,CameraInfoHistory,camera_from_info,parse_detections,stamp_ns
from .types import RigidTransform,valid_frame,valid_ns


class MonoReadOnly(Node):
    def __init__(self):
        super().__init__('track_fly_mono_read_only')
        self.declare_parameter('enabled',False)
        self.declare_parameter('calibration_validated',False)
        self.declare_parameter('flat_ground_assumed',False)
        self.declare_parameter('allow_top_crop',False)
        for name in ('rgb_topic','camera_info_topic','detections_topic','world_frame'):
            self.declare_parameter(name,'')
        self.declare_parameter('ground_z_m',0.)
        self.declare_parameter('torso_height_m',1.)
        self.declare_parameter('person_label','person')
        # People seen only in part (opt-in; monocular.py).
        self.declare_parameter('partial_view_ranging',False)
        self.declare_parameter('appearance_parts',False)
        self.declare_parameter('person_height_m',1.70)
        self.declare_parameter('person_width_m',.50)
        # Range measured by the LiDAR inside each box (opt-in; lidar_ranging.py).
        self.declare_parameter('lidar_ranging',False)
        self.declare_parameter('lidar_cloud_topic','/track_fly/lidar/world_cloud')
        self.declare_parameter('lidar_window_s',.2)
        # Ground height measured by the LiDAR ('' = always ground_z_m).
        self.declare_parameter('ground_topic','')
        self.declare_parameter('ground_max_age_s',2.)
        self._active=self.get_parameter('enabled').value is True
        if not self._active:
            self.get_logger().info('Monocular person bridge disabled; no data interfaces created')
            return
        if (self.get_parameter('calibration_validated').value is not True or
                self.get_parameter('flat_ground_assumed').value is not True):
            raise ValueError('explicit camera calibration and flat-ground assumption are required')
        topics={name:self.get_parameter(name).value for name in
                ('rgb_topic','camera_info_topic','detections_topic','world_frame')}
        if not all(isinstance(v,str) and v for v in topics.values()) or not valid_frame(topics['world_frame']):
            raise ValueError('RGB, CameraInfo, detections and world frame must be configured')
        self.world=topics['world_frame'];self.label=self.get_parameter('person_label').value
        value=lambda name:self.get_parameter(name).value
        self.config=MonocularConfig(ground_z_m=value('ground_z_m'),
                                   torso_height_m=value('torso_height_m'),
                                   allow_top_crop=value('allow_top_crop'),
                                   partial_view_ranging=value('partial_view_ranging'),
                                   appearance_parts=value('appearance_parts'),
                                   person_height_m=float(value('person_height_m')),
                                   person_width_m=float(value('person_width_m')))
        self.lidar_config=LidarRangingConfig()
        self.lidar_window_ns=round(float(value('lidar_window_s'))*1e9)
        if not 0<self.lidar_window_ns<=500_000_000:
            raise ValueError('lidar_window_s must be within (0, 0.5] s')
        self.clouds=deque(maxlen=6)              # (stamp_ns, float32 world xyz)
        self.lidar_stats={'clouds':0,'used_clouds':0,'ranged':0,'last_status':None}
        self.bridge=CvBridge();self.images=OrderedDict();self.info_history=CameraInfoHistory(12)
        self.buffer=Buffer(node=self);self.listener=TransformListener(self.buffer,self,spin_thread=False)
        self.pending=None;self.last_detection_stamp=self.last_rgb_stamp=self.last_retry_now=0
        self.pub=self.create_publisher(String,'~/measurements',1)
        self.create_subscription(Image,topics['rgb_topic'],self.on_rgb,qos_profile_sensor_data)
        self.create_subscription(CameraInfo,topics['camera_info_topic'],self.on_info,qos_profile_sensor_data)
        self.create_subscription(Detection2DArray,topics['detections_topic'],self.on_detection,3)
        if value('lidar_ranging') is True:
            from sensor_msgs.msg import PointCloud2
            self.create_subscription(PointCloud2,value('lidar_cloud_topic'),self.on_cloud,qos_profile_sensor_data)
        self.ground=None                          # (stamp_ns, z) of the latest LiDAR ground height
        self.ground_max_age_ns=round(float(value('ground_max_age_s'))*1e9)
        if not 0<self.ground_max_age_ns<=10_000_000_000:
            raise ValueError('ground_max_age_s must be within (0, 10] s')
        if value('ground_topic'):
            self.create_subscription(String,value('ground_topic'),self.on_ground,5)
        self.create_timer(.01,self.on_retry)

    def reject(self,exc):
        self.get_logger().warning(f'monocular observation rejected: {exc}')

    def on_rgb(self,msg):
        try:
            source=stamp_ns(msg.header.stamp)
            if not valid_frame(msg.header.frame_id) or not 0<msg.width<=1920 or not 0<msg.height<=1080:
                raise ValueError('invalid or oversized RGB source')
            if source<=self.last_rgb_stamp:
                raise ValueError('replayed or reversed RGB source')
            self.images[source]=(msg.header.frame_id,self.bridge.imgmsg_to_cv2(msg,desired_encoding='rgb8'))
            self.last_rgb_stamp=source
            while len(self.images)>8:self.images.popitem(last=False)
        except (ValueError,CvBridgeError) as exc:self.reject(exc)

    def on_cloud(self,msg):
        """Keep the last few world-frame clouds for ranging the next detections."""
        try:
            if msg.header.frame_id!=self.world:
                raise ValueError(f'LiDAR cloud frame {msg.header.frame_id!r} is not {self.world!r}')
            from .livox_cloud import CloudLayout,parse_points
            layout=CloudLayout(int(msg.width),int(msg.height),int(msg.point_step),int(msg.row_step),
                               bool(msg.is_bigendian),
                               tuple((f.name,int(f.offset),int(f.datatype),int(f.count)) for f in msg.fields))
            points,_=parse_points(msg.data,layout)
            self.clouds.append((stamp_ns(msg.header.stamp),points))
            self.lidar_stats['clouds']+=1
        except ValueError as exc:self.reject(exc)

    def on_ground(self,msg):
        from .ground_estimate import parse_ground_message
        try:
            data=json.loads(msg.data)
            z=parse_ground_message(msg.data,self.get_clock().now().nanoseconds,max_age_ns=self.ground_max_age_ns)
        except (ValueError,TypeError):
            return
        if z is not None and data.get('frame',self.world)==self.world:
            self.ground=(int(data['stamp_ns']),z)

    def _floor(self,source):
        """``(config, source name)`` for an image: the LiDAR ground while fresh, else the parameter."""
        ground=getattr(self,'ground',None)
        if ground is not None and abs(source-ground[0])<=getattr(self,'ground_max_age_ns',2_000_000_000):
            return replace(self.config,ground_z_m=ground[1]),'lidar'
        return self.config,'parameter'

    def _lidar_points(self,source):
        """World points from the clouds within the window around the image, and the largest offset."""
        chosen=[(stamp,points) for stamp,points in self.clouds if abs(stamp-source)<=self.lidar_window_ns]
        if not chosen:
            return None,0.
        import numpy as np
        return (np.concatenate([points for _,points in chosen]),
                max(abs(stamp-source) for stamp,_ in chosen)*1e-9)

    def on_info(self,msg):
        try:self.info_history.add(msg)
        except ValueError as exc:self.reject(exc)

    def on_detection(self,msg):
        try:
            source=stamp_ns(msg.header.stamp);now=self.get_clock().now().nanoseconds
            if (not valid_frame(msg.header.frame_id) or source<=self.last_detection_stamp or not valid_ns(now) or
                    not -100_000_000<=now-source<=self.config.max_age_ns):
                raise ValueError('stale, replayed or invalid detection source')
            parse_detections(msg,self.label)
            self.pending=deepcopy(msg);self.last_detection_stamp=source
            self.on_retry()
        except (ValueError,CvBridgeError) as exc:self.reject(exc)

    def _process_detection(self,msg,now):
        source=stamp_ns(msg.header.stamp)
        if source not in self.images:raise AwaitingCameraInfo('awaiting exact RGB source')
        frame,image=self.images[source]
        if frame!=msg.header.frame_id:raise ValueError('RGB and detection frames differ')
        info=self.info_history.match(source,frame,50_000_000,now)
        camera=camera_from_info(info)
        tf=self.buffer.lookup_transform(self.world,frame,Time.from_msg(msg.header.stamp),timeout=Duration(seconds=0))
        if tf.header.frame_id!=self.world or tf.child_frame_id!=frame or stamp_ns(tf.header.stamp)!=source:
            raise ValueError('monocular projection requires the exact RGB-source camera transform')
        p,q=tf.transform.translation,tf.transform.rotation
        pose=RigidTransform((p.x,p.y,p.z),(q.x,q.y,q.z,q.w))
        detections=parse_detections(msg,self.label).detections
        config,floor_source=MonoReadOnly._floor(self,source)
        lidar_ranges=[None]*len(detections)
        lidar_status=[]
        clouds=getattr(self,'clouds',None)          # absent: no LiDAR ranging configured
        points,offset=MonoReadOnly._lidar_points(self,source) if clouds and detections else (None,0.)
        stats=getattr(self,'lidar_stats',{})
        if points is not None:
            stats['used_clouds']=stats.get('used_clouds',0)+1
            projected=project_cloud(points,camera,pose,max_range_m=self.lidar_config.max_range_m)
            for index,detection in enumerate(detections):
                lidar_ranges[index],why=box_range(projected,detection.box,camera,pose,
                    ground_z_m=config.ground_z_m,clip_margin_px=config.clip_margin_px,
                    time_offset_s=offset,config=self.lidar_config)
                lidar_status.append(why)
                stats['ranged']=stats.get('ranged',0)+(lidar_ranges[index] is not None)
            stats['last_status']=lidar_status[-1] if lidar_status else None
        results=[monocular_measurement(d.box,camera,pose,stamp_ns=source,now_ns=now,
            transform_stamp_ns=source,image=image,confidence=d.confidence,detector_id=d.detector_id,
            frame=self.world,calibration_validated=True,flat_ground_assumed=True,config=config,
            lidar_range=lidar_ranges[index])
            for index,d in enumerate(detections)]
        multi=config.partial_view_ranging or points is not None
        out=String(data=json.dumps({'schema':'track_fly.measurements.v1','stamp_ns':source,'frame':self.world,
            'observation_source':'rgb_ground_plane','observation_stamp_ns':source,'depth_stamp_ns':None,
            'range_assumption':'multi_cue' if multi else 'flat_ground_foot_ray',
            'assumed_ground_z_m':config.ground_z_m,'ground_source':floor_source,
            'torso_reference_height_m':config.torso_height_m,
            'geometry_status':[result.geometry_status for result in results],
            'range_sources':[result.measurement.range_source for result in results],
            'lidar_ranging':{'clouds_in_window':points is not None,'box_status':lidar_status,**stats},
            'measurements':[asdict(result.measurement) for result in results]},allow_nan=False))
        self.pub.publish(out)

    def on_retry(self):
        now=self.get_clock().now().nanoseconds
        if now<self.last_retry_now:
            self.pending=None;self.images.clear();self.info_history=CameraInfoHistory(12)
            self.last_detection_stamp=self.last_rgb_stamp=0
            self.reject(ValueError('RGB observation clock reversed; cached sources cleared'))
        self.last_retry_now=now
        msg=self.pending
        if msg is None:return
        try:
            source=stamp_ns(msg.header.stamp)
            if not valid_ns(now) or now<source:
                if valid_ns(now) and source-now>100_000_000:raise ValueError('source clock too far ahead')
                return
            if now-source>self.config.max_age_ns:raise ValueError('monocular observation expired while awaiting RGB/calibration/TF')
            self._process_detection(msg,now)
            self.pending=None
        except (AwaitingCameraInfo,TransformException):
            return
        except (ValueError,TypeError,CvBridgeError) as exc:
            self.pending=None;self.reject(exc)


def main(args=None):
    from .ros_runtime import run_node
    run_node(MonoReadOnly,args=args)
