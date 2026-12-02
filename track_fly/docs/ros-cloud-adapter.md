# Read-only point-cloud adapter

`cloud_read_only` is an opt-in experimental ROS 2 node. It accepts configured
`sensor_msgs/PointCloud2` and `nav_msgs/Odometry` topics, verifies source
timestamps and frame names, finds a nearby fresh odometry sample, and requests
TF from sensor to world at the **cloud timestamp** without latest-TF fallback.
It transforms XYZ coordinates and publishes the world-frame cloud and matched
odometry on separate private topics. A missing transform, stale or out-of-order
input, invalid odometry, malformed buffer, or lack of finite points drops the
observation. It supports float32 XYZ, row padding, both byte orders, and strips
other fields. The implementation caps clouds at 100,000 points and 32 MB;
the odometry cache contains at most 32 samples.

It starts disabled, with no sensor subscriptions or output publishers. Enabling
requires input topics, sensor/body/world frame names, and explicit
`registration_validated:=true` and `deskew_validated:=true` attestations. Those
flags do not perform calibration or deskew. A transform at one timestamp cannot
correct motion distortion within a LiDAR scan; input must already be deskewed in
the declared sensor frame. Odometry must already be expressed in the declared
world and body frames. The adapter verifies finite values and a unit orientation,
but does not establish localization accuracy or independent sensor health.

This is **not a SUPER bridge or an occupancy mapper**. Separate cloud and odometry
topics are not atomic: ROS/DDS does not guarantee their arrival order, and SUPER's
current ROG-Map callback uses its latest odometry. Do not route these outputs into
SUPER until timestamp association and sensor-origin/extrinsic treatment are
verified for the pinned SUPER revision. Point conversion drops per-point time,
intensity and other fields; it does not classify free space, validate rays,
assess 3-D trajectory clearance, or compensate for sensor offset in downstream
mapping. Clock resets require a restart. No PX4, planner or control command is
published. Synthetic tests verify frame transformation and rejection behavior;
real Livox configuration and recorded or live sensor data remain untested.
