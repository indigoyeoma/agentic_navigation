"""Track Fly in shadow mode: see detection, tracking, the map and the proposed command live.

NOTHING STARTED HERE COMMANDS THE VEHICLE. The follower publishes the velocity
it would command on /track_fly/shadow/cmd_vel for display only.

    # On the drone: RealSense + Livox + ArduPilot (CubeOrange+ on USB)
    ros2 launch track_fly shadow.launch.py

    # Desk demo without hardware: recorded D435i frames, synthetic vehicle and LiDAR
    ros2 launch track_fly shadow.launch.py camera:=replay replay_dir:=/path/to/recording \
        vehicle:=bench lidar:=bench

    # On the drone, reading the lab console (~/console), which owns the D435i, the
    # MID-360 and MAVROS: one argument sets every topic and frame
    ros2 launch track_fly shadow.launch.py console:=live

    # Indoor bench test against the console's camera (no GPS pose, no LiDAR)
    ros2 launch track_fly shadow.launch.py console:=live vehicle:=bench bench_z:=1.0 lidar:=none

    # A console recording, replayed under /console_replay (never into /mavros)
    ros2 launch track_fly shadow.launch.py console:=replay console_bag:=~/console/data/bags/test_1

    # LiDAR-inertial odometry (FAST-LIO2) beside the autopilot's pose, compared with it on the dashboard
    ros2 launch track_fly shadow.launch.py console:=live lio:=shadow

    # No GPS (indoors): the LiDAR odometry is the vehicle pose. Keep the vehicle still while it starts
    ros2 launch track_fly shadow.launch.py console:=live vehicle:=lio

    # Sensors already running elsewhere, topic by topic
    ros2 launch track_fly shadow.launch.py camera:=external camera_ns:=/mavros/realsense \
        camera_frame:=realsense_color_optical_frame vehicle:=mavros_external

Then open http://<this-computer>:8097/ and click the person to follow.

Arguments
  console   none | live | replay                         (default none)
            live: camera, vehicle and LiDAR from the lab console under console_ns (/mavros), plus
            the console_link monitor (dashboard "Lab console" panel); with drivers:=native only the
            vehicle (MAVROS) comes from the console and the native drivers open the camera and LiDAR. replay: console_bag played by
            console_replay under /console_replay, with the bench vehicle unless the recording has the
            autopilot pose. Arguments given explicitly keep their values.
  console_ns, console_bag, console_replay_rate, console_replay_loop, console_dir
  drivers   python | native                              (default python)
            native: camera:=realsense uses track_fly_drivers' C++ realsense_driver (librealsense2) instead of
            camera_publisher, and lidar:=livox its C++ mid360_driver (Livox SDK2, or livox_mode:=passive)
            instead of livox_ros_driver2. Both need the device to themselves: the console's camera and
            LiDAR drivers must not run. Their topics never go under the console's /mavros namespace. See
            docs/native-drivers.md
  livox_mode    sdk | passive (drivers:=native): passive only listens to what the sensor streams
  lidar_clock   auto | mapped | sensor | arrival (drivers:=native): how point and IMU times are made
  lidar_adapter native | python                          (default native)
            native: track_fly_drivers' C++ livox_adapter_native (CUDA or CPU) instead of the Python
            livox_adapter: the same topics, parameters and status, the same cloud (test_native_adapter.py), at
            about 1/30 of the time per scan. With drivers:=native it runs in one process with mid360_driver,
            which hands it each scan without serialisation. See docs/native-drivers.md
  lidar_voxel_m  cube size of the native adapter's world cloud (default 0.25: one point per occupied 0.25 m cube,
            the mean of its points, within the max_range_m sphere around the LiDAR; 0: every point)
  lidar_backend cuda | auto | cpu (lidar_adapter native)  (default cuda: every scan on the GPU, the CPU when CUDA
            is unusable or fails. auto: per scan the faster of the two, measured while running; the GPU
            loses while the VLM servers keep it busy, ~5 ms a scan against 0.3-1 ms on the CPU)
  camera    realsense | replay | webcam | external       (default realsense)
  vehicle   ardupilot | mavros_external | bench | lio    (default ardupilot)
            lio: the pose comes from FAST-LIO2 on the MID-360 and its IMU alone (no GPS, compass or
            autopilot position needed); it starts at lio_start and needs a real LiDAR
  lio       off | shadow                                 (default off)
            shadow: FAST-LIO2 runs beside the vehicle pose above and the dashboard shows how far the two
            are apart; nothing uses the LiDAR odometry. Implied by vehicle:=lio. See docs/lio.md
  lio_imu_topic  the MID-360's IMU (default: the LiDAR topic with /lidar replaced by /imu)
  lio_start      "x,y,z,yaw_deg" of base_link when FAST-LIO2 starts, for vehicle:=lio or when no autopilot
                 pose arrives (default 0,0,0,0)
  lio_config     FAST-LIO2 parameter file (default: config/fast_lio_mid360.yaml)
  lio_voxel_m    size of the voxels FAST-LIO2 thins its scans and its map to (default 0.5, its outdoor
                 setting; 0.2 in a room, where surfaces are a few metres away: see docs/lio.md)
  lidar     livox | external | bench | none              (default livox)
  person_input  rgb | rgbd                               (default rgb: flat-ground range from the image)
  detector_backend  tensorrt | onnxruntime-cuda | onnxruntime-cpu   (default tensorrt)
  camera_frame  optical frame of an external camera driver (default: the mounts file's)
  lidar_topic, lidar_frame  topic and frame of an external Livox driver, e.g. /cpsl_uav_1/livox/lidar
            and cpsl_uav_1/livox_frame when the lab bringup runs with a namespace and tf_prefix
  tf_topics isolated | global   (default isolated: Track Fly's TF tree lives on /track_fly/tf,
            /track_fly/tf_static, so it cannot clash with other stacks on the same graph)
  partial_views  true | false   (default true: people seen only in part are ranged from the LiDAR inside
            their box, their head height or their apparent size, and tracked by direction when no range
            is possible; see monocular.py, lidar_ranging.py)
  search_window_s  how long a lost person is searched for (default 20, at most 20)
  lidar_deskew  true | false    (default true: each LiDAR point is moved with the vehicle pose at its own time,
            from the driver's per-point timestamps; false: one pose per scan, the earlier behaviour)
  lidar_ground  true | false    (default true: with a real LiDAR, the ground height it measures replaces ground_z_m
            for camera ranging and person shapes; false: always ground_z_m, the earlier behaviour)
  goal_source   person | external | both   (default person: SUPER flies to the viewpoint of the selected person.
            external: to the point another program sends on /track_fly/goal (track_fly.goal.v1 JSON, repeated
            at least every 2 s or the follower holds; dropped on an estimator reset; refused outside the
            geofence, its height clamped into min_altitude_m..max_altitude_m). The detector and the tracker still
            run (a person who is tracked is still kept out of), but no person is needed to move. both: external
            while a goal is held, the person otherwise. See docs/super.md)
  person_pipeline  true | false   (default true: the person detector (YOLO), its ranging node and the person tracker
            run. false: none of them is started, no person is followed or kept out of by Track Fly, and goal_source
            must be external: SUPER flies only to goals another program sends. Agentic Navigation starts Track Fly so,
            since 1 December 2026: YOLO belongs to yolo_fast_livo_UAV, Agentic Navigation is the agent's control only)
"""
import os
import tempfile

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, LogInfo, OpaqueFunction, SetEnvironmentVariable,
                            UnsetEnvironmentVariable)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node, SetParameter
from launch_ros.descriptions import ComposableNode

ARGUMENTS = {
    'camera': 'realsense', 'vehicle': 'ardupilot', 'lidar': 'livox', 'person_input': 'rgb',
    'camera_ns': '/camera/camera', 'replay_dir': '', 'replay_rate': '1.0',
    'webcam_device': '/dev/video0', 'webcam_hfov_deg': '78.0',
    'fcu_url': '/dev/ttyACM0:115200', 'gcs_url': '', 'mavros_ns': '/mavros',
    'livox_config': '', 'lidar_stamp_policy': 'auto', 'lidar_deskew': 'true', 'lidar_ground': 'true',
    'model_path': '',            # default: models/track_fly/yolov8n.onnx of an enclosing project, else ~/track_fly_ws/models
    'detector_backend': 'tensorrt', 'detector_confidence': '0.4',
    'mounts_file': '', 'calibration_validated': 'true', 'ground_z_m': '0.0',
    'standoff_m': '5.0', 'max_speed_m_s': '1.2', 'vehicle_radius_m': '0.75',
    'person_keepout_m': '2.0', 'nominal_height_m': '1.7', 'min_altitude_m': '0.5',
    'max_altitude_m': '6.0', 'geofence_radius_m': '30.0',
    'bench_z': '1.7', 'bench_orbit_radius_m': '0.0',
    'dashboard_port': '8097', 'camera_frame': '', 'tf_topics': 'isolated',
    'lidar_topic': '/livox/lidar', 'lidar_frame': '',
    # Native C++ sensor drivers (track_fly_drivers); see docs/native-drivers.md.
    'drivers': 'python', 'livox_mode': 'sdk', 'lidar_clock': 'auto',
    # The Livox adapter in C++ (CPU or CUDA); see docs/native-drivers.md.
    'lidar_adapter': 'native', 'lidar_backend': 'cuda', 'lidar_voxel_m': '0.25',
    # LiDAR-inertial odometry (FAST-LIO2); see docs/lio.md.
    'lio': 'off', 'lio_imu_topic': '', 'lio_start': '0,0,0,0', 'lio_config': '', 'lio_voxel_m': '0.5',
    # Following people seen only in part, and after they leave the camera view.
    # soft_lock: easier locking on again after the person was hidden (false = the strict identity rules).
    'soft_lock': 'true', 'partial_views': 'true', 'search_window_s': '20.0', 'search_speed_m_s': '0.6',
    # Where SUPER's goal comes from: the selected person (person), /track_fly/goal (external) or both.
    'goal_source': 'person',
    # Whether the person detector, its ranging and the tracker run at all (false: goal_source external only).
    'person_pipeline': 'true',
    # local: large shared memory, loopback only (everything on this computer)
    # network: large shared memory, all interfaces (sensors or viewers elsewhere)
    # none: leave the DDS configuration of the calling shell untouched
    'dds_profile': 'local',
    # Every node on /clock: only for the simulator, which runs this same launch file.
    'use_sim_time': 'false',
    # The lab console (see track_fly/console.py); read-only in every mode.
    'console': 'none', 'console_ns': '/mavros',
    'console_bag': os.path.expanduser('~/console/data/bags/test_1'),
    'console_replay_rate': '1.0', 'console_replay_loop': 'true',
    'console_dir': os.path.expanduser('~/console'),
}

# Mounts and stand-in height measured from the default console recording
# (estimate_mounts); a different recording keeps the given mounts_file.
REPLAY_CALIBRATION = {'test_1': ('console_test_1_mounts.yaml', '0.15')}


def default_model_path():
    """The person detector's ONNX model: the project's own copy when this package lives inside a project that keeps
    one in models/track_fly/ (Agentic_Navigation), otherwise Track Fly's stand-alone workspace."""
    here = os.path.realpath(__file__)
    for depth in range(2, 7):
        root = here
        for _ in range(depth):
            root = os.path.dirname(root)
        candidate = os.path.join(root, 'models', 'track_fly', 'yolov8n.onnx')
        if os.path.isfile(candidate):
            return candidate
    return os.path.expanduser('~/track_fly_ws/models/yolov8n.onnx')


def _resolve(context, share):
    """Launch arguments with the console preset applied to those left at their defaults."""
    from track_fly import console
    values = {name: LaunchConfiguration(name).perform(context) for name in ARGUMENTS}
    if not values['model_path']:
        values['model_path'] = default_model_path()
    mode = values['console']
    if mode not in console.MODES:
        raise ValueError('console must be none, live or replay')
    given = dict(values)
    values = console.apply_preset(values, ARGUMENTS, mode, values['console_ns'])
    notes = []
    if mode == 'live' and given['drivers'] == 'native':
        # Native drivers own the camera and the LiDAR (the console's drivers must be stopped); only the
        # autopilot link comes from the console. A sensor given explicitly (e.g. camera:=external) keeps it.
        for sensor, names in (('camera', ('camera', 'camera_ns', 'camera_frame')),
                              ('lidar', ('lidar', 'lidar_topic', 'lidar_frame'))):
            if given[sensor] == ARGUMENTS[sensor]:
                for name in names:
                    values[name] = given[name]
        notes.append('camera and LiDAR from Track Fly\'s native drivers, the autopilot from the console')
    if mode == 'replay':
        bag = os.path.expanduser(values['console_bag'])
        values['console_bag'] = bag
        recorded = console.bag_topics(bag)
        if values['vehicle'] == 'bench' and ARGUMENTS['vehicle'] == LaunchConfiguration('vehicle').perform(context):
            values['vehicle'] = console.replay_vehicle(recorded, values['console_ns'])
            if values['vehicle'] == 'mavros_external':
                values['mavros_ns'] = console.REPLAY_NS
        calibration = REPLAY_CALIBRATION.get(os.path.basename(os.path.normpath(bag)))
        if calibration and values['mounts_file'] == ARGUMENTS['mounts_file']:
            values['mounts_file'] = os.path.join(share, 'config', calibration[0])
            if values['bench_z'] == ARGUMENTS['bench_z']:
                values['bench_z'] = calibration[1]
            notes.append(f'mounts measured from this recording: {calibration[0]}, bench_z {values["bench_z"]}')
        elif values['mounts_file'] == ARGUMENTS['mounts_file']:
            notes.append('this recording has no measured mounts: run "ros2 run track_fly estimate_mounts --bag '
                         f'{bag} --out <file>" and pass mounts_file:=<file>')
    return values, notes


def _setup(context):
    share = get_package_share_directory('track_fly')
    values, console_notes = _resolve(context, share)
    value = values.__getitem__
    mounts = value('mounts_file') or os.path.join(share, 'config', 'vehicle_mounts.yaml')
    camera, vehicle, lidar, person_input = (value(n) for n in ('camera', 'vehicle', 'lidar', 'person_input'))
    if camera not in ('realsense', 'replay', 'webcam', 'external'):
        raise ValueError("camera must be realsense, replay, webcam or external")
    if vehicle not in ('ardupilot', 'mavros_external', 'bench', 'lio', 'external'):
        raise ValueError("vehicle must be ardupilot, mavros_external, bench, lio or external")
    if value('use_sim_time').lower() not in ('true', 'false'):
        raise ValueError("use_sim_time must be true or false")
    sim_time = value('use_sim_time').lower() == 'true'
    if value('lio') not in ('off', 'shadow'):
        raise ValueError("lio must be off or shadow (vehicle:=lio makes the LiDAR odometry the vehicle pose)")
    lio_mode = 'primary' if vehicle == 'lio' else value('lio')
    if lidar not in ('livox', 'external', 'bench', 'none'):
        raise ValueError("lidar must be livox, external, bench or none")
    if person_input not in ('rgb', 'rgbd'):
        raise ValueError("person_input must be rgb or rgbd")
    drivers = value('drivers')
    if drivers not in ('python', 'native'):
        raise ValueError("drivers must be python or native")
    if value('livox_mode') not in ('sdk', 'passive'):
        raise ValueError("livox_mode must be sdk or passive")
    if value('lidar_clock') not in ('auto', 'mapped', 'sensor', 'arrival'):
        raise ValueError("lidar_clock must be auto, mapped, sensor or arrival")
    native_camera = drivers == 'native' and camera == 'realsense'
    native_lidar = drivers == 'native' and lidar == 'livox'
    adapter = value('lidar_adapter')
    if adapter not in ('python', 'native'):
        raise ValueError("lidar_adapter must be native or python")
    if value('lidar_backend') not in ('auto', 'cpu', 'cuda'):
        raise ValueError("lidar_backend must be auto, cpu or cuda")
    native_adapter = adapter == 'native'
    driver_notes = []
    # A Track Fly driver publishes sensor data on Track Fly's own names, never under the console's
    # MAVROS namespace (where console:=live points camera_ns and lidar_topic).
    if native_camera and 'mavros' in values['camera_ns']:
        values['camera_ns'] = '/track_fly/camera'
        driver_notes.append('native camera on /track_fly/camera (not under the console namespace)')
    if native_lidar and 'mavros' in values['lidar_topic']:
        values['lidar_topic'] = '/track_fly/livox/lidar'
        driver_notes.append('native LiDAR on /track_fly/livox/lidar and /track_fly/livox/imu')
    if drivers == 'native' and not (native_camera or native_lidar):
        driver_notes.append(f'drivers:=native has no effect with camera:={camera} lidar:={lidar} '
                            '(it replaces camera:=realsense and lidar:=livox)')
    backend = value('detector_backend')
    if backend not in ('tensorrt', 'onnxruntime-cuda', 'onnxruntime-cpu'):
        raise ValueError("detector_backend must be tensorrt, onnxruntime-cuda or onnxruntime-cpu")
    if value('tf_topics') not in ('isolated', 'global'):
        raise ValueError("tf_topics must be isolated or global")
    if value('partial_views').lower() not in ('true', 'false'):
        raise ValueError("partial_views must be true or false")
    partial = value('partial_views').lower() == 'true'
    # Only a real LiDAR may range people or show person shapes: the bench LiDAR
    # ray-casts a synthetic scene that has nothing to do with the camera image.
    real_lidar = lidar in ('livox', 'external')
    if value('lidar_ground').lower() not in ('true', 'false'):
        raise ValueError("lidar_ground must be true or false")
    lidar_ground = real_lidar and value('lidar_ground').lower() == 'true'
    if lio_mode != 'off' and not real_lidar:
        raise ValueError('LiDAR odometry needs a real MID-360: lidar:=livox or lidar:=external '
                         '(the bench LiDAR has no IMU and moves with a scripted pose)')
    lio_start = lio_start_pose(value('lio_start'))
    lio_voxel = float(value('lio_voxel_m'))
    if not .1 <= lio_voxel <= 1.:
        raise ValueError('lio_voxel_m must be within 0.1..1.0 m')
    search_window = float(value('search_window_s'))
    if not 0 < search_window <= 120:
        raise ValueError('search_window_s must be within (0, 120] s')
    if value('goal_source') not in ('person', 'external', 'both'):
        raise ValueError('goal_source must be person, external or both')
    if value('person_pipeline').lower() not in ('true', 'false'):
        raise ValueError('person_pipeline must be true or false')
    person_pipeline = value('person_pipeline').lower() == 'true'
    if not person_pipeline and value('goal_source') != 'external':
        raise ValueError('person_pipeline:=false needs goal_source:=external (there is no person to fly to)')
    if value('soft_lock').lower() not in ('true', 'false'):
        raise ValueError('soft_lock must be true or false')
    soft_lock = partial and value('soft_lock').lower() == 'true'
    if soft_lock and value('search_window_s') == ARGUMENTS['search_window_s']:
        search_window = 120.
    import yaml
    from track_fly.mounts import load_mounts
    with open(mounts) as stream:
        mount_config = yaml.safe_load(stream)
    if value('camera_frame') or value('lidar_frame'):
        # An external driver names its frames itself; publish the mounts
        # under those names so message headers and TF agree.
        if value('camera_frame'):
            mount_config['camera']['frame'] = value('camera_frame')
        if value('lidar_frame'):
            mount_config['lidar']['frame'] = value('lidar_frame')
        handle, mounts = tempfile.mkstemp(prefix='track_fly_mounts_', suffix='.yaml')
        with os.fdopen(handle, 'w') as stream:
            yaml.safe_dump(mount_config, stream)
    loaded = load_mounts(mount_config)
    camera_frame, lidar_frame = loaded['camera'].frame, loaded['lidar'].frame
    camera_yaw_deg = float(mount_config['camera'].get('yaw_deg', 0.) or 0.)
    lidar_max_elevation = lidar_upper_elevation_deg(mount_config['lidar'])
    camera_ns = value('camera_ns').rstrip('/')
    rgb = camera_ns + '/color/image_raw'
    info = camera_ns + '/color/camera_info'
    depth = camera_ns + '/aligned_depth_to_color/image_raw'
    calibrated = value('calibration_validated').lower() == 'true'
    common = dict(namespace='track_fly', output='screen')
    if value('tf_topics') == 'isolated':
        common['remappings'] = [('/tf', '/track_fly/tf'), ('/tf_static', '/track_fly/tf_static')]
    actions = [LogInfo(msg='Track Fly SHADOW MODE: commands are displayed, never sent to the autopilot'),
               # numpy's OpenBLAS otherwise starts a busy-waiting thread per core in
               # every Python node: about four cores each, for small matrices only.
               SetEnvironmentVariable('OPENBLAS_NUM_THREADS', '1'),
               SetEnvironmentVariable('OMP_NUM_THREADS', '1')]
    if sim_time:
        actions.insert(0, SetParameter(name='use_sim_time', value=True))
    profile = value('dds_profile')
    if profile not in ('local', 'network', 'none'):
        raise ValueError("dds_profile must be local, network or none")
    if profile == 'local' and (camera == 'external' or vehicle == 'mavros_external' or lidar == 'external'):
        profile = 'network'        # an external source may live in another container or computer
    if profile != 'none':
        # ROS 2 Humble's default transports drop megabyte-sized images under
        # load; see the comment in the profile. ROS_LOCALHOST_ONLY would add a
        # second, default-sized transport set, so it is cleared for these nodes.
        actions += [SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE',
                                           os.path.join(share, 'config', f'fastdds_{profile}_large.xml')),
                    UnsetEnvironmentVariable('ROS_LOCALHOST_ONLY')]

    # ---- camera -------------------------------------------------------------
    actions += [LogInfo(msg=f'Track Fly drivers: {note}') for note in driver_notes]
    if native_camera:
        actions.append(Node(package='track_fly_drivers', executable='realsense_driver', name='camera', **common,
                            parameters=[{'camera_ns': camera_ns, 'frame_id': camera_frame,
                                         'depth': person_input == 'rgbd'}]))
    elif camera != 'external':
        actions.append(Node(package='track_fly', executable='camera_publisher', name='camera', **common,
                            parameters=[{'enabled': True, 'source': camera, 'camera_ns': camera_ns,
                                         'frame_id': camera_frame,
                                         'depth': person_input == 'rgbd' or camera == 'replay',
                                         'replay_dir': value('replay_dir'),
                                         'replay_rate': float(value('replay_rate')),
                                         'webcam_device': value('webcam_device'),
                                         'webcam_hfov_deg': float(value('webcam_hfov_deg'))}]))

    # ---- vehicle state ------------------------------------------------------
    if vehicle == 'external':
        pass          # something else publishes /track_fly/vehicle/odometry, status and TF (the simulator)
    elif vehicle == 'lio':
        pass          # lio_adapter (below, with FAST-LIO) publishes the vehicle pose, status and TF
    elif vehicle == 'bench':
        actions.append(Node(package='track_fly', executable='bench_vehicle', name='bench_vehicle', **common,
                            parameters=[{'enabled': True, 'mounts_file': mounts, 'z': float(value('bench_z')),
                                         'orbit_radius_m': float(value('bench_orbit_radius_m'))}]))
    else:
        if vehicle == 'ardupilot':
            actions.append(Node(package='mavros', executable='mavros_node', output='screen',
                                parameters=[os.path.join(share, 'config', 'mavros_apm_telemetry.yaml'),
                                            {'fcu_url': value('fcu_url'), 'gcs_url': value('gcs_url'),
                                             'fcu_protocol': 'v2.0'}]))
        actions.append(Node(package='track_fly', executable='ardupilot_adapter', name='ardupilot', **common,
                            parameters=[{'enabled': True, 'mounts_file': mounts,
                                         'mavros_ns': '/mavros' if vehicle == 'ardupilot' else value('mavros_ns')}]))

    # ---- LiDAR --------------------------------------------------------------
    if lidar == 'bench':
        actions.append(Node(package='track_fly', executable='bench_lidar', name='bench_lidar', **common,
                            parameters=[{'enabled': True, 'mounts_file': mounts,
                                         'cloud_topic': value('lidar_topic')}]))
    adapter_parameters = {'enabled': True, 'mounts_file': mounts, 'cloud_topic': value('lidar_topic'),
                          'stamp_policy': value('lidar_stamp_policy'),
                          'deskew': value('lidar_deskew').lower() == 'true'}
    if native_adapter:
        try:
            voxel = float(value('lidar_voxel_m'))
        except ValueError:
            raise ValueError('lidar_voxel_m must be a number of metres (0: every point)')
        if not 0. <= voxel <= 5.:
            raise ValueError('lidar_voxel_m must be between 0 (every point) and 5 m')
        adapter_parameters.update({'voxel_m': voxel, 'backend': value('lidar_backend'),
                                   'ground_estimate': value('lidar_ground').lower() == 'true'})
    adapter_started = False
    if native_lidar:
        config = value('livox_config') or os.path.join(share, 'config', 'mid360_config.json')
        driver_parameters = {'mode': value('livox_mode'), 'config_path': config,
                             'frame_id': lidar_frame, 'imu_frame_id': lidar_frame,
                             'cloud_topic': value('lidar_topic'),
                             'imu_topic': lio_imu_topic(value('lidar_topic')),
                             'clock': value('lidar_clock')}
        if native_adapter:
            # Driver and adapter in one process: each scan is handed over as a pointer (intra-process), not
            # serialised and copied. A multi-threaded container keeps the driver's publishing and the
            # adapter's processing on separate threads.
            intra = [{'use_intra_process_comms': True}]
            remap = common.get('remappings', [])
            actions.append(ComposableNodeContainer(
                name='lidar_container', namespace='track_fly', package='rclcpp_components',
                executable='component_container_mt', output='screen', composable_node_descriptions=[
                    ComposableNode(package='track_fly_drivers', plugin='track_fly_drivers::Mid360Driver',
                                   name='livox_driver', namespace='track_fly', parameters=[driver_parameters],
                                   remappings=remap, extra_arguments=intra),
                    ComposableNode(package='track_fly_drivers', plugin='track_fly_drivers::LivoxAdapter',
                                   name='lidar', namespace='track_fly', parameters=[adapter_parameters],
                                   remappings=remap, extra_arguments=intra)]))
            adapter_started = True
        else:
            actions.append(Node(package='track_fly_drivers', executable='mid360_driver', name='livox_driver',
                                **common, parameters=[driver_parameters]))
    elif lidar == 'livox':
        try:
            get_package_share_directory('livox_ros_driver2')
            config = value('livox_config') or os.path.join(share, 'config', 'mid360_config.json')
            actions.append(Node(package='livox_ros_driver2', executable='livox_ros_driver2_node',
                                name='livox_lidar_publisher', output='screen',
                                parameters=[{'xfer_format': 0, 'multi_topic': 0, 'data_src': 0,
                                             'publish_freq': 10.0, 'output_data_type': 0,
                                             'frame_id': lidar_frame, 'user_config_path': config,
                                             'cmdline_input_bd_code': 'livox0000000001'}]))
        except PackageNotFoundError:
            actions.append(LogInfo(msg='livox_ros_driver2 is not installed here: use the lab console\'s driver '
                                       '(console:=live), or start one elsewhere and pass lidar:=external. '
                                       'The follower will hold without a LiDAR map.'))
    if lidar != 'none' and not adapter_started:
        if native_adapter:
            actions.append(Node(package='track_fly_drivers', executable='livox_adapter_native', name='lidar',
                                **common, parameters=[adapter_parameters]))
        else:
            actions.append(Node(package='track_fly', executable='livox_adapter', name='lidar', **common,
                                parameters=[adapter_parameters]))
    if lidar != 'none':
        actions.append(LogInfo(msg='Track Fly LiDAR adapter: ' + (
            f"native C++ (backend {value('lidar_backend')})" + (', in one process with mid360_driver'
                                                                 if adapter_started else '')
            if native_adapter else 'Python')))

    # ---- LiDAR-inertial odometry (FAST-LIO2) ----------------------------------
    if lio_mode != 'off':
        try:
            get_package_share_directory('fast_lio')
        except PackageNotFoundError:
            raise ValueError('fast_lio is not built in the sourced workspace: see docs/lio.md '
                             '("Build"), then source install/setup.bash again') from None
        lio_config = value('lio_config') or os.path.join(share, 'config', 'fast_lio_mid360.yaml')
        imu_topic = value('lio_imu_topic') or lio_imu_topic(value('lidar_topic'))
        # FAST-LIO publishes on fixed global names; keep them under /track_fly/lio/fast_lio.
        raw = '/track_fly/lio/fast_lio'
        actions.append(Node(package='fast_lio', executable='fastlio_mapping', name='fast_lio',
                            namespace='track_fly', output='screen',
                            parameters=[lio_config, {'common.lid_topic': value('lidar_topic'),
                                                     'common.imu_topic': imu_topic,
                                                     'filter_size_surf': lio_voxel,
                                                     'filter_size_map': lio_voxel}],
                            remappings=[('/Odometry', raw + '/odometry'), ('/lio_status', raw + '/status'),
                                        ('/cloud_registered', raw + '/cloud_registered'),
                                        ('/cloud_registered_body', raw + '/cloud_registered_body'),
                                        ('/cloud_effected', raw + '/cloud_effected'),
                                        ('/Laser_map', raw + '/map'), ('/path', raw + '/path'),
                                        ('/tf', raw + '/tf'), ('/tf_static', raw + '/tf_static')]))
        actions.append(Node(package='track_fly', executable='lio_adapter', name='lio', **common,
                            parameters=[{'enabled': True, 'mode': lio_mode, 'mounts_file': mounts,
                                         'status_topic': raw + '/status', 'imu_topic': imu_topic,
                                         'initial_xyz': list(lio_start[:3]), 'initial_yaw_deg': lio_start[3]}]))
        actions.append(LogInfo(msg=f'LiDAR odometry ({lio_mode}): FAST-LIO2 on {value("lidar_topic")} and '
                                   f'{imu_topic}. Keep the vehicle still for the first seconds.'))

    # ---- perception ---------------------------------------------------------
    measurements = '/track_fly/mono/measurements' if person_input == 'rgb' else '/track_fly/rgbd/measurements'
    if not person_pipeline:
        actions.append(LogInfo(msg='person_pipeline:=false: no person detector, ranging or tracker '
                                   '(external goals only)'))
    else:
        actions.append(Node(package='track_fly', executable='onnx_detector', name='detector', **common,
                            parameters=[{'enabled': True, 'rgb_topic': rgb, 'model_path': value('model_path'),
                                         'class_count': 80, 'person_class': 0,
                                         'confidence': float(value('detector_confidence')),
                                         'resize_mode': 'ultralytics_linear',
                                         'backend': 'tensorrt' if backend == 'tensorrt' else 'onnxruntime',
                                         'precision': 'fp16', 'allow_engine_build': True,
                                         'provider': ('CPUExecutionProvider' if backend == 'onnxruntime-cpu'
                                                      else 'CUDAExecutionProvider')}]))
        detections = '/track_fly/detector/detections'
        if person_input == 'rgb':
            measurements, source = '/track_fly/mono/measurements', 'rgb_ground_plane'
            actions.append(Node(package='track_fly', executable='mono_read_only', name='mono', **common,
                                parameters=[{'enabled': True, 'calibration_validated': calibrated,
                                             'flat_ground_assumed': True, 'allow_top_crop': True,
                                             'rgb_topic': rgb, 'camera_info_topic': info,
                                             'detections_topic': detections, 'world_frame': 'track_fly_world',
                                             'ground_z_m': float(value('ground_z_m')),
                                             'partial_view_ranging': partial, 'appearance_parts': partial,
                                             'lidar_ranging': partial and real_lidar,
                                             'lidar_cloud_topic': '/track_fly/lidar/world_cloud',
                                             # The ground height the LiDAR measures replaces ground_z_m.
                                             'ground_topic': '/track_fly/lidar/ground' if lidar_ground else ''}]))
        else:
            measurements, source = '/track_fly/rgbd/measurements', 'rgbd'
            actions.append(Node(package='track_fly', executable='rgbd_read_only', name='rgbd', **common,
                                parameters=[{'enabled': True, 'calibration_validated': calibrated,
                                             'alignment_validated': calibrated, 'rgb_topic': rgb,
                                             'depth_topic': depth, 'camera_info_topic': info,
                                             'detections_topic': detections, 'world_frame': 'track_fly_world'}]))
        tracker = {'enabled': True, 'world_frame': 'track_fly_world',
                   'measurements_topic': measurements, 'observation_source': source,
                   'selection_topic': '/track_fly/select', 'auto_reacquire_lost': True,
                   'lost_search_window_s': search_window,
                   # An autopilot estimator reset moves the belief with the world frame.
                   'vehicle_status_topic': '/track_fly/vehicle/status'}
        if partial:
            # Keep following a confirmed person seen only in part (lower detector
            # scores, no range in some images), hold their position with person-sized
            # LiDAR shapes for up to 10 s out of view (never as identity), and search
            # a region that grows with time. Reacquisition still needs three
            # appearance-matched camera views.
            tracker.update({'track_min_confidence': .45, 'bearing_updates': True,
                            'lost_search_growth_m_s': .5, 'lost_search_max_radius_m': 8.,
                            'lost_search_anchor_match': True})
            if soft_lock:
                # Three matching views within 1 s instead of in a row; a lone person where the hidden one should be
                # counts with a weaker match for 3 s; keep looking for 2 minutes, over a larger area. With other
                # people around this is easier to fool: watch the highlighted box.
                tracker.update({'reacquire_window_s': 1., 'position_lock_s': 3., 'lost_search_max_radius_m': 25.,
                                'lost_search_growth_m_s': .8})                  # faster than a person walks
            if real_lidar:
                tracker.update({'lidar_support_s': 10., 'lidar_cloud_topic': '/track_fly/lidar/world_cloud',
                                'floor_z_m': float(value('ground_z_m')),
                                'ground_topic': '/track_fly/lidar/ground' if lidar_ground else '',
                                'lidar_max_elevation_deg': lidar_max_elevation})
        actions.append(Node(package='track_fly', executable='person_tracker', name='tracker', **common,
                            parameters=[tracker]))

    # ---- SUPER and the follower that steers it (display only), dashboard -------
    try:
        get_package_share_directory('super_planner')
    except PackageNotFoundError:
        raise ValueError('super_planner is not built in the sourced workspace: see docs/jetson-setup.md '
                         '(step 3), then source install/setup.bash again') from None
    from track_fly import super_config
    vehicle_size = {name: float(value(name)) for name in ('vehicle_radius_m', 'max_speed_m_s')}
    lidar_offset = loaded['lidar'].base_from_sensor.translation[2]
    band = dict(min_altitude_m=float(value('min_altitude_m')), max_altitude_m=float(value('max_altitude_m')),
                lidar_offset_z_m=lidar_offset)
    with open(os.path.join(share, 'config', 'super_mid360.yaml')) as stream:
        super_yaml = super_config.build_config(yaml.safe_load(stream), **vehicle_size, **band)
    handle, super_file = tempfile.mkstemp(prefix='track_fly_super_', suffix='.yaml')
    with os.fdopen(handle, 'w') as stream:
        yaml.safe_dump(super_yaml, stream)
    # Respawned: it leaves when the vehicle's frame jumps and must come back with an empty map.
    actions.append(Node(package='super_planner', executable='fsm_node', name='super', namespace='track_fly/super',
                        output='screen', respawn=True, respawn_delay=.5,
                        parameters=[super_config.node_parameters(super_file, **band)],
                        remappings=list(super_config.TOPICS.items())))
    actions.append(Node(package='track_fly', executable='super_follow', name='shadow', **common,
                        parameters=[{'enabled': True, 'mounts_file': mounts,
                                     **{name: float(value(name)) for name in (
                                         'standoff_m', 'max_speed_m_s', 'vehicle_radius_m', 'person_keepout_m',
                                         'nominal_height_m', 'min_altitude_m', 'max_altitude_m',
                                         'geofence_radius_m', 'search_speed_m_s')},
                                     'camera_info_topic': info, 'camera_yaw_deg': camera_yaw_deg,
                                     'goal_source': value('goal_source'),
                                     'ground_topic': '/track_fly/lidar/ground' if lidar_ground else ''}]))
    actions.append(Node(package='track_fly', executable='dashboard', name='dashboard', **common,
                        parameters=[{'enabled': True, 'port': int(value('dashboard_port')), 'rgb_topic': rgb,
                                     'measurements_topic': measurements,
                                     # The native LiDAR adapter's obstacles at flight height (a picture only:
                                     # SUPER plans in its own 3-D map).
                                     'map_topic': '/track_fly/lidar/flight_band_grid'}]))

    # ---- lab console: replay and link monitor (read-only) ---------------------
    mode = value('console')
    if mode != 'none':
        from track_fly import console
        watched = value('console_ns') if mode == 'live' else console.REPLAY_NS
        # Streams the console must provide: not those a native driver replaces.
        require = ((['camera'] if not native_camera else []) +
                   (['lidar'] if lidar != 'none' and not native_lidar else []) +
                   (['vehicle'] if vehicle not in ('bench', 'lio', 'external') else []))
        actions.append(LogInfo(msg=f'Lab console ({mode}) under {watched}: camera {camera_ns}, '
                                   f'vehicle {vehicle}, LiDAR {value("lidar_topic") if lidar != "none" else "none"}'
                                   + ''.join(f'; {note}' for note in console_notes)))
        if mode == 'replay':
            actions.append(Node(package='track_fly', executable='console_replay', name='console_replay', **common,
                                parameters=[{'enabled': True, 'bag': value('console_bag'),
                                             'source_ns': value('console_ns'), 'target_ns': console.REPLAY_NS,
                                             'rate': float(value('console_replay_rate')),
                                             'loop': value('console_replay_loop').lower() == 'true',
                                             'camera_info_file': os.path.join(share, 'config',
                                                                              console.CAMERA_INFO_FILE),
                                             'tf_static_file': os.path.join(share, 'config',
                                                                            console.TF_STATIC_FILE)}]))
        actions.append(Node(package='track_fly', executable='console_link', name='console_link', **common,
                            parameters=[{'enabled': True, 'mode': mode, 'console_ns': watched,
                                         'require': require, 'mounts_file': mounts,
                                         'console_dir': value('console_dir')}]))
    return actions


def lidar_upper_elevation_deg(section):
    """Upper edge of a MID-360's view above the horizon for a mount (its own view is -7..52 deg).

    Upside down (|roll| > 90 deg) the view is -52..7 deg. A pitched mount
    lowers the edge on one side, so the pitch is subtracted (conservative).
    """
    roll = float(section.get('roll_deg', 0.) or 0.)
    pitch = abs(float(section.get('pitch_deg', 0.) or 0.))
    upper = 7. if abs(roll) > 90. else 52.
    return max(0., upper - pitch)


def lio_imu_topic(lidar_topic):
    """The MID-360's IMU topic for a LiDAR topic: ``.../lidar`` -> ``.../imu`` (livox_ros_driver2's names)."""
    head, _, tail = str(lidar_topic).rpartition('/')
    if tail != 'lidar' or not head:
        raise ValueError(f'cannot tell the IMU topic for the LiDAR topic {lidar_topic!r}: pass lio_imu_topic')
    return head + '/imu'


def lio_start_pose(text):
    """``"x,y,z,yaw_deg"`` -> four finite floats."""
    import math
    try:
        values = tuple(float(v) for v in str(text).split(','))
    except ValueError:
        values = ()
    if len(values) != 4 or not all(math.isfinite(v) for v in values) or abs(values[3]) > 360:
        raise ValueError('lio_start must be "x,y,z,yaw_deg", for example 0,0,0,90')
    return values


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(name, default_value=default)
                              for name, default in ARGUMENTS.items()] + [OpaqueFunction(function=_setup)])
