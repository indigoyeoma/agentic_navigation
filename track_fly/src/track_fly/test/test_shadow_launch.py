"""Evaluate shadow.launch.py for several argument sets without starting any process."""
import importlib.util
from pathlib import Path

import pytest

launch = pytest.importorskip('launch')
pytest.importorskip('launch_ros')
pytest.importorskip('ament_index_python')
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory  # noqa: E402
from launch import LaunchContext                                                            # noqa: E402
from launch.actions import LogInfo, SetEnvironmentVariable, UnsetEnvironmentVariable       # noqa: E402
from launch_ros.actions import ComposableNodeContainer, Node                                                         # noqa: E402

LAUNCH_FILE = Path(__file__).resolve().parents[1]/'launch/shadow.launch.py'

try:
    get_package_share_directory('track_fly')
except PackageNotFoundError:
    pytest.skip('track_fly is not installed in the sourced workspace', allow_module_level=True)


def _module():
    spec = importlib.util.spec_from_file_location('shadow_launch_under_test', LAUNCH_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate(**arguments):
    module = _module()
    context = LaunchContext()
    for name, default in module.ARGUMENTS.items():
        context.launch_configurations[name] = str(arguments.pop(name, default))
    assert not arguments, f'unknown launch arguments {sorted(arguments)}'
    actions = module._setup(context)
    nodes = {}
    for action in actions:
        if isinstance(action, Node):
            executable = action._Node__node_executable
            parameters = {}
            for entry in action._Node__parameters or []:
                if isinstance(entry, dict):
                    parameters.update({(k if isinstance(k, str) else ''.join(
                        getattr(p, 'text', str(p)) for p in k)): v for k, v in entry.items()})
            nodes[executable] = {'package': _value(action._Node__package),
                                 'parameters': {k: _value(v) for k, v in parameters.items()},
                                 'remappings': [(_value(a), _value(b))
                                                for a, b in (action._Node__remappings or [])]}
    # Composable nodes (drivers:=native: mid360_driver and the native adapter in one process), under the
    # executable names they also have as stand-alone nodes.
    plugin_names = {'track_fly_drivers::Mid360Driver': 'mid360_driver',
                    'track_fly_drivers::LivoxAdapter': 'livox_adapter_native'}
    for action in actions:
        if isinstance(action, ComposableNodeContainer):
            container = _value(action._Node__node_executable)
            for description in action._ComposableNodeContainer__composable_node_descriptions:
                parameters = {}
                for entry in description.parameters or []:
                    if isinstance(entry, dict):
                        parameters.update({(k if isinstance(k, str) else ''.join(
                            getattr(p, 'text', str(p)) for p in k)): v for k, v in entry.items()})
                extra = {}
                for entry in description.extra_arguments or []:
                    extra.update({(k if isinstance(k, str) else ''.join(getattr(p, 'text', str(p)) for p in k)):
                                  _value(v) for k, v in entry.items()})
                nodes[plugin_names[_value(description.node_plugin)]] = {
                    'package': _value(description.package), 'container': container, 'extra_arguments': extra,
                    'parameters': {k: _value(v) for k, v in parameters.items()},
                    'remappings': [(_value(a), _value(b)) for a, b in (description.remappings or [])]}
    # 'livox_adapter' is the LiDAR adapter whichever implementation runs (the parameters are the same).
    if 'livox_adapter_native' in nodes and 'livox_adapter' not in nodes:
        nodes['livox_adapter'] = nodes['livox_adapter_native']
    environment = {a.name[0].text if hasattr(a.name[0], 'text') else str(a.name): a
                   for a in actions if isinstance(a, SetEnvironmentVariable)}
    unset = [a for a in actions if isinstance(a, UnsetEnvironmentVariable)]
    logs = [a for a in actions if isinstance(a, LogInfo)]
    return nodes, environment, unset, logs


def _value(parameter):
    """Plain value of a parameter that may still be wrapped in launch substitutions."""
    if isinstance(parameter, (str, int, float, bool)) or parameter is None:
        return parameter
    parts = parameter if isinstance(parameter, (list, tuple)) else [parameter]
    if parts and all(isinstance(part, (int, float, bool)) for part in parts):
        return list(parts)
    if parts and all(isinstance(part, (list, tuple)) for part in parts):
        # A string-array parameter: one substitution list (a YAML document) per element.
        return [_value(list(part)) for part in parts]
    text = ''.join(getattr(part, 'text', str(part)) for part in parts)
    if text.endswith('\n...\n'):
        # launch_ros stores scalar parameters as YAML documents.
        import yaml
        return yaml.safe_load(text)
    return text


def test_default_is_the_drone_configuration_with_telemetry_only_mavros():
    nodes, environment, unset, logs = evaluate()
    assert {'camera_publisher', 'mavros_node', 'ardupilot_adapter', 'livox_adapter', 'onnx_detector',
            'mono_read_only', 'person_tracker', 'super_follow', 'dashboard'} <= set(nodes)
    assert 'bench_vehicle' not in nodes and 'bench_lidar' not in nodes
    mavros = nodes['mavros_node']
    assert mavros['package'] == 'mavros'
    assert mavros['parameters']['fcu_url'] is not None
    assert nodes['onnx_detector']['parameters']['backend'] == 'tensorrt'
    assert nodes['camera_publisher']['parameters']['frame_id'] == 'camera_color_optical_frame'
    # Track Fly's TF tree is isolated by default; MAVROS itself is not remapped.
    for name in ('camera_publisher', 'ardupilot_adapter', 'mono_read_only', 'super_follow'):
        assert ('/tf', '/track_fly/tf') in nodes[name]['remappings']
    assert not mavros['remappings']
    assert any('fastdds_local_large.xml' in str(_value(a.value)) for a in environment.values())
    assert unset, 'ROS_LOCALHOST_ONLY must be cleared when the DDS profile is used'


def test_external_sensors_use_the_given_topics_frames_and_network_profile():
    nodes, environment, _, _ = evaluate(
        camera='external', camera_ns='/mavros/realsense', camera_frame='realsense_color_optical_frame',
        vehicle='mavros_external', mavros_ns='/cpsl_uav_1/mavros', lidar='external',
        lidar_topic='/cpsl_uav_1/livox/lidar', lidar_frame='cpsl_uav_1/livox_frame')
    assert 'camera_publisher' not in nodes and 'mavros_node' not in nodes
    assert nodes['onnx_detector']['parameters']['rgb_topic'] == '/mavros/realsense/color/image_raw'
    assert nodes['mono_read_only']['parameters']['camera_info_topic'] == '/mavros/realsense/color/camera_info'
    assert nodes['ardupilot_adapter']['parameters']['mavros_ns'] == '/cpsl_uav_1/mavros'
    assert nodes['livox_adapter']['parameters']['cloud_topic'] == '/cpsl_uav_1/livox/lidar'
    import yaml
    mounts = yaml.safe_load(Path(nodes['ardupilot_adapter']['parameters']['mounts_file']).read_text())
    assert mounts['camera']['frame'] == 'realsense_color_optical_frame'
    assert mounts['lidar']['frame'] == 'cpsl_uav_1/livox_frame'
    assert any('fastdds_network_large.xml' in str(_value(a.value)) for a in environment.values())


def test_bench_webcam_cpu_detector_and_global_tf():
    nodes, _, _, _ = evaluate(camera='webcam', vehicle='bench', lidar='bench',
                              detector_backend='onnxruntime-cpu', tf_topics='global', dds_profile='none')
    assert {'bench_vehicle', 'bench_lidar', 'camera_publisher'} <= set(nodes)
    assert 'mavros_node' not in nodes and 'ardupilot_adapter' not in nodes
    detector = nodes['onnx_detector']['parameters']
    assert (detector['backend'], detector['provider']) == ('onnxruntime', 'CPUExecutionProvider')
    # SUPER is the exception in every mode: its generic topic names are always moved under /track_fly/super.
    assert all(not node['remappings'] for name, node in nodes.items() if name != 'fsm_node')
    assert all(new.startswith('/track_fly/super/') for _, new in nodes['fsm_node']['remappings'])


def test_the_drone_and_the_simulator_run_the_same_super_and_follower():
    import yaml
    drone, *_ = evaluate()
    simulator, *_ = evaluate(camera='external', camera_ns='/sim/camera', lidar='external', vehicle='external',
                             lidar_topic='/sim/livox/lidar', use_sim_time='true', dds_profile='none')
    super_drone, super_sim = drone['fsm_node'], simulator['fsm_node']
    assert super_drone['package'] == 'super_planner'
    files = [Path(n['parameters'].pop('config_name')) for n in (super_drone, super_sim)]
    assert yaml.safe_load(files[0].read_text()) == yaml.safe_load(files[1].read_text())
    assert super_drone == super_sim
    ours, theirs = drone['super_follow']['parameters'], simulator['super_follow']['parameters']
    assert {k: v for k, v in ours.items() if k != 'camera_info_topic'} == \
        {k: v for k, v in theirs.items() if k != 'camera_info_topic'}
    assert 'mavros_node' not in simulator and 'ardupilot_adapter' not in simulator
    assert 'livox_adapter_native' in drone and 'livox_adapter_native' in simulator


def test_simulated_time_is_off_unless_asked_for():
    from launch_ros.actions import SetParameter
    module = _module()
    for value, expected in (('false', 0), ('true', 1)):
        context = LaunchContext()
        for name, default in module.ARGUMENTS.items():
            context.launch_configurations[name] = str(default)
        context.launch_configurations['use_sim_time'] = value
        actions = module._setup(context)
        assert sum(isinstance(a, SetParameter) for a in actions) == expected
    assert module.ARGUMENTS['use_sim_time'] == 'false'


def test_super_is_restarted_when_it_leaves():
    module = _module()
    context = LaunchContext()
    for name, default in module.ARGUMENTS.items():
        context.launch_configurations[name] = str(default)
    node = next(a for a in module._setup(context) if getattr(a, '_Node__node_executable', None) == 'fsm_node')
    assert node._ExecuteLocal__respawn is True


def test_missing_livox_driver_is_reported_not_fatal():
    nodes, _, _, logs = evaluate(lidar='livox')
    try:
        get_package_share_directory('livox_ros_driver2')
        assert 'livox_ros_driver2_node' in nodes
    except PackageNotFoundError:
        assert 'livox_ros_driver2_node' not in nodes and 'livox_adapter' in nodes
        assert any('livox_ros_driver2 is not installed' in str(_value(log.msg)) for log in logs)


@pytest.mark.parametrize('arguments', [dict(camera='kinect'), dict(vehicle='px4'), dict(lidar='velodyne'),
                                       dict(person_input='depth'), dict(detector_backend='cuda'),
                                       dict(tf_topics='shared'), dict(dds_profile='fast'),
                                       dict(goal_source='agent')])
def test_invalid_choices_are_rejected(arguments):
    with pytest.raises(ValueError):
        evaluate(**arguments)


def test_no_launch_configuration_starts_a_command_capable_mavros():
    """Every MAVROS node the launch file can start loads the telemetry-only configuration."""
    for vehicle in ('ardupilot', 'mavros_external', 'bench'):
        nodes, _, _, _ = evaluate(vehicle=vehicle)
        if 'mavros_node' in nodes:
            text = LAUNCH_FILE.read_text()
            assert "'mavros_apm_telemetry.yaml'" in text
            assert 'plugin_allowlist' not in text


# ---- the lab console presets ---------------------------------------------------------

def _console_bag(directory, topics):
    import yaml
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'metadata.yaml').write_text(yaml.safe_dump({'rosbag2_bagfile_information': {
        'topics_with_message_count': [{'topic_metadata': {'name': name, 'type': kind}, 'message_count': 1}
                                      for name, kind in topics.items()]}}))
    return directory


def test_console_live_reads_every_input_from_the_console_and_starts_no_driver():
    nodes, environment, _, logs = evaluate(console='live')
    assert not {'camera_publisher', 'mavros_node', 'livox_ros_driver2_node', 'bench_vehicle'} & set(nodes)
    assert nodes['onnx_detector']['parameters']['rgb_topic'] == '/mavros/realsense/color/image_raw'
    assert nodes['mono_read_only']['parameters']['camera_info_topic'] == '/mavros/realsense/color/camera_info'
    assert nodes['ardupilot_adapter']['parameters']['mavros_ns'] == '/mavros'
    assert nodes['livox_adapter']['parameters']['cloud_topic'] == '/mavros/livox/lidar'
    import yaml
    mounts = yaml.safe_load(Path(nodes['livox_adapter']['parameters']['mounts_file']).read_text())
    assert mounts['camera']['frame'] == 'realsense_color_optical_frame'
    assert mounts['lidar']['frame'] == 'livox_frame'
    link = nodes['console_link']['parameters']
    assert link['mode'] == 'live' and link['console_ns'] == '/mavros'
    assert link['require'] == ['camera', 'lidar', 'vehicle']
    assert 'console_replay' not in nodes
    assert any('fastdds_network_large.xml' in str(_value(a.value)) for a in environment.values())


def test_console_live_keeps_explicit_arguments_for_the_bench_test():
    nodes, _, _, _ = evaluate(console='live', vehicle='bench', lidar='none', console_ns='/cpsl_uav_1')
    assert 'bench_vehicle' in nodes and 'ardupilot_adapter' not in nodes and 'livox_adapter' not in nodes
    assert nodes['onnx_detector']['parameters']['rgb_topic'] == '/cpsl_uav_1/realsense/color/image_raw'
    assert nodes['console_link']['parameters']['require'] == ['camera']


def test_console_replay_plays_the_recording_under_its_own_namespace(tmp_path):
    bag = _console_bag(tmp_path/'field_run', {'/mavros/realsense/color/image_raw': 'sensor_msgs/msg/Image',
                                              '/mavros/livox/lidar': 'sensor_msgs/msg/PointCloud2'})
    nodes, _, _, logs = evaluate(console='replay', console_bag=str(bag), console_replay_rate='2.0')
    replay = nodes['console_replay']['parameters']
    assert replay['bag'] == str(bag) and replay['target_ns'] == '/console_replay' and replay['rate'] == 2.0
    assert replay['camera_info_file'].endswith('console_d435i_color_camera_info.yaml')
    assert 'bench_vehicle' in nodes and 'ardupilot_adapter' not in nodes
    inputs = [nodes['onnx_detector']['parameters']['rgb_topic'], nodes['livox_adapter']['parameters']['cloud_topic'],
              nodes['mono_read_only']['parameters']['camera_info_topic']]
    assert all(topic.startswith('/console_replay/') for topic in inputs)
    assert nodes['console_link']['parameters']['console_ns'] == '/console_replay'
    assert any('estimate_mounts --bag' in str(_value(log.msg)) for log in logs)


def test_console_replay_uses_the_autopilot_pose_when_recorded(tmp_path):
    bag = _console_bag(tmp_path/'with_pose', {'/mavros/realsense/color/image_raw': 'sensor_msgs/msg/Image',
                                              '/mavros/local_position/odom': 'nav_msgs/msg/Odometry'})
    nodes, _, _, _ = evaluate(console='replay', console_bag=str(bag))
    assert nodes['ardupilot_adapter']['parameters']['mavros_ns'] == '/console_replay'
    assert 'mavros_node' not in nodes and 'bench_vehicle' not in nodes


def test_console_replay_of_test_1_uses_its_measured_mounts(tmp_path):
    bag = _console_bag(tmp_path/'test_1', {'/mavros/livox/lidar': 'sensor_msgs/msg/PointCloud2'})
    nodes, _, _, _ = evaluate(console='replay', console_bag=str(bag))
    assert nodes['bench_vehicle']['parameters']['z'] == 0.15
    import yaml
    mounts = yaml.safe_load(Path(nodes['livox_adapter']['parameters']['mounts_file']).read_text())
    assert abs(mounts['lidar']['roll_deg']) > 170.


def test_invalid_console_mode_is_rejected():
    with pytest.raises(ValueError):
        evaluate(console='remote')


def test_partial_views_and_search_are_wired_by_default():
    nodes, _, _, _ = evaluate()
    mono, tracker, follower = (nodes[name]['parameters'] for name in ('mono_read_only', 'person_tracker',
                                                                        'super_follow'))
    assert mono['partial_view_ranging'] is True and mono['appearance_parts'] is True
    assert mono['lidar_ranging'] is True and mono['lidar_cloud_topic'] == '/track_fly/lidar/world_cloud'
    assert tracker['bearing_updates'] is True and tracker['track_min_confidence'] == .45
    assert tracker['lost_search_anchor_match'] is True
    assert tracker['lidar_support_s'] == 10. and tracker['lost_search_window_s'] == 120.
    assert tracker['position_lock_s'] == 3. and tracker['reacquire_window_s'] == 1.
    strict = evaluate(soft_lock='false')[0]['person_tracker']['parameters']
    assert strict['lost_search_window_s'] == 20. and strict['lost_search_max_radius_m'] == 8.
    assert 'position_lock_s' not in strict and 'reacquire_window_s' not in strict
    assert tracker['lidar_cloud_topic'] == '/track_fly/lidar/world_cloud'
    assert tracker['lidar_max_elevation_deg'] == pytest.approx(6.45)  # vehicle_mounts.yaml: MID-360 upside down
    assert follower['camera_info_topic'].endswith('/color/camera_info') and follower['search_speed_m_s'] == .6
    no_lidar = evaluate(lidar='none')[0]
    assert no_lidar['mono_read_only']['parameters']['lidar_ranging'] is False
    assert 'lidar_cloud_topic' not in no_lidar['person_tracker']['parameters']
    # The bench LiDAR's synthetic scene must never range a real person.
    bench = evaluate(camera='webcam', vehicle='bench', lidar='bench')[0]
    assert bench['mono_read_only']['parameters']['lidar_ranging'] is False
    assert 'lidar_cloud_topic' not in bench['person_tracker']['parameters']
    assert bench['person_tracker']['parameters']['bearing_updates'] is True
    assert evaluate(lidar='external')[0]['mono_read_only']['parameters']['lidar_ranging'] is True
    off = evaluate(partial_views='false')[0]
    assert off['mono_read_only']['parameters']['partial_view_ranging'] is False
    assert 'bearing_updates' not in off['person_tracker']['parameters']
    with pytest.raises(ValueError):
        evaluate(search_window_s='121')
    with pytest.raises(ValueError):
        evaluate(partial_views='maybe')


def test_an_upside_down_lidar_sees_only_7_degrees_up(tmp_path):
    module = _module()
    assert module.lidar_upper_elevation_deg({'roll_deg': -179.52, 'pitch_deg': -.21}) == pytest.approx(6.79)
    assert module.lidar_upper_elevation_deg({'roll_deg': 0., 'pitch_deg': 0.}) == 52.
    # The test_1 recording's measured mounts have the MID-360 upside down.
    bag = _console_bag(tmp_path/'test_1', {'/mavros/livox/lidar': 'sensor_msgs/msg/PointCloud2'})
    nodes = evaluate(console='replay', console_bag=str(bag))[0]
    tracker = nodes['person_tracker']['parameters']
    assert tracker['lidar_max_elevation_deg'] == pytest.approx(6.79)


def test_flight_robustness_wiring_lidar_ground_deskew_and_estimator_resets():
    nodes = evaluate()[0]
    mono, tracker, lidar = (nodes[name]['parameters'] for name in ('mono_read_only', 'person_tracker',
                                                                     'livox_adapter'))
    assert mono['ground_topic'] == '/track_fly/lidar/ground' and tracker['ground_topic'] == '/track_fly/lidar/ground'
    assert nodes['super_follow']['parameters']['ground_topic'] == '/track_fly/lidar/ground'
    assert tracker['vehicle_status_topic'] == '/track_fly/vehicle/status'
    assert lidar['deskew'] is True and evaluate(lidar_deskew='false')[0]['livox_adapter']['parameters']['deskew'] is False
    # Only a real LiDAR may set the floor: the bench LiDAR's ground is synthetic.
    # (launch_ros hands the node '' for the YAML document "''", which this helper does not unwrap.)
    blank = lambda value: value in ('', "''\n")
    bench = evaluate(camera='webcam', vehicle='bench', lidar='bench')[0]
    assert blank(bench['mono_read_only']['parameters']['ground_topic'])
    assert blank(evaluate(lidar='none')[0]['mono_read_only']['parameters']['ground_topic'])
    off = evaluate(lidar_ground='false')[0]
    assert blank(off['mono_read_only']['parameters']['ground_topic'])
    assert blank(off['person_tracker']['parameters']['ground_topic'])
    assert blank(off['super_follow']['parameters']['ground_topic'])
    with pytest.raises(ValueError):
        evaluate(lidar_ground='maybe')


def _fast_lio_built():
    try:
        get_package_share_directory('fast_lio')
        return True
    except PackageNotFoundError:
        return False


def test_lidar_odometry_is_off_unless_asked_for():
    nodes = evaluate()[0]
    assert 'fastlio_mapping' not in nodes and 'lio_adapter' not in nodes
    # The dashboard listens for it either way; nothing else changes.
    assert 'ardupilot_adapter' in nodes


@pytest.mark.skipif(not _fast_lio_built(), reason='fast_lio is not built in the sourced workspace')
def test_lidar_odometry_beside_the_autopilot_pose():
    nodes, _, _, logs = evaluate(console='live', lio='shadow')
    fast_lio, adapter = nodes['fastlio_mapping'], nodes['lio_adapter']
    assert fast_lio['package'] == 'fast_lio'
    # The console's driver: the MID-360's points and its own IMU.
    assert fast_lio['parameters']['common.lid_topic'] == '/mavros/livox/lidar'
    assert fast_lio['parameters']['common.imu_topic'] == '/mavros/livox/imu'
    # FAST-LIO's fixed global topic names are kept under Track Fly's namespace, its TF off the stack's tree.
    remapped = dict(fast_lio['remappings'])
    assert remapped['/lio_status'] == '/track_fly/lio/fast_lio/status'
    assert remapped['/Odometry'] == '/track_fly/lio/fast_lio/odometry'
    assert all(target.startswith('/track_fly/lio/fast_lio/') for target in remapped.values())
    assert {'/tf', '/tf_static', '/path', '/Laser_map', '/cloud_registered'} <= set(remapped)
    assert fast_lio['parameters']['filter_size_surf'] == .5 and fast_lio['parameters']['filter_size_map'] == .5
    indoor = evaluate(console='live', lio='shadow', lio_voxel_m='0.2')[0]['fastlio_mapping']['parameters']
    assert indoor['filter_size_surf'] == .2 and indoor['filter_size_map'] == .2
    assert adapter['parameters']['mode'] == 'shadow'
    assert adapter['parameters']['imu_topic'] == '/mavros/livox/imu'
    assert adapter['parameters']['status_topic'] == '/track_fly/lio/fast_lio/status'
    # The autopilot stays the vehicle pose.
    assert 'ardupilot_adapter' in nodes and 'bench_vehicle' not in nodes
    assert any('LiDAR odometry (shadow)' in str(_value(log.msg)) for log in logs)


@pytest.mark.skipif(not _fast_lio_built(), reason='fast_lio is not built in the sourced workspace')
def test_lidar_odometry_as_the_vehicle_pose_replaces_the_autopilot_adapter():
    nodes = evaluate(console='live', vehicle='lio', lio_start='1.5,-2,0.3,90')[0]
    assert 'ardupilot_adapter' not in nodes and 'bench_vehicle' not in nodes and 'mavros_node' not in nodes
    adapter = nodes['lio_adapter']['parameters']
    assert adapter['mode'] == 'primary'
    assert adapter['initial_xyz'] == [1.5, -2., .3] and adapter['initial_yaw_deg'] == 90.
    # The rest of the stack is unchanged: it reads the vehicle topics, whoever publishes them.
    assert {'livox_adapter', 'person_tracker', 'super_follow', 'dashboard', 'console_link'} <= set(nodes)
    # The console's MAVROS is not required when the LiDAR odometry is the pose.
    assert 'vehicle' not in nodes['console_link']['parameters']['require']
    native = evaluate(vehicle='lio', lidar_topic='/livox/lidar')[0]
    assert native['fastlio_mapping']['parameters']['common.imu_topic'] == '/livox/imu'
    custom = evaluate(vehicle='lio', lidar='external', lidar_topic='/scan/points', lio_imu_topic='/scan/imu_data')[0]
    assert custom['lio_adapter']['parameters']['imu_topic'] == '/scan/imu_data'


def test_lidar_odometry_arguments_are_checked():
    module = _module()
    assert module.lio_imu_topic('/cpsl_uav_1/livox/lidar') == '/cpsl_uav_1/livox/imu'
    assert module.lio_start_pose('1,2,0.5,-90') == (1., 2., .5, -90.)
    for bad in ('1,2,3', 'a,b,c,d', '0,0,0,nan', '0,0,0,720'):
        with pytest.raises(ValueError):
            module.lio_start_pose(bad)
    with pytest.raises(ValueError):
        module.lio_imu_topic('/points')
    with pytest.raises(ValueError):
        evaluate(lio='primary')                      # the way to make it the pose is vehicle:=lio
    with pytest.raises(ValueError):
        evaluate(lio='shadow', lidar='external', lio_voxel_m='0.01')
    # The bench LiDAR has no IMU and follows a scripted pose: there is nothing to estimate.
    with pytest.raises(ValueError):
        evaluate(vehicle='lio', lidar='bench')
    with pytest.raises(ValueError):
        evaluate(lio='shadow', lidar='none')
    with pytest.raises(ValueError):
        evaluate(vehicle='lio', lidar='external', lidar_topic='/points')     # no way to tell the IMU topic


# ---- native C++ drivers (track_fly_drivers, docs/native-drivers.md) ------------------------------------
def test_python_drivers_are_the_default():
    nodes, _, _, _ = evaluate()
    assert 'camera_publisher' in nodes and 'mid360_driver' not in nodes and 'realsense_driver' not in nodes


# ---- the Livox adapter in C++ (CUDA by default) -------------------------------------------------------------
def test_the_native_adapter_on_cuda_is_the_default():
    nodes, _, _, logs = evaluate()
    adapter = nodes['livox_adapter_native']
    assert adapter['package'] == 'track_fly_drivers' and 'container' not in adapter
    assert adapter['parameters']['backend'] == 'cuda'
    assert adapter['parameters']['voxel_m'] == 0.25                # one point per occupied 0.25 m cube
    assert evaluate(lidar_voxel_m='0')[0]['livox_adapter_native']['parameters']['voxel_m'] == 0.0
    assert adapter['parameters']['ground_estimate'] is True and adapter['parameters']['deskew'] is True
    assert adapter['parameters']['mounts_file'].endswith('vehicle_mounts.yaml')
    assert ('/tf', '/track_fly/tf') in adapter['remappings']
    assert any('LiDAR adapter: native C++ (backend cuda)' in str(_value(log.msg)) for log in logs)


def test_the_python_adapter_is_one_argument_away():
    nodes, _, _, logs = evaluate(lidar_adapter='python', lidar_deskew='false')
    assert 'livox_adapter_native' not in nodes
    assert nodes['livox_adapter']['package'] == 'track_fly'
    assert nodes['livox_adapter']['parameters']['deskew'] is False
    assert 'backend' not in nodes['livox_adapter']['parameters']
    assert any('LiDAR adapter: Python' in str(_value(log.msg)) for log in logs)


@pytest.mark.parametrize('backend', ['auto', 'cpu'])
def test_the_adapter_backend_can_be_chosen(backend):
    assert evaluate(lidar_backend=backend)[0]['livox_adapter_native']['parameters']['backend'] == backend


def test_native_driver_and_native_adapter_share_one_process():
    nodes, _, _, logs = evaluate(drivers='native')
    driver, adapter = nodes['mid360_driver'], nodes['livox_adapter_native']
    assert driver['container'] == adapter['container'] == 'component_container_mt'
    for node in (driver, adapter):
        assert node['extra_arguments'] == {'use_intra_process_comms': True}
        assert ('/tf', '/track_fly/tf') in node['remappings']
    assert adapter['parameters']['cloud_topic'] == driver['parameters']['cloud_topic'] == '/livox/lidar'
    assert any('in one process with mid360_driver' in str(_value(log.msg)) for log in logs)


def test_native_driver_with_the_python_adapter_runs_them_apart():
    nodes, _, _, _ = evaluate(drivers='native', lidar_adapter='python')
    assert 'container' not in nodes['mid360_driver'] and nodes['livox_adapter']['package'] == 'track_fly'


def test_no_lidar_no_adapter():
    nodes, _, _, _ = evaluate(lidar='none')
    assert 'livox_adapter' not in nodes and 'livox_adapter_native' not in nodes


@pytest.mark.parametrize('arguments', [dict(lidar_adapter='rust'), dict(lidar_backend='opencl'),
                                       dict(lidar_voxel_m='fine'), dict(lidar_voxel_m='-1')])
def test_invalid_adapter_choices_are_rejected(arguments):
    with pytest.raises(ValueError):
        evaluate(**arguments)


def test_native_drivers_replace_the_camera_publisher_and_the_livox_driver():
    nodes, _, _, _ = evaluate(drivers='native')
    assert 'camera_publisher' not in nodes and 'livox_ros_driver2_node' not in nodes
    camera, lidar = nodes['realsense_driver'], nodes['mid360_driver']
    assert camera['package'] == lidar['package'] == 'track_fly_drivers'
    assert camera['parameters']['camera_ns'] == '/camera/camera'
    assert camera['parameters']['frame_id'] == 'camera_color_optical_frame'
    assert camera['parameters']['depth'] is False                 # RGB-only person input by default
    assert lidar['parameters']['mode'] == 'sdk'
    assert lidar['parameters']['clock'] == 'auto'
    assert lidar['parameters']['cloud_topic'] == '/livox/lidar'
    assert lidar['parameters']['imu_topic'] == '/livox/imu'
    assert lidar['parameters']['frame_id'] == lidar['parameters']['imu_frame_id'] == 'livox_frame'
    assert lidar['parameters']['config_path'].endswith('config/mid360_config.json')
    # The rest of the stack reads what the drivers publish.
    assert nodes['livox_adapter']['parameters']['cloud_topic'] == '/livox/lidar'
    assert nodes['onnx_detector']['parameters']['rgb_topic'] == '/camera/camera/color/image_raw'
    for name in ('realsense_driver', 'mid360_driver'):
        assert ('/tf', '/track_fly/tf') in nodes[name]['remappings']


def test_native_rgbd_input_turns_on_aligned_depth():
    nodes, _, _, _ = evaluate(drivers='native', person_input='rgbd')
    assert nodes['realsense_driver']['parameters']['depth'] is True
    assert nodes['rgbd_read_only']['parameters']['depth_topic'] == '/camera/camera/aligned_depth_to_color/image_raw'


def test_native_lidar_feeds_lidar_odometry_its_own_imu():
    nodes, _, _, _ = evaluate(drivers='native', lio='shadow', livox_mode='passive', lidar_clock='mapped')
    lidar = nodes['mid360_driver']['parameters']
    assert (lidar['mode'], lidar['clock']) == ('passive', 'mapped')
    assert nodes['fastlio_mapping']['parameters']['common.imu_topic'] == lidar['imu_topic'] == '/livox/imu'
    assert nodes['fastlio_mapping']['parameters']['common.lid_topic'] == lidar['cloud_topic']


def test_native_drivers_never_publish_under_the_console_namespace():
    # A console-style namespace given to a native driver is moved to Track Fly's own names.
    nodes, _, _, logs = evaluate(drivers='native', camera_ns='/mavros/realsense', lidar_topic='/mavros/livox/lidar')
    camera, lidar = nodes['realsense_driver']['parameters'], nodes['mid360_driver']['parameters']
    assert camera['camera_ns'] == '/track_fly/camera'
    assert (lidar['cloud_topic'], lidar['imu_topic']) == ('/track_fly/livox/lidar', '/track_fly/livox/imu')
    for node in ('realsense_driver', 'mid360_driver'):
        assert not any('mavros' in str(v) for v in nodes[node]['parameters'].values())
    assert nodes['livox_adapter']['parameters']['cloud_topic'] == '/track_fly/livox/lidar'
    assert nodes['onnx_detector']['parameters']['rgb_topic'] == '/track_fly/camera/color/image_raw'
    assert any('not under the console namespace' in str(_value(log.msg)) for log in logs)


def test_console_live_with_native_drivers_takes_only_the_autopilot_from_the_console():
    nodes, _, _, logs = evaluate(console='live', drivers='native')
    assert nodes['ardupilot_adapter']['parameters']['mavros_ns'] == '/mavros'
    assert 'mavros_node' not in nodes                          # the console's MAVROS is read, not started
    assert nodes['realsense_driver']['parameters']['camera_ns'] == '/camera/camera'
    assert nodes['mid360_driver']['parameters']['cloud_topic'] == '/livox/lidar'
    assert nodes['console_link']['parameters']['require'] == ['vehicle']   # not the replaced sensor streams
    assert any('native drivers' in str(_value(log.msg)) for log in logs)
    # A sensor given explicitly stays on the console.
    nodes, _, _, _ = evaluate(console='live', drivers='native', camera='external')
    assert 'realsense_driver' not in nodes and 'mid360_driver' in nodes
    assert nodes['onnx_detector']['parameters']['rgb_topic'] == '/mavros/realsense/color/image_raw'
    assert nodes['console_link']['parameters']['require'] == ['camera', 'vehicle']


def test_native_drivers_have_no_effect_on_external_sensors():
    nodes, _, _, logs = evaluate(drivers='native', camera='external', lidar='external')
    assert 'mid360_driver' not in nodes and 'realsense_driver' not in nodes   # the adapter still processes the cloud
    assert any('drivers:=native has no effect' in str(_value(log.msg)) for log in logs)


@pytest.mark.parametrize('arguments', [dict(drivers='rust'), dict(livox_mode='push'), dict(lidar_clock='gps')])
def test_invalid_driver_choices_are_rejected(arguments):
    with pytest.raises(ValueError):
        evaluate(**arguments)


def test_the_goal_source_reaches_the_follower_and_defaults_to_the_person():
    nodes, *_ = evaluate()
    assert nodes['super_follow']['parameters']['goal_source'] == 'person'
    nodes, *_ = evaluate(goal_source='both')
    assert nodes['super_follow']['parameters']['goal_source'] == 'both'
    nodes, *_ = evaluate(goal_source='external', max_speed_m_s='0.5', min_altitude_m='0.8', max_altitude_m='4.0')
    follower = nodes['super_follow']['parameters']
    assert follower['goal_source'] == 'external' and follower['max_speed_m_s'] == 0.5
    assert (follower['min_altitude_m'], follower['max_altitude_m']) == (0.8, 4.0)
    # SUPER plans over the same altitude band the follower clamps goals into (for the LiDAR: offset by its mount)
    band = nodes['fsm_node']['parameters']
    assert band['track_fly_gazebo_planar_max_z'] - band['track_fly_gazebo_planar_min_z'] == pytest.approx(3.2)
    # The detector and the tracker still run (follow_person needs them; a tracked person is kept out of)
    assert {'onnx_detector', 'person_tracker'} <= set(nodes)
