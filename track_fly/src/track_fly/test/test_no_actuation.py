"""The package must not be able to command an autopilot.

These are static checks over the installed source: which topics are published,
which ROS services are called, which MAVLink libraries are imported and which
MAVROS plugins the shipped configuration loads. A change that adds a command
path has to change this file too, which is the point.
"""
import ast
from pathlib import Path
import re

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
SOURCES = sorted((PACKAGE/'track_fly').glob('*.py')) + sorted((PACKAGE/'launch').glob('*.py'))

# Message types that carry a motion command, and the only modules allowed to publish them.
COMMAND_TYPES = {'Twist', 'TwistStamped', 'PositionTarget', 'AttitudeTarget', 'GlobalPositionTarget',
                 'OverrideRCIn', 'ActuatorControl', 'ManualControl', 'Thrust', 'PoseStamped'}
ALLOWED_COMMAND_PUBLISHERS = {
    # Gazebo-only: the simulated rig flies the displayed proposal, to measure the
    # follower in closed loop. Guarded: simulated time, isolated domain and partition.
    'ros_gazebo_shadow_drive.py': {'Twist'},
    # Display-only proposal and the route for RViz. Never bridged to MAVROS.
    'ros_super_follow.py': {'TwistStamped'},
}
# The only modules that may read the shadow proposal, and why.
SHADOW_PROPOSAL_READERS = {'ros_super_follow.py', 'ros_dashboard.py', 'shadow.launch.py',
                           'ros_gazebo_shadow_drive.py'}      # simulator only, see above
FORBIDDEN_TEXT = [
    r'mavros_msgs\.srv', r'\bCommandBool\b', r'\bCommandTOL\b', r'\bCommandLong\b', r'\bSetMode\b',
    r'\bParamSet\b', r'\bWaypointPush\b', r'setpoint_(velocity|position|raw|attitude|accel)',
    r'rc/override', r'cmd/arming', r'cmd/takeoff', r'cmd/land', r'\bpymavlink\b', r'\bmavutil\b',
    r'\bdronekit\b', r'\bmavsdk\b', r'px4_msgs',
]
TELEMETRY_PLUGINS = {'sys_status', 'sys_time', 'imu', 'local_position', 'global_position',
                     'battery', 'rangefinder', 'distance_sensor', 'gps_status', 'home_position'}


def _calls(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if (isinstance(func, ast.Attribute) and func.attr == name) or \
                    (isinstance(func, ast.Name) and func.id == name):
                yield node


def test_sources_were_found():
    names = {path.name for path in SOURCES}
    assert {'ros_super_follow.py', 'ros_ardupilot.py', 'ros_livox.py', 'ros_realsense.py',
            'ros_dashboard.py', 'shadow.launch.py'} <= names


@pytest.mark.parametrize('path', SOURCES, ids=lambda p: p.name)
def test_no_service_or_action_clients(path):
    tree = ast.parse(path.read_text())
    for name in ('create_client', 'ActionClient'):
        assert not list(_calls(tree, name)), f'{path.name} creates a {name}'


@pytest.mark.parametrize('path', SOURCES, ids=lambda p: p.name)
def test_no_command_interfaces_or_mavlink_libraries(path):
    text = path.read_text()
    code = '\n'.join(line for line in text.splitlines() if not line.lstrip().startswith('#'))
    # Docstrings may name what is forbidden; only executable code is checked.
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(node):
            code = code.replace(ast.get_docstring(node, clean=False), '')
    for pattern in FORBIDDEN_TEXT:
        assert not re.search(pattern, code), f'{path.name} mentions {pattern} in code'


@pytest.mark.parametrize('path', SOURCES, ids=lambda p: p.name)
def test_only_known_modules_publish_command_typed_messages(path):
    tree = ast.parse(path.read_text())
    published = set()
    for call in _calls(tree, 'create_publisher'):
        if call.args and isinstance(call.args[0], ast.Name):
            published.add(call.args[0].id)
    commands = published & (COMMAND_TYPES - {'PoseStamped'})
    assert commands <= ALLOWED_COMMAND_PUBLISHERS.get(path.name, set()), \
        f'{path.name} publishes {sorted(commands)}'


def test_no_publisher_targets_a_mavros_topic():
    for path in SOURCES:
        tree = ast.parse(path.read_text())
        for call in _calls(tree, 'create_publisher'):
            for arg in call.args[1:2]:
                literal = ast.unparse(arg)
                assert 'mavros' not in literal.lower(), f'{path.name} publishes to {literal}'


def test_shadow_command_topic_is_the_display_topic():
    text = (PACKAGE/'track_fly/ros_super_follow.py').read_text()
    tree = ast.parse(text)
    topics = [ast.literal_eval(call.args[1]) for call in _calls(tree, 'create_publisher')
              if isinstance(call.args[1], ast.Constant)]
    assert sorted(topics) == ['/track_fly/shadow/cmd_vel', '/track_fly/shadow/path', '/track_fly/shadow/status',
                              '/track_fly/super/cloud', '/track_fly/super/frame_reset', '/track_fly/super/goal',
                              '/track_fly/super/measured_odom', '/track_fly/super/odom']
    # Nothing else in the package even mentions the display topic as an input to forward.
    for path in SOURCES:
        if path.name not in SHADOW_PROPOSAL_READERS:
            assert '/track_fly/shadow/cmd_vel' not in path.read_text(), path.name


def test_lidar_odometry_adapter_publishes_poses_and_status_on_track_fly_topics_only():
    tree = ast.parse((PACKAGE/'track_fly/ros_lio.py').read_text())
    calls = list(_calls(tree, 'create_publisher'))
    assert sorted(ast.literal_eval(call.args[1]) for call in calls) == [
        '/track_fly/lio/odometry', '/track_fly/lio/status',
        '/track_fly/vehicle/odometry', '/track_fly/vehicle/status']      # the last two only as the vehicle pose
    assert {call.args[0].id for call in calls} == {'Odometry', 'String'}
    # FAST-LIO itself is started with every one of its topics moved under /track_fly/lio/fast_lio.
    launch = (PACKAGE/'launch/shadow.launch.py').read_text()
    assert "raw = '/track_fly/lio/fast_lio'" in launch
    for name in ('/Odometry', '/lio_status', '/cloud_registered', '/cloud_registered_body', '/cloud_effected',
                 '/Laser_map', '/path', '/tf', '/tf_static'):
        assert f"('{name}', raw + " in launch, name


def test_gazebo_command_topic_is_private_to_the_simulator():
    for path in SOURCES:
        if path.name != 'ros_gazebo_shadow_drive.py':
            assert '/track_fly/drone/cmd_vel' not in path.read_text(), path.name


def test_the_simulator_shadow_drive_is_guarded_and_never_part_of_the_drone_launch():
    text = (PACKAGE/'track_fly/ros_gazebo_shadow_drive.py').read_text()
    tree = ast.parse(text)
    topics = [ast.unparse(call.args[1]) for call in _calls(tree, 'create_publisher')]
    assert topics == ['CMD_TOPIC'] and "CMD_TOPIC = '/track_fly/drone/cmd_vel'" in text
    for guard in ("'use_sim_time'", "'allow_gazebo_motion'", "ROS_DOMAIN_ID", "GZ_PARTITION",
                  "int(domain) == 0", "startswith('track_fly_')"):
        assert guard in text, guard
    for launch in (PACKAGE/'launch').glob('*.py'):
        assert 'gazebo_shadow_drive' not in launch.read_text(), launch.name
    setup = (PACKAGE/'setup.py').read_text()
    assert 'gazebo_shadow_drive' not in setup          # no console script: only the simulator runner starts it
    from track_fly.ros_gazebo_shadow_drive import relay_command
    assert relay_command((1., 0., 0., .2), 10, 10+100_000_000, max_age_ns=200_000_000) == (1., 0., 0., .2)
    assert relay_command((1., 0., 0., .2), 10, 10+300_000_000, max_age_ns=200_000_000) == (0., 0., 0., 0.)
    assert relay_command((float('nan'), 0., 0., 0.), 10, 10, max_age_ns=200_000_000) == (0., 0., 0., 0.)
    assert relay_command((9., 0., 0., 0.), 10, 10, max_age_ns=200_000_000) == (0., 0., 0., 0.)
    assert relay_command(None, None, 10, max_age_ns=200_000_000) == (0., 0., 0., 0.)


def test_mavros_configuration_loads_telemetry_plugins_only():
    yaml = pytest.importorskip('yaml')
    config = yaml.safe_load((PACKAGE/'config/mavros_apm_telemetry.yaml').read_text())
    root = config['/**']['ros__parameters']
    assert root['plugin_denylist'] == ['*']
    assert set(root['plugin_allowlist']) <= TELEMETRY_PLUGINS
    assert root['system_id'] != 255                      # never impersonate the ground station
    assert config['/**/time']['ros__parameters']['system_time_rate'] == 0.0
    for launch in ('ardupilot_telemetry.launch.py', 'shadow.launch.py'):
        text = (PACKAGE/'launch'/launch).read_text()
        assert 'mavros_apm_telemetry.yaml' in text
        assert 'plugin_allowlist' not in text            # a launch file must not widen the list


def test_follower_command_object_can_never_be_marked_sent():
    from track_fly.super_follow import FollowCommand
    assert FollowCommand('HOLD', 'x').sent is False
    with pytest.raises(ValueError):
        FollowCommand('HOLD', 'x', sent=True)


def test_every_topic_of_super_is_moved_under_track_fly():
    """SUPER publishes position commands under generic names; none may stay where another system could listen."""
    yaml = pytest.importorskip('yaml')
    from track_fly import super_config
    assert all(new.startswith('/track_fly/super/') for new in super_config.TOPICS.values())
    base = yaml.safe_load((PACKAGE/'config/super_mid360.yaml').read_text())
    for path in super_config.EXPECTED_TOPICS:
        value = base
        for key in path:
            value = value[key]
        assert value in super_config.TOPICS
    assert 'remappings=list(super_config.TOPICS.items())' in (PACKAGE/'launch/shadow.launch.py').read_text()


def test_an_external_goal_is_an_input_only_and_off_by_default():
    """goal_source external reads a JSON goal; it adds no publisher and no command path."""
    text = (PACKAGE/'track_fly/ros_super_follow.py').read_text()
    tree = ast.parse(text)
    subscriptions = {ast.unparse(call.args[1]): ast.unparse(call.args[0]) for call in _calls(tree, 'create_subscription')}
    assert subscriptions.get("p['goal_topic']") == 'String'          # JSON, not a pose or twist anyone could relay
    assert "goal_topic='/track_fly/goal'" in text
    for path in SOURCES:                                              # nothing in the package publishes goals
        for call in _calls(ast.parse(path.read_text()), 'create_publisher'):
            assert 'track_fly/goal' not in ast.unparse(call.args[1]), path.name
    launch = (PACKAGE/'launch/shadow.launch.py').read_text()
    assert "'goal_source': 'person'," in launch                      # today's behaviour unless asked for
    from track_fly.super_follow import ExternalGoal, FollowInputs, propose
    command = propose(FollowInputs(goal_source='external', external_goal=ExternalGoal('g', 1, (1., 0., 1.7)),
                                   external_goal_age_s=0.))
    assert command.sent is False
