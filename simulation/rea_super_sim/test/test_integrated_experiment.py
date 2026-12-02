"""Structural checks only; no Gazebo physics or ROS transport is exercised."""
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml
from launch import LaunchContext
from launch.actions import IncludeLaunchDescription
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'rea_super_sim'
os.environ.setdefault('ROS_LOG_DIR', str(ROOT / 'work/ros_test_logs'))
spec = importlib.util.spec_from_file_location('integrated_experiment', PACKAGE / 'launch/integrated_experiment.launch.py')
launch_file = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch_file)
spec = importlib.util.spec_from_file_location('world_generator', PACKAGE / 'tools/generate_multirotor_world.py')
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)


class IntegratedLaunchTests(unittest.TestCase):
    def setUp(self):
        (ROOT / 'work').mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / 'work')
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.world = self.directory / 'world.sdf'
        config = json.loads((PACKAGE / 'config/provisional_multirotor.json').read_text())
        generator.generate(config, PACKAGE / 'worlds/sensor_bench.sdf').write(self.world)
        self.planner_config = self.directory / 'planner.yaml'
        self.config = yaml.safe_load((ROOT / 'reference/SUPER/super_planner/config/click_smooth_ros2.yaml').read_text())
        self.config['fsm']['click_height'] = -6.0
        self.config['super_planner']['frontend_in_known_free'] = True
        self.config['rog_map']['raycasting']['enable'] = True
        self.write_config()
        self.args = {'world': str(self.world), 'run_id': 'rea_sim_0123456789abcdef',
                     'gz_args': '-r -s', 'simulation_ros_domain': '42',
                     'enable_experiment': 'true', 'sensor_frame': 'lidar_frame',
                     'super_config_directory': str(self.directory), 'super_config_name': 'planner.yaml',
                     'ground_truth_asserted': 'true', 'instantaneous_asserted': 'true',
                     'extrinsic_asserted': 'true', 'super_build_verified': 'true',
                     'configuration_reviewed': 'true', 'interpolation_enabled': 'false',
                     'interlock_bounds_verified': 'true', 'interlock_bounds_min': '[-5,-5,0]',
                     'interlock_bounds_max': '[5,5,3]', 'interlock_clearance': '0.5',
                     'command_value_limits_verified': 'false', 'command_position_tolerance': '-1.0',
                     'command_velocity_tolerance': '-1.0', 'command_acceleration_tolerance': '-1.0',
                     'command_jerk_tolerance': '-1.0', 'command_sample_delay_bound': '-1.0',
                     'command_yaw_tolerance': '-1.0', 'command_yaw_rate_tolerance': '-1.0',
                     'interpolation_verified': 'false', 'enable_sim_tf': 'false',
                     'enable_camera_gui': 'false', 'camera_optical_frame': '',
                     'camera_pose_asserted': 'false', 'camera_calibration_asserted': 'false',
                     'camera_rectified_asserted': 'false'}

    def write_config(self):
        self.planner_config.write_text(yaml.safe_dump(self.config))

    def actions(self, **changes):
        args = dict(self.args, **changes)
        context = LaunchContext()
        context.launch_configurations.update(args)
        with patch.object(launch_file, 'get_package_share_directory', return_value=str(PACKAGE)), \
             patch.object(launch_file, '_planner_executable', return_value=Path('/verified/super/fsm_node')):
            return launch_file.make_actions(context)

    def test_default_does_not_launch_planner_or_sync(self):
        actions = self.actions(enable_experiment='false', sensor_frame='',
                               super_config_directory='', super_config_name='')
        self.assertEqual(sum(isinstance(a, Node) for a in actions), 0)
        self.assertEqual(sum(isinstance(a, IncludeLaunchDescription) for a in actions), 1)
        self.assertIn(('enable_sim_control', 'false'), list(actions[0].launch_arguments))

    def test_enabled_wires_interlock_only_after_assertions(self):
        actions = self.actions()
        self.assertEqual(sum(isinstance(a, Node) for a in actions), 3)
        self.assertEqual(sum(isinstance(a, IncludeLaunchDescription) for a in actions), 1)
        self.assertEqual({(a.node_package, a.node_executable) for a in actions if isinstance(a, Node)},
                         {('rea_super_sim_sync', 'sim_sync'), (None, '/verified/super/fsm_node'),
                          ('rea_super_sim_interlock', 'command_interlock')})
        included = next(a for a in actions if isinstance(a, IncludeLaunchDescription))
        self.assertIn(('guarded_commands', 'true'), list(included.launch_arguments))
        interlock = next(a for a in actions if isinstance(a, Node) and a.node_package == 'rea_super_sim_interlock')
        params = evaluate_parameters(LaunchContext(), interlock._Node__parameters)[0]
        prefix = '/rea_sim_0123456789abcdef'
        self.assertEqual(params['command_topic'], prefix + '/planning/pos_cmd')
        self.assertEqual(params['trajectory_topic'], prefix + '/planning/poly_traj')
        self.assertEqual(params['map_topic'], prefix + '/map/snapshot3d')
        self.assertEqual(params['health_topic'], prefix + '/health')
        self.assertFalse(params['command_value_limits_verified'])
        with self.assertRaises(ValueError):
            self.actions(command_value_limits_verified='true')
        verified = self.actions(command_value_limits_verified='true', command_position_tolerance='0.01',
                                command_velocity_tolerance='0.02', command_acceleration_tolerance='0.03',
                                command_jerk_tolerance='0.04', command_sample_delay_bound='0.05',
                                command_yaw_tolerance='0.01', command_yaw_rate_tolerance='0.02')
        value_node = next(a for a in verified if isinstance(a, Node) and a.node_package == 'rea_super_sim_interlock')
        value_params = evaluate_parameters(LaunchContext(), value_node._Node__parameters)[0]
        self.assertTrue(value_params['command_value_limits_verified'])
        self.assertEqual(value_params['command_sample_delay_bound'], 0.05)
        for invalid in ({'command_position_tolerance': '0.11'},
                        {'command_yaw_tolerance': '0.21'}, {'command_sample_delay_bound': '0.51'}):
            values = dict(command_value_limits_verified='true', command_position_tolerance='0.01',
                          command_velocity_tolerance='0.02', command_acceleration_tolerance='0.03',
                          command_jerk_tolerance='0.04', command_sample_delay_bound='0.05',
                          command_yaw_tolerance='0.01', command_yaw_rate_tolerance='0.02')
            values.update(invalid)
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.actions(**values)
        planner = next(a for a in actions if isinstance(a, Node) and a.node_package is None)
        parameters = evaluate_parameters(LaunchContext(), planner._Node__parameters)[0]
        self.assertEqual(parameters['config_path'], str(self.planner_config.resolve()))
        self.assertNotIn('config_name', parameters)
        for flag in ('ground_truth_asserted', 'instantaneous_asserted', 'extrinsic_asserted',
                     'super_build_verified', 'configuration_reviewed', 'interlock_bounds_verified'):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                self.actions(**{flag: 'false'})
        with self.assertRaises(ValueError):
            self.actions(interpolation_enabled='true')
        self.actions(interpolation_enabled='true', interpolation_verified='true')
        for changes in ({'interlock_bounds_min': ''}, {'interlock_bounds_max': '[1,2]'},
                        {'interlock_clearance': '0'}, {'interlock_bounds_min': '[10,0,0]'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.actions(**changes)

    def test_rejects_unsafe_example_and_wrong_topics(self):
        for section, key, value in [('super_planner', 'frontend_in_known_free', False),
                                    ('fsm', 'click_height', 1.5),
                                    ('fsm', 'cmd_topic', '/elsewhere')]:
            saved = copy.deepcopy(self.config)
            self.config[section][key] = value
            self.write_config()
            with self.assertRaises(ValueError):
                self.actions()
            self.config = saved
        self.config['rog_map']['raycasting']['enable'] = False
        self.write_config()
        with self.assertRaises(ValueError):
            self.actions()

    def test_rejects_config_path_escape_even_when_basename_is_valid(self):
        other = self.directory / 'other'
        other.mkdir()
        self.planner_config.rename(other / 'planner.yaml')
        self.planner_config.symlink_to(other / 'planner.yaml')
        with self.assertRaises(ValueError):
            self.actions()

    def test_unpatched_planner_never_executes_and_bad_marker_rejected(self):
        binary = self.directory / 'prefix/lib/super_planner/fsm_node'
        binary.parent.mkdir(parents=True)
        binary.write_text('#!/bin/sh\nexit 0\n')
        binary.chmod(0o755)
        with patch.object(launch_file, 'get_package_prefix', return_value=str(self.directory / 'prefix')):
            with patch.object(launch_file.subprocess, 'run') as run:
                with self.assertRaises(ValueError):
                    launch_file._planner_executable('42', self.args['run_id'])
                run.assert_not_called()
            binary.write_text('#!/bin/sh\n# REA_SUPER_CONFIG_PATH_V1\necho incorrect\n')
            with self.assertRaises(ValueError):
                launch_file._planner_executable('42', self.args['run_id'])
            binary.write_text('#!/bin/sh\necho REA_SUPER_CONFIG_PATH_V1\n')
            self.assertEqual(launch_file._planner_executable('42', self.args['run_id']), binary.resolve())

    def test_rejects_bad_frames_domains_and_sensor_pose(self):
        for changes in ({'sensor_frame': ''}, {'sensor_frame': 'world'},
                        {'run_id': 'real'}, {'simulation_ros_domain': ''},
                        {'super_config_name': '../planner.yaml'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.actions(**changes)
        tree = generator.generate(json.loads((PACKAGE / 'config/provisional_multirotor.json').read_text()),
                                  PACKAGE / 'worlds/sensor_bench.sdf')
        pose = tree.getroot().find("./world/model/link/sensor[@name='mid360_like']/pose")
        pose.set('relative_to', 'other_frame')
        tree.write(self.world)
        with self.assertRaises(ValueError):
            self.actions()

    def test_sensor_rotation_is_derived_from_sdf(self):
        data = self.world.read_text().replace('0 0 0.2 0 0 0', '0.1 0 0.2 0 0 1.5707963267948966')
        self.world.write_text(data)
        translation, quaternion = launch_file._offset(self.world)
        self.assertEqual(translation, [0.1, 0.0, 0.2])
        self.assertAlmostEqual(quaternion[2], math.sqrt(0.5))
        self.assertAlmostEqual(quaternion[3], math.sqrt(0.5))

    def test_topics_are_run_scoped_and_cloud_pairs_match(self):
        remaps = launch_file.topic_remappings(self.args['run_id'])
        sync, planner = dict(remaps['sync']), dict(remaps['super'])
        self.assertEqual(sync['/rea/sim/sync_cloud_debug'], planner['/cloud_registered'])
        self.assertEqual(sync['/rea/sim/sync_odom_debug'], planner['/lidar_slam/odom'])
        for topic in list(sync.values()) + list(planner.values()):
            self.assertTrue(topic.startswith('/rea_sim_0123456789abcdef/'))
        self.assertEqual(planner['/planning/pos_cmd'], '/rea_sim_0123456789abcdef/planning/pos_cmd')

    def test_tf_and_camera_are_opt_in_and_require_frame_and_assertions(self):
        with self.assertRaises(ValueError):
            self.actions(enable_experiment='false', enable_sim_tf='true')
        with self.assertRaises(ValueError):
            self.actions(enable_camera_gui='true')
        with self.assertRaises(ValueError):
            self.actions(enable_sim_tf='true')
        with self.assertRaises(ValueError):
            self.actions(enable_sim_tf='true', camera_optical_frame='lidar_frame', camera_pose_asserted='true')
        with self.assertRaises(ValueError):
            self.actions(enable_sim_tf='true', camera_optical_frame='camera_optical')
        with self.assertRaises(ValueError):
            self.actions(enable_sim_tf='true', camera_optical_frame='different_optical', camera_pose_asserted='true')
        args = {'enable_sim_tf': 'true', 'camera_optical_frame': 'camera_optical_frame', 'camera_pose_asserted': 'true'}
        actions = self.actions(**args)
        self.assertIn(('rea_super_sim_tf', 'ground_truth_tf'),
                      {(a.node_package, a.node_executable) for a in actions if isinstance(a, Node)})
        with self.assertRaises(ValueError):
            self.actions(**args, enable_camera_gui='true')
        actions = self.actions(**args, enable_camera_gui='true', camera_calibration_asserted='true',
                               camera_rectified_asserted='true')
        nodes = {(a.node_package, a.node_executable) for a in actions if isinstance(a, Node)}
        self.assertIn(('rea_super_operator', 'camera_view'), nodes)
        self.assertIn(('rea_super_camera', 'camera_candidate'), nodes)
        tf_node = next(a for a in actions if isinstance(a, Node) and a.node_package == 'rea_super_sim_tf')
        tf_params = evaluate_parameters(LaunchContext(), tf_node._Node__parameters)[0]
        self.assertEqual(tf_params['odometry_topic'], '/rea_sim_0123456789abcdef/odometry')
        self.assertEqual(tf_params['lidar_frame'], 'lidar_frame')
        self.assertEqual(tf_params['camera_optical_frame'], 'camera_optical_frame')
        self.assertEqual(tuple(tf_params['lidar_translation']), (0., 0., .2))
        self.assertEqual(tuple(tf_params['camera_translation']), (.35, 0., .05))
        camera_node = next(a for a in actions if isinstance(a, Node) and a.node_package == 'rea_super_camera')
        camera_params = evaluate_parameters(LaunchContext(), camera_node._Node__parameters)[0]
        self.assertEqual(camera_params['selection_topic'], '/rea_sim_0123456789abcdef/pixel_selection')
        self.assertEqual(camera_params['cloud_topic'], '/rea_sim_0123456789abcdef/sync_cloud')

    def test_camera_mount_comes_from_sdf(self):
        data = self.world.read_text().replace('0.35 0 0.05 0 0 0', '0.4 0.1 0.2 0 0 1.5707963267948966')
        self.world.write_text(data)
        translation, rotation = launch_file._sensor_pose(self.world, 'front_camera', 'camera', '/rea/camera/image')
        self.assertEqual(translation, [.4, .1, .2])
        self.assertAlmostEqual(rotation[2], math.sqrt(.5))
        self.assertAlmostEqual(rotation[3], math.sqrt(.5))


if __name__ == '__main__':
    unittest.main()
