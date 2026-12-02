"""Check simulation launch gating and fixed bridge direction without Gazebo."""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml
from launch import LaunchContext
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable
from launch.utilities import perform_substitutions
from launch_ros.actions import Node


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'rea_super_sim'
os.environ.setdefault('ROS_LOG_DIR', str(ROOT / 'work/ros_test_logs'))
spec = importlib.util.spec_from_file_location(
    'provisional_flight', PACKAGE / 'launch/provisional_flight.launch.py')
flight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(flight)


class ControlLaunchTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.world = Path(self.temp.name) / 'vehicle.sdf'
        self.world.write_text('''<sdf version="1.9"><world name="w">
          <model name="provisional_hexarotor"><plugin name="gz::sim::systems::MulticopterVelocityControl">
            <robotNamespace>rea_sim</robotNamespace><commandSubTopic>command/twist</commandSubTopic>
          </plugin></model></world></sdf>''')
        self.run_id = 'rea_sim_0123456789abcdef'

    def actions(self, enabled, domain='', guarded='false'):
        context = LaunchContext()
        context.launch_configurations.update({
            'run_id': self.run_id, 'enable_sim_control': enabled,
            'simulation_ros_domain': domain, 'world': str(self.world), 'gz_args': '-r -s',
            'guarded_commands': guarded})
        with patch.object(flight, 'get_package_share_directory', return_value=str(PACKAGE)):
            return flight.make_actions(context)

    def test_default_has_no_control_or_odometry_bridge(self):
        actions = self.actions('false')
        self.assertEqual(sum(isinstance(a, Node) for a in actions), 0)
        self.assertEqual(sum(isinstance(a, IncludeLaunchDescription) for a in actions), 1)
        self.assertEqual(sum(isinstance(a, SetEnvironmentVariable) for a in actions), 1)

    def test_explicit_control_starts_only_adapter_and_unidirectional_bridge(self):
        actions = self.actions('true', '42')
        self.assertEqual(sum(isinstance(a, Node) for a in actions), 2)
        self.assertEqual(sum(isinstance(a, IncludeLaunchDescription) for a in actions), 2)
        bridge = yaml.safe_load((PACKAGE / 'config/sim_command_bridge.yaml').read_text())
        self.assertEqual(len(bridge), 1)
        self.assertEqual(bridge[0]['direction'], 'ROS_TO_GZ')
        self.assertEqual(bridge[0]['gz_topic_name'], '/rea_sim/command/twist')
        self.assertEqual(bridge[0]['ros_type_name'], 'geometry_msgs/msg/Twist')

    def test_control_rejects_missing_domain_or_incompatible_world(self):
        for domain in ('', '-1', '102', 'bad'):
            with self.assertRaises(ValueError):
                self.actions('true', domain)
        self.world.write_text('<sdf><world name="w"/></sdf>')
        with self.assertRaises(ValueError):
            self.actions('true', '42')
        with self.assertRaises(ValueError):
            flight.validate_run('default', 'true', '42', str(self.world))

    def test_guarded_adapter_cannot_receive_raw_planner_topic(self):
        actions = self.actions('true', '42', guarded='true')
        adapter = next(a for a in actions if isinstance(a, Node) and a.node_package == 'rea_super_sim_adapter')
        remaps = {perform_substitutions(LaunchContext(), source): perform_substitutions(LaunchContext(), target)
                  for source, target in adapter._Node__remappings}
        self.assertEqual(remaps['/planning/pos_cmd'], f'/{self.run_id}/guarded_pos_cmd')
        self.assertNotEqual(remaps['/planning/pos_cmd'], f'/{self.run_id}/planning/pos_cmd')
        with self.assertRaises(ValueError):
            self.actions('true', '42', guarded='invalid')


if __name__ == '__main__':
    unittest.main()
