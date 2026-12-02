"""SUPER's configuration and start-up arguments, for the drone and the simulator alike.

``shadow.launch.py`` is the only caller: Gazebo runs that same launch file, so
there is one place where SUPER is configured. ``config/super_mid360.yaml`` is
the pinned upstream configuration with Track Fly's fixed choices; this module
fills in what depends on the vehicle (size, speed, altitude band).
"""
import copy
import math

PREFIX = '/track_fly/super'
# SUPER's own (absolute) topic names -> Track Fly's. Every one is moved: nothing
# of SUPER may appear under a name another system could be listening to.
TOPICS = {
    '/goal_pose': PREFIX+'/goal', '/planning/pos_cmd': PREFIX+'/command',
    '/planning_cmd/poly_traj': PREFIX+'/poly', '/planning_cmd/trajectory_commit': PREFIX+'/commit',
    '/planning_cmd/visibility_snapshot': PREFIX+'/visibility_snapshot',
    '/planning_cmd/frame_reset': PREFIX+'/frame_reset',
    '/cloud_registered': PREFIX+'/cloud', '/lidar_slam/odom': PREFIX+'/odom',
    '/tf': PREFIX+'/tf', '/tf_static': PREFIX+'/tf_static',
}
EXPECTED_TOPICS = {('fsm', 'click_goal_topic'): '/goal_pose', ('fsm', 'cmd_topic'): '/planning/pos_cmd',
                   ('fsm', 'mpc_cmd_topic'): '/planning_cmd/poly_traj',
                   ('rog_map', 'ros_callback', 'cloud_topic'): '/cloud_registered',
                   ('rog_map', 'ros_callback', 'odom_topic'): '/lidar_slam/odom'}
SLAB_MARGIN_M = .03


def lidar_height_band(min_altitude_m, max_altitude_m, lidar_offset_z_m):
    """World heights the LiDAR (SUPER plans for the LiDAR's position) may take."""
    if not all(math.isfinite(v) for v in (min_altitude_m, max_altitude_m, lidar_offset_z_m)):
        raise ValueError('altitude band must be finite')
    if not 0 <= min_altitude_m < max_altitude_m-.3:
        raise ValueError('altitude band must be at least 0.3 m tall and start at or above 0')
    return min_altitude_m+lidar_offset_z_m, max_altitude_m+lidar_offset_z_m


def build_config(base, *, vehicle_radius_m, max_speed_m_s, min_altitude_m, max_altitude_m, lidar_offset_z_m):
    """SUPER's YAML mapping for one vehicle. ``base`` is not changed."""
    if not .1 <= vehicle_radius_m <= 1.5 or not .1 <= max_speed_m_s <= 5.:
        raise ValueError('vehicle radius must be 0.1..1.5 m and speed 0.1..5 m/s')
    config = copy.deepcopy(base)
    for path, expected in EXPECTED_TOPICS.items():
        value = config
        for key in path:
            value = value[key]
        if value != expected:
            raise ValueError(f'unexpected SUPER topic {value!r}: every topic must be known to be moved')
    low, high = lidar_height_band(min_altitude_m, max_altitude_m, lidar_offset_z_m)
    rog, planner, bounds = config['rog_map'], config['super_planner'], config['traj_opt']['boundary']
    planner['robot_r'] = float(vehicle_radius_m)
    # Half an inflation cell of margin: A* on this grid otherwise passes where the corridor, which uses the
    # exact radius and the exact points, cannot (measured: obstacles at 0.71-0.74 m for a 0.75 m vehicle).
    rog['inflation_step'] = math.ceil((vehicle_radius_m+rog['inflation_resolution']/2)/rog['inflation_resolution']-1e-9)
    # Room for the inflation above and below the band; outside it ROG-Map reports OCCUPIED.
    room = rog['inflation_step']*rog['inflation_resolution']+.4
    rog['virtual_ceil_height'] = float(high+room)
    rog['virtual_ground_height'] = float(min(-.1, low-room))
    bounds['max_vel'] = .875*max_speed_m_s
    bounds['max_acc'] = 1.5*max_speed_m_s
    bounds['max_jerk'] = max(4., 8.*max_speed_m_s)
    planner['yaw_dot_max'] = min(1.5, 1.5*max_speed_m_s)
    return config


def node_parameters(config_path, *, min_altitude_m, max_altitude_m, lidar_offset_z_m):
    low, high = lidar_height_band(min_altitude_m, max_altitude_m, lidar_offset_z_m)
    return {
        'config_name': str(config_path),
        'track_fly_rog_exact_sync': True,
        # A MID-360 reports returns only: there are no "nothing there" rays to use.
        'track_fly_rog_free_rays': False,
        'track_fly_gazebo_planar_enabled': True, 'track_fly_gazebo_planar_min_z': low, 'track_fly_gazebo_planar_max_z': high,
        'track_fly_gazebo_planar_margin_m': SLAB_MARGIN_M,
        'track_fly_measured_rebase_enabled': True, 'track_fly_measured_rebase_threshold_m': .75,
        # In flight a pilot steers and the command is only displayed, so the vehicle leaves the planned
        # curve all the time: restart from where it is without waiting for it to stop.
        'track_fly_measured_rebase_max_speed_m_s': 10.,
        # Every pose as it arrives; the exact-sync odometry comes only with each scan and 0.13 s old.
        'track_fly_measured_odom_topic': PREFIX+'/measured_odom',
        # Needs a map of its own for occluders; the follower chooses goals with a clear sight line instead.
        'track_fly_visibility_enabled': False,
    }
