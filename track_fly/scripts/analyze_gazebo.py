#!/usr/bin/env python3
"""Measure a closed-loop Gazebo run (scripts/run_gazebo.sh).

    scripts/analyze_gazebo.py <run-dir> [<run-dir> ...]

Reads ``perception.json`` and ``world.sdf`` of each run. The actor's pose and
the rig's pose are simulation truth used ONLY here, for evaluation; they never
reach the tracker or the follower. Reported per run:

* tracker states over time after the selection (tracking / predicted / lost);
* visual gaps (tracking -> not tracking) and how they ended: seen again within
  the prediction, found again by the search, or never;
* time to find the person again after the tracker declared them lost;
* estimate error against the actor while the tracker reports tracking or
  predicted (a wrong-object capture would show as a large error);
* horizontal distance between the rig and the actor (following gap, closest
  approach) and the closest approach to a pillar (rig radius subtracted);
* the shadow follower's states and search steps.

A run with scripted goals (run_gazebo.py --goals, goal_source external) is measured per goal instead: whether
the rig reached it (within 0.3 m horizontally and vertically, by Gazebo's truth), when, how close it got, the
closest pillar on the way, SUPER's setpoint jumps and the follower's holds with their reasons.
"""
import argparse
from bisect import bisect_left
import collections
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_gazebo_evaluation import read_drone_radius, read_pillars  # noqa: E402


def _nearest(samples, stamps, stamp, tolerance_ns=60_000_000):
    index = bisect_left(stamps, stamp)
    best = None
    for candidate in (index-1, index):
        if 0 <= candidate < len(samples):
            delta = abs(stamps[candidate]-stamp)
            if delta <= tolerance_ns and (best is None or delta < best[0]):
                best = (delta, samples[candidate])
    return None if best is None else best[1]


def _quantiles(values):
    if not values:
        return None
    ordered = sorted(values)
    pick = lambda q: ordered[min(len(ordered)-1, int(round(q*(len(ordered)-1))))]
    return {'min': ordered[0], 'median': pick(.5), 'p95': pick(.95), 'max': ordered[-1]}


def measure_planner(record, start, actors):
    """How continuous SUPER's trajectory and the motion are, only while the person walks."""
    moving = []
    for a, b in zip(actors, actors[10:]):
        dt = (b['stamp_ns']-a['stamp_ns'])*1e-9
        if a['stamp_ns'] >= start and dt > 0 and math.dist(a['position'][:2], b['position'][:2])/dt > .1:
            moving.append(a['stamp_ns'])
    commands = [c for c in record.get('super_commands', []) if c['stamp_ns'] >= start]
    # Distance between consecutive setpoints beyond what 2.5 m/s could cover: a jump of the reference.
    jumps = [(round((b['stamp_ns']-start)*1e-9, 1), round(math.dist(a['position'], b['position']), 2))
             for a, b in zip(commands, commands[1:])
             if math.dist(a['position'], b['position']) > .05+2.5*(b['stamp_ns']-a['stamp_ns'])*1e-9]
    speeds, stopped, episode, episodes = [], 0., 0., []
    walking, index = moving, 0
    drones = [d for d in record['odometry_ground_truth'] if d['stamp_ns'] >= start]
    total = 0.
    for a, b in zip(drones, drones[1:]):
        dt = (b['stamp_ns']-a['stamp_ns'])*1e-9
        while index < len(walking) and walking[index] < a['stamp_ns']-60_000_000:
            index += 1
        if index >= len(walking) or abs(walking[index]-a['stamp_ns']) > 60_000_000 or dt <= 0:
            continue
        total += dt
        speed = math.hypot(*a['linear_velocity'][:2])
        speeds.append(abs(math.hypot(*b['linear_velocity'][:2])-speed)/dt)
        if speed < .05:
            stopped, episode = stopped+dt, episode+dt
        elif episode:
            episodes.append(episode)
            episode = 0.
    if episode:
        episodes.append(episode)
    return {'person_walking_s': round(total, 1), 'rig_stopped_while_person_walks': round(stopped/total, 3) if total else None,
            'longest_stop_while_person_walks_s': round(max(episodes), 2) if episodes else 0.,
            'setpoints': len(commands), 'trajectories': len({c['trajectory_id'] for c in commands}),
            'backup_fraction': round(sum(c['flag'] == 2 for c in commands)/len(commands), 3) if commands else None,
            'reference_jumps_s_m': jumps[:20], 'reference_jump_count': len(jumps),
            'speed_change_m_s2': _quantiles(speeds)}


def analyze_goals(run, record, goals):
    """Scripted external goals: per goal, from Gazebo's truth (the rig's base_link) and the follower's status."""
    drones = record['odometry_ground_truth']
    pillars = read_pillars(run/'world.sdf') if (run/'world.sdf').exists() else []
    radius = read_drone_radius(run/'drone_model.sdf') if (run/'drone_model.sdf').exists() else .55
    first = (record.get('goal_messages') or [{}])[0].get('received_ns')
    start = first if first is not None else (drones[0]['stamp_ns'] if drones else 0)
    out = []
    sent = goals.get('goals', [])
    for k, goal in enumerate(sent):
        t0 = goal['sent_at_sim_s']*1e9
        t1 = sent[k+1]['sent_at_sim_s']*1e9 if k+1 < len(sent) else math.inf
        leg = [d for d in drones if t0 <= d['stamp_ns'] < t1]
        if not leg:
            out.append({'id': goal['id'], 'xyz': goal['xyz'], 'error': 'no rig pose during this goal'})
            continue
        horizontal = [math.dist(d['position'][:2], goal['xyz'][:2]) for d in leg]
        vertical = [abs(d['position'][2]-goal['xyz'][2]) for d in leg]
        reached = next((d['stamp_ns'] for d, h, v in zip(leg, horizontal, vertical) if h <= .3 and v <= .3), None)
        clearance = [min(math.dist(d['position'][:2], (x, y))-r for _, x, y, r in pillars)-radius for d in leg] \
            if pillars else []
        status = [st for st in record.get('shadow_status', []) if t0 <= st['stamp_ns'] < t1]
        commands = [c for c in record.get('super_commands', []) if t0 <= c['stamp_ns'] < t1]
        jumps = [(round((b['stamp_ns']-t0)*1e-9, 1), round(math.dist(a['position'], b['position']), 2))
                 for a, b in zip(commands, commands[1:])
                 if math.dist(a['position'], b['position']) > .05+2.5*(b['stamp_ns']-a['stamp_ns'])*1e-9]
        speeds = [math.hypot(*d['linear_velocity'][:2]) for d in leg]
        out.append({
            'id': goal['id'], 'xyz': goal['xyz'], 'runner_result': goal.get('result'),
            'reached': reached is not None,
            'time_to_reach_s': None if reached is None else round((reached-t0)*1e-9, 1),
            'start_distance_m': round(horizontal[0], 2), 'final_distance_m': round(horizontal[-1], 2),
            'final_height_error_m': round(vertical[-1], 2), 'closest_m': round(min(horizontal), 2),
            'height_range_m': [round(min(d['position'][2] for d in leg), 2), round(max(d['position'][2] for d in leg), 2)],
            'closest_pillar_clearance_m': round(min(clearance), 2) if clearance else None,
            'max_speed_m_s': round(max(speeds), 2),
            'setpoint_jump_count': len(jumps), 'setpoint_jumps_s_m': jumps[:10],
            'states': dict(collections.Counter(st.get('state') for st in status)),
            'hold_reasons': dict(collections.Counter(st.get('reason') for st in status if st.get('state') in (
                'HOLD', 'INHIBIT', 'NO_TARGET')).most_common(6)),
            'limits': dict(collections.Counter(l for st in status for l in st.get('limits') or [])),
            'leg_s': round((leg[-1]['stamp_ns']-leg[0]['stamp_ns'])*1e-9, 1)})
    after = [st for st in record.get('shadow_status', []) if sent and goals.get('cancelled_at_sim_s') and
             st['stamp_ns'] >= goals['cancelled_at_sim_s']*1e9]
    return {'run': run.name, 'mode': 'external goals', 'goals': out,
            'goal_messages': len(record.get('goal_messages', [])),
            'states_after_cancel': dict(collections.Counter(st.get('state') for st in after)),
            'speed_after_cancel_max_m_s': max((math.hypot(*(st.get('world_velocity') or (0, 0))[:2]) for st in after
                                               if st['stamp_ns'] >= goals['cancelled_at_sim_s']*1e9+1e9), default=None),
            'closest_pillar_clearance_m': min((g['closest_pillar_clearance_m'] for g in out
                                               if g.get('closest_pillar_clearance_m') is not None), default=None),
            'started_ns': start,
            'limitations': ['ideal velocity-controlled rig, simulated sensors, rig pose is simulation truth',
                            'distances are sampled; pillar clearance subtracts the rig envelope radius']}


def analyze(run):
    run = Path(run)
    record = json.loads((run/'perception.json').read_text())
    if (run/'goals.json').exists():
        return analyze_goals(run, record, json.loads((run/'goals.json').read_text()))
    selection = record.get('selection')
    if not selection:
        return {'run': run.name, 'error': 'no selection was made'}
    start = selection['stamp_ns']
    actors = record['actor_pose_evaluation']
    actor_stamps = [a['stamp_ns'] for a in actors]
    drones = record['odometry_ground_truth']
    pillars = read_pillars(run/'world.sdf') if (run/'world.sdf').exists() else []
    radius = read_drone_radius(run/'drone_model.sdf') if (run/'drone_model.sdf').exists() else .55

    durations = collections.Counter()
    gaps, gap = [], None
    errors = {'tracking': [], 'predicted': []}
    previous_stamp, previous_status = None, None
    lost_at, found_after = None, []
    for report in record['targets']:
        stamp = report['stamp_ns']
        if stamp < start:
            continue
        target = report.get('target')
        status = target['status'] if target else 'unselected'
        if previous_stamp is not None:
            durations[previous_status] += min(stamp-previous_stamp, 300_000_000)
        if status in ('tracking', 'predicted') and target:
            actor = _nearest(actors, actor_stamps, stamp)
            if actor is not None:
                errors[status].append(math.dist(target['position'][:2], actor['position'][:2]))
        if previous_status == 'tracking' and status != 'tracking':
            gap = {'start_s': (stamp-start)*1e-9, 'lost': False, 'ended': None}
        if gap is not None and status == 'lost' and not gap['lost']:
            gap['lost'] = True
            lost_at = stamp
        if gap is not None and status == 'tracking':
            gap['ended'] = 'search' if gap['lost'] else 'prediction'
            gap['duration_s'] = (stamp-start)*1e-9-gap['start_s']
            gaps.append(gap)
            if lost_at is not None:
                found_after.append((stamp-lost_at)*1e-9)
            gap, lost_at = None, None
        previous_stamp, previous_status = stamp, status
    if gap is not None:
        gap['ended'] = 'never'
        gaps.append(gap)
    total = sum(durations.values()) or 1

    following, pillar_clearance, approaching = [], [], []
    previous_drone = None
    for drone in drones:
        if drone['stamp_ns'] < start:
            continue
        actor = _nearest(actors, actor_stamps, drone['stamp_ns'])
        if actor is not None:
            distance = math.dist(drone['position'][:2], actor['position'][:2])
            following.append(distance)
            if previous_drone is not None and drone['stamp_ns'] > previous_drone['stamp_ns']:
                # The rig's own speed towards the person (from its sampled positions).
                dt = (drone['stamp_ns']-previous_drone['stamp_ns'])*1e-9
                vx = (drone['position'][0]-previous_drone['position'][0])/dt
                vy = (drone['position'][1]-previous_drone['position'][1])/dt
                rx, ry = actor['position'][0]-drone['position'][0], actor['position'][1]-drone['position'][1]
                if distance > 1e-6 and (vx*rx+vy*ry)/distance > .1:
                    approaching.append(distance)
        previous_drone = drone
        if pillars:
            pillar_clearance.append(min(math.dist(drone['position'][:2], (x, y))-r for _, x, y, r in pillars)-radius)
    shadow = [s for s in record.get('shadow_status', []) if s.get('stamp_ns', 0) >= start]
    states = collections.Counter(s.get('state') for s in shadow)
    steps = []
    for s in shadow:
        step = s.get('search_step')
        if step and (not steps or steps[-1] != step):
            steps.append(step)
    commands = record.get('actuator_commands', [])
    moving = sum(1 for c in commands if any(abs(v) > 1e-6 for v in c['linear_flu']) or abs(c['yaw_rate']) > 1e-6)
    tracking_error = _quantiles(errors['tracking'])
    planner = measure_planner(record, start, actors)
    return {
        'run': run.name,
        'selected_at_s': start*1e-9,
        'tracker_state_fraction': {k: round(v/total, 3) for k, v in sorted(durations.items())},
        'visual_gaps': len(gaps),
        'gaps_ended_by': dict(collections.Counter(g['ended'] for g in gaps)),
        'gap_detail': gaps,
        'found_again_after_loss_s': found_after,
        'estimate_error_tracking_m': tracking_error,
        'estimate_error_predicted_m': _quantiles(errors['predicted']),
        'wrong_object_suspected': bool(tracking_error and tracking_error['max'] > 1.5),
        'rig_to_person_m': _quantiles(following),
        # Closest approach while the rig itself moved towards the person (> 0.1 m/s).
        'closest_while_rig_approached_m': min(approaching) if approaching else None,
        'closest_pillar_clearance_m': min(pillar_clearance) if pillar_clearance else None,
        'shadow_states': dict(states),
        'search_steps': steps,
        'hold_reasons': dict(collections.Counter(s.get('reason') for s in shadow if s.get('state') in ('HOLD', 'INHIBIT', 'NO_TARGET')).most_common(6)),
        'limits': dict(collections.Counter(l for s in shadow for l in s.get('limits') or [])),
        'follower_stats': shadow[-1].get('stats') if shadow else None,
        **planner,
        'rig_commands_moving': moving, 'rig_commands': len(commands),
        'limitations': ['one rendered actor (no other people to confuse)',
                        'ideal velocity-controlled rig, simulated sensors',
                        'distances are sampled, pillar clearance subtracts the rig envelope radius'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--output', type=Path, help='also write the results as JSON here')
    args = parser.parse_args()
    results = [analyze(run) for run in args.runs]
    text = json.dumps(results, indent=1)
    if args.output:
        args.output.write_text(text+'\n')
    print(text)


if __name__ == '__main__':
    main()
