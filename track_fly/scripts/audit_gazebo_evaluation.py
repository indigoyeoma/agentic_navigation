#!/usr/bin/env python3
"""Report sampled simulator pose distances; no continuous or flight-safety claim."""
import argparse
from bisect import bisect_left
import hashlib
import json
import math
from pathlib import Path
import statistics
import xml.etree.ElementTree as ET


def read_drone_radius(path):
    root = ET.parse(path).getroot()
    link = root.find("./model[@name='track_fly_drone']/link[@name='base_link']")
    if link is None:
        raise ValueError('missing drone base link')
    collision = link.find("./collision[@name='swept_envelope']")
    if collision is None:
        raise ValueError('missing drone swept envelope')
    for element in (link, collision):
        pose = [float(v) for v in element.findtext('pose', '0 0 0 0 0 0').split()]
        if len(pose) != 6 or any(v != 0 for v in pose):
            raise ValueError('unsupported drone collision transform')
    cylinder = collision.find('./geometry/cylinder')
    if cylinder is None:
        raise ValueError('drone swept envelope is not a cylinder')
    radius = float(cylinder.findtext('radius'))
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError('invalid drone radius')
    return radius


def read_pillars(path):
    root = ET.parse(path).getroot()
    model = root.find("./world/model[@name='pillar_course']")
    if model is None or model.findtext('static') != 'true':
        raise ValueError('missing static pillar course')
    def zero_pose(element):
        text = element.findtext('pose', '0 0 0 0 0 0')
        return all(float(v) == 0 for v in text.split()) and len(text.split()) == 6
    if not zero_pose(model):
        raise ValueError('pillar model pose is not supported')
    pillars = []
    for link in model.findall('link'):
        pose = [float(v) for v in link.findtext('pose', '0 0 0 0 0 0').split()]
        collisions = link.findall('collision')
        if len(pose) != 6 or not all(math.isfinite(v) for v in pose) or any(pose[3:]) or len(collisions) != 1 or not zero_pose(collisions[0]):
            raise ValueError('unsupported pillar transform or collision')
        cylinder = collisions[0].find('./geometry/cylinder')
        if cylinder is None:
            raise ValueError('pillar is not a cylinder')
        radius, length = float(cylinder.findtext('radius')), float(cylinder.findtext('length'))
        if not math.isfinite(radius) or not math.isfinite(length) or min(radius, length) <= 0:
            raise ValueError('invalid pillar geometry')
        pillars.append((link.attrib['name'], pose[0], pose[1], radius))
    if not pillars:
        raise ValueError('empty pillar course')
    return pillars


def valid_samples(samples):
    previous = -1
    for sample in samples:
        stamp, point = sample['stamp_ns'], sample['position']
        if (not isinstance(stamp, int) or stamp <= previous or sample['frame'] != 'track_fly_world'
                or len(point) != 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in point)):
            raise ValueError('invalid, nonmonotonic, or wrong-frame sample')
        previous = stamp
    return samples


def max_gap(samples):
    return max((b['stamp_ns'] - a['stamp_ns'] for a, b in zip(samples, samples[1:])), default=None)


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered)-1)*fraction
    lo = int(index)
    hi = min(lo+1, len(ordered)-1)
    return ordered[lo] + (ordered[hi]-ordered[lo])*(index-lo)


def target_window(record, end_ns, hold_ns=300_000_000):
    """Time-weight heartbeat states; intervals beyond the hold become unknown.

    The last_observed times refer to tracker-reported observations, not truth.
    Dropped heartbeats can hide observations, so the gap is a reported-data
    gap, not proof that the target was invisible or the tracker had no data.
    """
    selection = record.get('selection')
    if selection is None:
        return None
    start = selection.get('stamp_ns')
    if type(start) is not int or start <= 0 or type(end_ns) is not int or end_ns <= start:
        return None
    if type(hold_ns) is not int or hold_ns <= 0:
        raise ValueError('invalid heartbeat hold')
    reports = record.get('targets', [])
    previous = -1
    durations = {key: 0 for key in ('unselected', 'acquiring', 'tracking', 'predicted', 'lost', 'unknown')}
    observations = set()
    report_times = []
    for i, report in enumerate(reports):
        stamp = report.get('stamp_ns')
        if type(stamp) is not int or stamp <= previous:
            raise ValueError('invalid or nonmonotonic target heartbeat')
        previous = stamp
        value = report.get('target')
        if value is None:
            state = 'unselected'
        elif isinstance(value, dict) and value.get('status') in durations and value['status'] != 'unknown':
            state = value['status']
            obs = value.get('last_observed_ns')
            if type(obs) is not int or obs <= 0 or obs > stamp:
                raise ValueError('invalid tracker observation timestamp')
            if start <= obs <= end_ns:
                observations.add(obs)
        else:
            raise ValueError('invalid target heartbeat state')
        if start <= stamp <= end_ns:
            report_times.append(stamp)
        next_stamp = reports[i+1].get('stamp_ns') if i+1 < len(reports) else end_ns
        if type(next_stamp) is not int or next_stamp <= stamp:
            if i+1 < len(reports):
                raise ValueError('invalid or nonmonotonic target heartbeat')
            continue
        begin = max(start, stamp)
        finish = min(end_ns, next_stamp, stamp+hold_ns)
        if finish > begin:
            durations[state] += finish-begin
    total = end_ns-start
    durations['unknown'] = total-sum(durations.values())
    if durations['unknown'] < 0:
        raise ValueError('overlapping target heartbeat intervals')
    obs_times = [start, *sorted(observations), end_ns]
    report_boundaries = [start, *report_times, end_ns]
    return {'start_ns': start, 'end_ns': end_ns, 'duration_s': total*1e-9,
            'heartbeat_hold_s': hold_ns*1e-9,
            'state_fraction_of_selected_window': {key: value/total for key, value in durations.items()},
            'heartbeat_max_gap_s': max(b-a for a, b in zip(report_boundaries, report_boundaries[1:]))*1e-9,
            'reported_distinct_observations': len(observations),
            'max_reported_observation_gap_s': (max(b-a for a, b in zip(obs_times, obs_times[1:]))*1e-9
                                               if observations else None)}


def audit(record, pillars, radius=0.55, max_skew_ns=100_000_000):
    if not math.isfinite(radius) or radius < 0 or max_skew_ns < 0:
        raise ValueError('invalid radius or timestamp tolerance')
    drone = valid_samples(record['odometry_ground_truth'])
    actor = valid_samples(record['actor_pose_evaluation'])
    if not drone:
        raise ValueError('no drone samples')
    clearance = min((math.hypot(p['position'][0] - x, p['position'][1] - y) - r - radius,
                     name, p['stamp_ns']) for p in drone for name, x, y, r in pillars)
    times = [p['stamp_ns'] for p in actor]
    distances = []
    for p in drone:
        i = bisect_left(times, p['stamp_ns'])
        neighbors = [actor[j] for j in (i - 1, i) if 0 <= j < len(actor)]
        if neighbors:
            closest = min(neighbors, key=lambda a: abs(a['stamp_ns'] - p['stamp_ns']))
            skew = abs(closest['stamp_ns'] - p['stamp_ns'])
            if skew <= max_skew_ns:
                dx = [a - b for a, b in zip(p['position'], closest['position'])]
                distances.append((math.hypot(dx[0], dx[1]), math.dist(p['position'], closest['position']), skew))
    horizontal = [v[0] for v in distances]
    return {'drone_samples': len(drone), 'actor_samples': len(actor), 'paired_samples': len(distances),
            'unpaired_drone_samples': len(drone)-len(distances), 'drone_max_gap_ns': max_gap(drone),
            'actor_max_gap_ns': max_gap(actor), 'max_pair_skew_ns': max((v[2] for v in distances), default=None),
            'sampled_drone_path_length_m': sum(math.dist(a['position'], b['position']) for a, b in zip(drone, drone[1:])),
            'drone_radius_m': radius, 'minimum_sampled_horizontal_pillar_clearance_m': clearance[0],
            'closest_pillar': clearance[1], 'closest_pillar_stamp_ns': clearance[2],
            'minimum_sampled_horizontal_actor_root_distance_m': min((v[0] for v in distances), default=None),
            'median_sampled_horizontal_actor_root_distance_m': statistics.median(horizontal) if horizontal else None,
            'p95_sampled_horizontal_actor_root_distance_m': percentile(horizontal, .95),
            'maximum_sampled_horizontal_actor_root_distance_m': max(horizontal, default=None),
            'minimum_sampled_3d_actor_root_distance_m': min((v[1] for v in distances), default=None),
            'selected_window': target_window(record, drone[-1]['stamp_ns']),
            'limitations': ['Discrete recorded samples only; no continuous clearance claim.',
                'Path length connects recorded odometry samples and can miss intervening motion.',
                'Distance percentiles weight paired samples equally, not time.',
                'State fractions assume each heartbeat holds for at most 0.3 s; longer gaps are unknown.',
                'Tracker status fractions are reported states, not proof of person visibility, identity, or following.',
                'Observation gaps use only timestamps reported in recorded heartbeats and can miss unrecorded updates.',
                'Pillar metric is horizontal and subtracts an assumed drone radius.',
                'Actor root is renderer-sampled with unknown lag and is not a human body surface.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--world', type=Path, default=Path(__file__).resolve().parents[1] / 'gazebo/worlds/person_follow.sdf')
    parser.add_argument('--drone-model', type=Path, default=Path(__file__).resolve().parents[1] / 'gazebo/models/track_fly_drone/model.sdf')
    parser.add_argument('--drone-radius', type=float, help='override the SDF collision radius, in metres')
    parser.add_argument('--max-skew-ms', type=float, default=100)
    args = parser.parse_args()
    radius = read_drone_radius(args.drone_model) if args.drone_radius is None else args.drone_radius
    result = audit(json.loads(args.recording.read_text()), read_pillars(args.world), radius,
                   int(args.max_skew_ms * 1_000_000))
    result['world_sha256'] = hashlib.sha256(args.world.read_bytes()).hexdigest()
    result['drone_model_sha256'] = hashlib.sha256(args.drone_model.read_bytes()).hexdigest()
    result['radius_source'] = 'drone model swept_envelope' if args.drone_radius is None else 'override'
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
