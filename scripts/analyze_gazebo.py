#!/usr/bin/env python3
"""What a Gazebo check (scripts/run_gazebo.sh) showed, in numbers.

    venv/bin/python scripts/analyze_gazebo.py <output-dir> [--output analysis.json]

Reads the recording (perception.json: Gazebo's truth of the rig, Track Fly's status, SUPER's setpoints, the goals
sent, the core's gated setpoints, the rig's commands), the world (world.sdf: the pillars) and the core's run log
(core/<date>/<time>_<mission>/: summary.json, ticks.jsonl, events.jsonl). The rig's pose is simulation truth, used
only here. Prints:

  mission        how it ended (state, reason) and its goal
  reached        whether the rig came within 0.35 m (horizontally and vertically) of the goal, when, the final distance
  clearance      the closest the rig came to a pillar (the rig's radius subtracted)
  holds          the gate's holds and why (this stack), Track Fly's states and its hold reasons
  smoothness     SUPER's setpoint jumps, the rig's top speed and height range
  person         the closest the rig came to the walking person, and its final distance (runs with the person)
  pilot          (--mission pilot) rounds, seconds in the model per round, what each round wrote and what came of
                 it, how the mission ended (from core/<date>/<time>_pilot/pilot/trace.jsonl)
"""
import argparse
import bisect
import collections
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/'track_fly'/'scripts'))
from audit_gazebo_evaluation import read_drone_radius, read_pillars  # noqa: E402

ARRIVE_M = 0.35


def load_core(run):
    runs = sorted((run/'core').glob('*/*'))
    if not runs:
        return None, [], []
    d = runs[-1]
    summary = json.loads((d/'summary.json').read_text()) if (d/'summary.json').exists() else None
    lines = lambda f: [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []  # noqa
    return summary, lines(d/'ticks.jsonl'), lines(d/'events.jsonl')


def load_pilot(run):
    runs = sorted((run/'core').glob('*/*/pilot/trace.jsonl'))
    if not runs:
        return []
    return [json.loads(x) for x in runs[-1].read_text().splitlines() if x.strip()]


def pilot_summary(rounds, summary):
    m = (summary or {}).get('mission') or {}
    secs = [r['model_s'] for r in rounds if r.get('model_s') is not None]
    outcomes = collections.Counter((r.get('outcome') or '?').split(':')[0] for r in rounds)
    return {'model_rounds': len(rounds), 'model_s_per_round': secs,
            'model_s_median': round(sorted(secs)[len(secs)//2], 1) if secs else None,
            'outcomes': dict(outcomes), 'retried_rounds': sum(bool(r.get('retried')) for r in rounds),
            'ended': {'state': m.get('state'), 'result': m.get('result')},
            'rounds': [{'round': r['round'], 'model_s': r.get('model_s'), 'thought': r.get('thought'),
                        'pose': r.get('pose'), 'done': r.get('done') or None,
                        'world_goal': (r.get('move') or {}).get('xyz'), 'outcome': r.get('outcome')} for r in rounds]}


def analyze(run):
    run = Path(run)
    rec = json.loads((run/'perception.json').read_text())
    manifest = json.loads((run/'run.json').read_text()) if (run/'run.json').exists() else {}
    summary, ticks, events = load_core(run)
    truth = rec.get('odometry_ground_truth') or []
    try:
        pillars = read_pillars(run/'world.sdf') if (run/'world.sdf').exists() else []
    except ValueError:                       # a scene without the pillar course (scripts/gazebo_scenes.py)
        pillars = []
    radius = read_drone_radius(run/'drone_model.sdf') if (run/'drone_model.sdf').exists() else .55
    goals = [g['message'] for g in rec.get('goal_messages', []) if not g['message'].get('cancel')]
    first_goal_ns = next((g['received_ns'] for g in rec.get('goal_messages', []) if not g['message'].get('cancel')), None)
    out = {'run': run.name, 'mission': manifest.get('mission'), 'point': manifest.get('point'),
           'instruction': manifest.get('instruction') or None}
    m = (summary or {}).get('mission') or {}
    out['mission_state'] = m.get('state') or (ticks[-1]['state'] if ticks else None)
    out['mission_result'] = m.get('result')
    goal = (m.get('goal') or {}).get('target_w') or (goals[-1]['xyz'] if goals else None)
    out['goal_xyz'] = goal
    out['goals_sent_to_super'] = len({g['id'] for g in goals})
    out['goal_messages'] = len(rec.get('goal_messages', []))
    after = [d for d in truth if first_goal_ns is None or d['stamp_ns'] >= first_goal_ns]
    if goal is not None and after:
        hz = [math.dist(d['position'][:2], goal[:2]) for d in after]
        vz = [abs(d['position'][2]-goal[2]) for d in after]
        hit = next((d['stamp_ns'] for d, h, v in zip(after, hz, vz) if h <= ARRIVE_M and v <= ARRIVE_M), None)
        out.update(reached=hit is not None,
                   time_to_reach_s=None if hit is None else round((hit-after[0]['stamp_ns'])*1e-9, 1),
                   start_distance_m=round(hz[0], 2), final_distance_m=round(hz[-1], 2), closest_m=round(min(hz), 2),
                   final_height_error_m=round(vz[-1], 2))
    if after:
        out['flown_m'] = round(sum(math.dist(a['position'], b['position']) for a, b in zip(after, after[1:])), 2)
        out['max_speed_m_s'] = round(max(math.hypot(*d['linear_velocity'][:2]) for d in after), 2)
        out['height_range_m'] = [round(min(d['position'][2] for d in after), 2),
                                 round(max(d['position'][2] for d in after), 2)]
        if pillars:
            out['closest_pillar_clearance_m'] = round(min(
                min(math.dist(d['position'][:2], (x, y))-r for _, x, y, r in pillars)-radius for d in after), 2)
    # this stack's gate
    sent = [t['sent'] for t in ticks if t.get('sent')]
    held = [s for s in sent if s.get('held')]
    out['gate'] = {'ticks_logged': len(ticks), 'setpoints': len(sent), 'held': len(held),
                   'hold_reasons': dict(collections.Counter('; '.join(s.get('reasons') or []) for s in held)
                                        .most_common(6)),
                   'clamps': dict(collections.Counter(r for s in sent if not s.get('held') for r in s.get('reasons') or [])
                                  .most_common(6)),
                   'setpoint_modes': dict(collections.Counter((t.get('setpoint') or {}).get('mode') for t in ticks))}
    out['core_events'] = [e.get('msg') for e in events if e.get('kind') in ('state', 'super', 'frame_reset', 'reflex')][-12:]
    # Track Fly
    status = [s for s in rec.get('shadow_status', []) if first_goal_ns is None or s['stamp_ns'] >= first_goal_ns]
    out['track_fly'] = {'states': dict(collections.Counter(s.get('state') for s in status)),
                        'goal_source': dict(collections.Counter(s.get('goal_source') for s in status)),
                        'hold_reasons': dict(collections.Counter(s.get('reason') for s in status if s.get('state') in (
                            'HOLD', 'INHIBIT', 'NO_TARGET')).most_common(6)),
                        'limits': dict(collections.Counter(x for s in status for x in s.get('limits') or []))}
    commands = [c for c in rec.get('super_commands', []) if first_goal_ns is None or c['stamp_ns'] >= first_goal_ns]
    jumps = [(round((b['stamp_ns']-commands[0]['stamp_ns'])*1e-9, 1), round(math.dist(a['position'], b['position']), 2))
             for a, b in zip(commands, commands[1:])
             if math.dist(a['position'], b['position']) > .05+2.5*(b['stamp_ns']-a['stamp_ns'])*1e-9]
    out['super'] = {'setpoints': len(commands), 'trajectories': len({c['trajectory_id'] for c in commands}),
                    'setpoint_jump_count': len(jumps), 'setpoint_jumps_s_m': jumps[:10]}
    rig = rec.get('actuator_commands', [])
    out['rig'] = {'commands': len(rig), 'moving': sum(any(abs(v) > 1e-6 for v in c['linear_flu']) for c in rig),
                  'gated_setpoints_seen': len(rec.get('agentic_setpoints', []))}
    actor = rec.get('actor_pose_evaluation') or []
    if actor and after:
        ts = [a['stamp_ns'] for a in actor]
        near = []
        for d in after:
            i = min(bisect.bisect_left(ts, d['stamp_ns']), len(ts)-1)
            if abs(ts[i]-d['stamp_ns']) < 5e8:
                near.append(math.dist(d['position'][:2], actor[i]['position'][:2]))
        if near:
            out['person'] = {'closest_m': round(min(near), 2), 'final_m': round(near[-1], 2)}
    truth = manifest.get('scene_truth')
    if truth and after:
        sys.path.insert(0, str(ROOT/'scripts'))
        from gazebo_scenes import box_distance
        b = truth['box']
        to_box = [box_distance(d['position'][:2], b['center_xyz'], b['size_xyz'])-radius for d in after]
        to_person = [math.dist(d['position'][:2], truth['person_xy']) for d in after]
        out['scene'] = {'scene': truth['scene'], 'rig_radius_m': radius,
                        'box_clearance_closest_m': round(min(to_box), 2), 'box_clearance_final_m': round(to_box[-1], 2),
                        'person_closest_m': round(min(to_person), 2), 'person_final_m': round(to_person[-1], 2),
                        'person_keepout_respected': min(to_person) >= 2.0,
                        'final_xy': [round(v, 2) for v in after[-1]['position'][:2]],
                        'note': 'simulation truth, for scoring only; box clearance is from the rig\'s edge '
                                '(rig radius subtracted), person distances from the rig\'s centre'}
    if manifest.get('mission') == 'pilot':
        out['model_server'] = manifest.get('model_server')
        out['pilot'] = pilot_summary(load_pilot(run), summary)
    out['limitations'] = manifest.get('limitations')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    res = [analyze(r) for r in args.runs]
    text = json.dumps(res if len(res) > 1 else res[0], indent=1)
    if args.output:
        args.output.write_text(text+'\n')
    print(text)


if __name__ == '__main__':
    main()
