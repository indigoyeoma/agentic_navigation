#!/usr/bin/env python3
"""Save periodic snapshots of the Track Fly dashboard: state JSON, camera view, map view.

    scripts/sample_dashboard.py --output /tmp/snapshots --interval 2 --count 30

Read-only: it only issues HTTP GET requests to the dashboard. The summary it
prints at the end counts the follower states it saw and the range of proposed
commands, which is a quick way to confirm the pipeline produced commands.
"""
import argparse
import collections
import json
from pathlib import Path
import time
import urllib.error
import urllib.request


def fetch(url, timeout=3.):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--url', default='http://127.0.0.1:8097')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--interval', type=float, default=2.)
    parser.add_argument('--count', type=int, default=30)
    parser.add_argument('--images-every', type=int, default=5, help='save the two views every N samples')
    args = parser.parse_args()
    if not .2 <= args.interval <= 60 or not 1 <= args.count <= 5000 or args.images_every < 1:
        parser.error('interval 0.2..60 s, count 1..5000, images-every >= 1')
    args.output.mkdir(parents=True, exist_ok=True)
    states, commands, records = collections.Counter(), [], []
    for index in range(args.count):
        started = time.time()
        try:
            state = json.loads(fetch(args.url + '/state.json'))
        except (urllib.error.URLError, OSError, ValueError) as exc:
            records.append({'t': started, 'error': str(exc)})
            states['(dashboard unreachable)'] += 1
        else:
            shadow = state.get('shadow_status')
            fresh = shadow is not None and shadow.get('age_s', 9) < 1.5
            record = {'t': started, 'state': shadow['state'] if fresh else None,
                      'reason': shadow['reason'] if fresh else None,
                      'command': shadow['command'] if fresh else None,
                      'limits': shadow['limits'] if fresh else None,
                      'gap_m': (shadow.get('details') or {}).get('gap_m') if fresh else None,
                      'tracker': (state.get('tracker') or {}).get('status'),
                      'candidates': state.get('candidates'),
                      'rates_hz': {k: v.get('hz') for k, v in (state.get('rates') or {}).items()},
                      'map_ms': (shadow.get('stats') or {}).get('map_ms') if fresh else None,
                      'plan_ms': (shadow.get('stats') or {}).get('plan_ms') if fresh else None}
            records.append(record)
            states[record['state'] or '(follower not running)'] += 1
            if fresh:
                commands.append(shadow['command'])
            if index % args.images_every == 0:
                (args.output/f'state_{index:04d}.json').write_text(json.dumps(state, indent=1))
                for view in ('camera', 'map'):
                    try:
                        (args.output/f'{view}_{index:04d}.jpg').write_bytes(fetch(f'{args.url}/{view}.jpg'))
                    except (urllib.error.URLError, OSError):
                        pass
        time.sleep(max(0., args.interval-(time.time()-started)))
    moving = [c for c in commands if abs(c['forward_m_s']) + abs(c['left_m_s']) > 1e-3]
    summary = {
        'samples': len(records), 'states': dict(states),
        'commands_with_translation': len(moving),
        'max_forward_m_s': max((c['forward_m_s'] for c in commands), default=None),
        'min_forward_m_s': min((c['forward_m_s'] for c in commands), default=None),
        'max_abs_left_m_s': max((abs(c['left_m_s']) for c in commands), default=None),
        'max_abs_yaw_rate_rad_s': max((abs(c['yaw_rate_rad_s']) for c in commands), default=None),
    }
    (args.output/'samples.json').write_text(json.dumps({'summary': summary, 'records': records}, indent=1))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
