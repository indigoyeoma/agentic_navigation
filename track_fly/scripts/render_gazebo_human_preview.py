#!/usr/bin/env python3
"""Render a source-time human-only preview from recorded Gazebo overview frames."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from render_gazebo_preview import Video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--until', type=float, default=32., help='last source simulation time in seconds')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a new output path')
    data = json.loads((args.recording / 'perception.json').read_text())
    run = json.loads((args.recording / 'run.json').read_text())
    speed = run['actor_speed_multiplier']
    if not isinstance(speed, (float, int)) or not math.isfinite(speed) or speed <= 0:
        parser.error('actor_speed_multiplier must be positive and finite')
    overview = Video(args.recording / 'perception_overview.mp4', data['overview_images'])
    rows = sorted(data['actor_pose_evaluation'], key=lambda row: row['stamp_ns'])
    if not rows:
        parser.error('recording has no actor evaluation poses')
    world = ET.parse(args.recording / 'world.sdf')
    model = world.find("./world/model[@name='overview_camera']")
    x, y, z, roll, pitch, yaw = map(float, model.findtext('pose').split())
    fov = float(model.findtext('./link/sensor/camera/horizontal_fov'))
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch),
                                math.sin(pitch), math.cos(yaw), math.sin(yaw))
    rotation = np.array(((cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr),
                         (sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr),
                         (-sp, cp*sr, cp*cr)))

    def project(row, width, height):
        forward, left, up = rotation.T @ (np.asarray(row['position'])-(x, y, z))
        if forward <= 0:
            return None
        focal = width/(2*math.tan(fov/2))
        u, v = round(width/2-focal*left/forward), round(height/2-focal*up/forward)
        return (u, v) if 0 <= u < width and 0 <= v < height else None

    first = max(overview.times[0], rows[0]['stamp_ns'])
    last = min(overview.times[-1], int(args.until*1e9))
    if last <= first:
        parser.error('requested time window does not overlap overview and actor data')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw = args.output.with_name(args.output.stem + '.rendering.mp4')
    if raw.exists():
        parser.error('temporary rendering path exists')
    sample = overview.at(first)
    height, width = sample.shape[:2]
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*'mp4v'), 15., (width, height+104))
    if not writer.isOpened():
        raise RuntimeError('video encoder unavailable')
    idx, trail = 0, []
    try:
        for stamp in range(first, last+1, round(1e9/15)):
            frame = overview.at(stamp)
            while idx < len(rows) and rows[idx]['stamp_ns'] <= stamp:
                row = rows[idx]
                point = project(row, width, height)
                if point is not None:
                    if trail and row['stamp_ns']-trail[-1][1] <= 500_000_000:
                        cv2.line(frame, trail[-1][0], point, (15, 206, 255), 3, cv2.LINE_AA)
                    trail.append((point, row['stamp_ns']))
                idx += 1
            for (p0, t0), (p1, t1) in zip(trail, trail[1:]):
                if t1-t0 <= 500_000_000:
                    cv2.line(frame, p0, p1, (15, 206, 255), 3, cv2.LINE_AA)
            if idx and 0 <= stamp-rows[idx-1]['stamp_ns'] <= 200_000_000:
                point = project(rows[idx-1], width, height)
                if point is not None:
                    cv2.circle(frame, point, 10, (15, 206, 255), 3, cv2.LINE_AA)
                    cv2.putText(frame, 'PERSON', (point[0]+14, point[1]-9),
                                cv2.FONT_HERSHEY_SIMPLEX, .55, (15, 206, 255), 2, cv2.LINE_AA)
            canvas = np.full((height+104, width, 3), (26, 24, 22), dtype=np.uint8)
            canvas[68:68+height] = frame
            cv2.putText(canvas, f'HUMAN ROUTE PREVIEW | {speed:g}x SPEED', (20, 43),
                        cv2.FONT_HERSHEY_SIMPLEX, .9, (245, 245, 245), 2, cv2.LINE_AA)
            cv2.putText(canvas, f'Gazebo simulation {stamp/1e9:.1f} s | Marker and trail: simulator pose',
                        (18, height+94), cv2.FONT_HERSHEY_SIMPLEX, .55, (210, 215, 225), 1, cv2.LINE_AA)
            writer.write(canvas)
    finally:
        writer.release()
        overview.cap.release()
    subprocess.run(['ffmpeg', '-v', 'error', '-n', '-i', str(raw), '-c:v', 'libx264',
                    '-preset', 'fast', '-crf', '22', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                    str(args.output)], check=True)
    raw.unlink()
    print(args.output)


if __name__ == '__main__':
    main()
