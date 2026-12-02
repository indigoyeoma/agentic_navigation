#!/usr/bin/env python3
"""Combine recorded Gazebo camera/overview views on their source-time timeline."""
import argparse
from bisect import bisect_right
import json
import math
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import cv2
import numpy as np


class Video:
    def __init__(self, path, metadata):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened() or not metadata:
            raise ValueError('missing video or source timestamp metadata: ' + str(path))
        self.times = [row['stamp_ns'] for row in metadata]
        self.index = -1
        self.frame = None

    def at(self, stamp):
        wanted = max(0, bisect_right(self.times, stamp)-1)
        while self.index < wanted:
            ok, frame = self.cap.read()
            if not ok:
                raise ValueError('video ended before its recorded source timestamps')
            self.frame, self.index = frame, self.index+1
        return self.frame.copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--until', type=float, default=30., help='source simulation time, in seconds')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a new output path')
    data = json.loads((args.recording / 'perception.json').read_text())
    manifest = json.loads((args.recording / 'run.json').read_text())
    planner_name = 'visibility-aware path' if manifest.get('visibility_aware') else 'viewpoint path'
    camera = Video(args.recording / 'perception_camera.mp4', data['images'])
    overview = Video(args.recording / 'perception_overview.mp4', data['overview_images'])
    world_path = args.recording / 'world.sdf'
    overview_pose = overview_fov = None
    course_title = 'Spacious course'
    pillar_count = None
    if world_path.exists():
        world = ET.parse(world_path)
        pillar_count = len(world.findall("./world/model[@name='pillar_course']/link"))
        model = world.find("./world/model[@name='overview_camera']")
        if model is not None:
            overview_pose = [float(v) for v in model.findtext('pose').split()]
            overview_fov = float(model.findtext('./link/sensor/camera/horizontal_fov'))
        actor_poses = world.findall("./world/actor[@name='person']/script/trajectory/waypoint/pose")
        if len({float(pose.text.split()[1]) for pose in actor_poses}) > 2:
            course_title = 'Clockwise inward spiral'
    first = max(camera.times[0], overview.times[0])
    last = min(camera.times[-1], overview.times[-1], int(args.until*1e9))
    if last <= first:
        parser.error('requested time window does not overlap the videos')
    tables = {}
    for name in ('targets', 'detections', 'controller_status', 'actuator_commands',
                 'odometry_ground_truth', 'actor_pose_evaluation'):
        rows = sorted(data.get(name, []), key=lambda r: r['stamp_ns'])
        tables[name] = ([r['stamp_ns'] for r in rows], rows)

    def at(name, stamp):
        times, rows = tables[name]
        index = bisect_right(times, stamp)-1
        return rows[index] if index >= 0 else None

    def label(frame, text, xy, size=.65, color=(232, 237, 244), width=1):
        cv2.putText(frame, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, width, cv2.LINE_AA)

    def mark_position(frame, row, stamp, title, color):
        # These labels use recorded simulator poses only on the evaluation
        # overview. The drone-camera panel still uses actual detections.
        if (overview_pose is None or not row or
                not 0 <= stamp-row['stamp_ns'] <= 200_000_000):
            return
        x, y, z, roll, pitch, yaw = overview_pose
        cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll),
                                math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw))
        rotation = np.array(((cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr),
                             (sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr),
                             (-sp, cp*sr, cp*cr)))
        forward, left, up = rotation.T @ (np.asarray(row['position'])-(x,y,z))
        if forward <= 0:
            return
        height, width = frame.shape[:2]
        focal = width/(2*math.tan(overview_fov/2))
        u, v = round(width/2-focal*left/forward), round(height/2-focal*up/forward)
        if 0 <= u < width and 0 <= v < height:
            cv2.circle(frame, (u,v), 9, color, 2, cv2.LINE_AA)
            label(frame, title, (u+12, v-7), .65, color, 2)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw = args.output.with_name(args.output.stem + '.rendering.mp4')
    if raw.exists():
        parser.error('temporary rendering path exists')
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*'mp4v'), 15., (1280, 720))
    if not writer.isOpened():
        raise RuntimeError('video encoder unavailable')
    try:
        for stamp in range(first, last+1, round(1e9/15)):
            frame = np.full((720, 1280, 3), (27, 24, 20), dtype=np.uint8)
            label(frame, 'PERSON-FOLLOWING DRONE | GAZEBO PROTOTYPE', (22, 36), .86, width=2)
            if manifest.get('course') == 'spacious':
                cap = manifest.get('drone_speed_cap_m_s', .4)
                human_speed = manifest.get('human_designed_peak_m_s', .75)
                label(frame, f'{course_title} | Person peak {human_speed:.2f} m/s | Drone cap {cap:.2f} m/s', (22, 68), .65)
                overview_label = f'Overview: 50 x 36 m course, {pillar_count} pillars'
            else:
                label(frame, f'Rendered camera -> person belief -> {planner_name} -> drone motion', (22, 68), .61)
                overview_label = 'Overview: drone, walking person and dense pillars'
            label(frame, overview_label, (20, 106), .58)
            label(frame, 'Drone camera: actual person detections', (746, 106), .58)
            overview_frame = overview.at(stamp)
            mark_position(overview_frame, at('odometry_ground_truth', stamp), stamp, 'Drone', (255,225,80))
            mark_position(overview_frame, at('actor_pose_evaluation', stamp), stamp, 'Person', (65,225,255))
            label(overview_frame, 'Labels: simulator positions', (16,30), .6, (35,45,35), 2)
            wide = cv2.resize(overview_frame, (704, 396))
            small = camera.at(stamp)
            detection = at('detections', stamp)
            if detection and 0 <= stamp-detection['stamp_ns'] <= 200_000_000:
                for box in detection['boxes']:
                    x, y = box['center_xy']; w, h = box['size_xy']
                    cv2.rectangle(small, (round(x-w/2), round(y-h/2)),
                                  (round(x+w/2), round(y+h/2)), (90, 230, 110), 2)
                    score = max(box['scores'], default=0.)
                    label(small, f'person {score:.2f}', (max(0, round(x-w/2)), max(18, round(y-h/2)-7)), .5,
                          (90, 230, 110), 2)
            frame[120:516, 16:720] = wide
            frame[120:516, 736:1264] = cv2.resize(small, (528, 396))
            target_row, status = at('targets', stamp), at('controller_status', stamp)
            target = target_row.get('target') if target_row else None
            state = target['status'] if target else 'waiting for selection'
            color = (100, 225, 120) if state == 'tracking' else (65, 194, 245)
            if state == 'lost': color = (100, 110, 245)
            identity = f" | selected ID {target['track_id']}" if target else ''
            label(frame, f'Simulation time {stamp/1e9:5.1f} s', (22, 551), .68)
            label(frame, state.upper()+identity, (400, 551), .68, color, 2)
            reason = status['data']['reason'] if status else 'Starting camera, tracker and planner'
            if reason == 'bounded Gazebo-only sample':
                reason = 'Following the selected person'
            elif 'acknowledg' in reason:
                reason = 'Updating the planned path'
            elif 'goal missing or stale' in reason:
                reason = 'Pausing while choosing a new view'
            elif reason == 'operator enable required or fault latched':
                reason = 'Target lost - stopped' if state == 'lost' else 'Stopped - planner update needed'
            label(frame, 'Controller: '+reason[:94], (22, 586), .6)
            command = at('actuator_commands', stamp)
            velocity = command['linear_flu'] if command else (0., 0., 0.)
            odom = at('odometry_ground_truth', stamp)
            measured = (f"{math.sqrt(sum(v*v for v in odom['linear_velocity'])):.2f} m/s"
                        if odom and 0 <= stamp-odom['stamp_ns'] <= 200_000_000 else 'unavailable')
            label(frame, f'Drone speed (measured): {measured} | Command (m/s): forward {velocity[0]:+.2f}, left {velocity[1]:+.2f}',
                  (22, 619), .6)
            camera_detail = ('RGB + flat-floor estimate' if manifest.get('person_input') == 'rgb'
                             else 'RGB + depth')
            steps = [('CAMERA', camera_detail), ('TRACKER', 'position + prediction'),
                     ('PLANNER', 'view + obstacle route'), ('DRONE', 'follow / pause / resume')]
            for i, (title, detail) in enumerate(steps):
                x = 22+i*316
                cv2.rectangle(frame, (x, 641), (x+294, 705), (64, 59, 49), -1)
                label(frame, title, (x+12, 665), .53, (100, 220, 220), 1)
                label(frame, detail, (x+12, 691), .49)
            writer.write(frame)
    finally:
        writer.release()
        camera.cap.release(); overview.cap.release()
    subprocess.run(['ffmpeg', '-v', 'error', '-n', '-i', str(raw), '-c:v', 'libx264',
                    '-preset', 'fast', '-crf', '22', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                    str(args.output)], check=True)
    raw.unlink()
    print(args.output)


if __name__ == '__main__':
    main()
