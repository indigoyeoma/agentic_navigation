#!/usr/bin/env python3
"""Render synchronized camera, actual LiDAR occupancy and Gazebo overview views."""
import argparse
import base64
from bisect import bisect_right
import json
import math
from pathlib import Path
import subprocess
import textwrap
import zlib

import cv2
import numpy as np

from render_gazebo_preview import Video


BG = (26, 23, 20)
TEXT = (231, 236, 242)
MUTED = (158, 172, 187)
UNKNOWN = (59, 51, 45)
FREE = (222, 225, 226)
OCCUPIED = (66, 64, 196)
DRONE = (245, 217, 66)
PERSON = (64, 222, 255)
BELIEF = (55, 141, 245)
GREEN = (113, 221, 124)


def label(frame, value, xy, size=.55, color=TEXT, thickness=1):
    cv2.putText(frame, value, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color,
                thickness, cv2.LINE_AA)


class Table:
    def __init__(self, rows):
        self.rows = sorted(rows, key=lambda row: row['stamp_ns'])
        self.times = [row['stamp_ns'] for row in self.rows]

    def index(self, stamp):
        return bisect_right(self.times, stamp)-1

    def at(self, stamp, max_age_ns=None):
        index = self.index(stamp)
        if index < 0:
            return None
        row = self.rows[index]
        if max_age_ns is not None and stamp-row['stamp_ns'] > max_age_ns:
            return None
        return row


def decode_map(row):
    width, height = row['width'], row['height']
    if (type(width) is not int or type(height) is not int or
            not 0 < width <= 1000 or not 0 < height <= 1000 or width*height > 100_000 or
            row.get('encoding') != 'row-major-int8-zlib-base64' or
            row.get('frame') != 'track_fly_world' or
            not math.isfinite(row['resolution']) or row['resolution'] <= 0):
        raise ValueError('invalid recorded occupancy geometry or encoding')
    origin = row['origin_xyz']
    rotation = row['origin_rotation_xyzw']
    if (len(origin) != 3 or not all(math.isfinite(v) for v in origin) or
            len(rotation) != 4 or not all(math.isfinite(v) for v in rotation) or
            any(abs(v) > 1e-6 for v in rotation[:3]) or abs(abs(rotation[3])-1.) > 1e-6):
        raise ValueError('unsupported recorded occupancy origin rotation')
    decoder = zlib.decompressobj()
    raw = decoder.decompress(base64.b64decode(row['data'], validate=True), width*height+1)
    if len(raw) != width*height or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError('invalid recorded occupancy payload length')
    cells = np.frombuffer(raw, dtype=np.int8).reshape(height, width)
    if not np.isin(cells, (-1, 0, 100)).all():
        raise ValueError('unsupported recorded occupancy values')
    return cells


def measured_actor_speed(table, stamp):
    end = table.index(stamp)
    if end < 1 or stamp-table.times[end] > 300_000_000:
        return None
    start = max(0, bisect_right(table.times, table.times[end]-500_000_000)-1)
    dt = (table.times[end]-table.times[start])*1e-9
    if dt < .2:
        return None
    return math.dist(table.rows[end]['position'][:2], table.rows[start]['position'][:2])/dt


def controller_text(row, state):
    if row is None:
        return 'Waiting for camera, target and planner'
    data = row['data']
    reason = data['reason']
    if reason == 'bounded Gazebo-only sample':
        return 'Following the selected person'
    if 'acknowledg' in reason or 'trajectory generation' in reason:
        return 'Waiting for a fresh planned path'
    if 'goal missing or stale' in reason:
        return 'Pausing while choosing a new view'
    if reason == 'operator enable required or fault latched':
        fault = data.get('first_fault_reason')
        return ('Stopped: '+fault) if fault else ('Target lost - stopped' if state == 'lost' else 'Motion stopped')
    return reason


def map_panel(row, stamp, tables, target, cache):
    panel = np.full((352, 704, 3), UNKNOWN, np.uint8)
    if row is None:
        label(panel, 'LiDAR map not recorded', (201, 168), .75)
        label(panel, 'Waiting for recorded LiDAR scans', (176, 198), .55, MUTED)
        return panel
    key = row['stamp_ns']
    if key != cache.get('stamp'):
        cells = decode_map(row)
        colors = np.empty((*cells.shape, 3), np.uint8)
        colors[cells == -1] = UNKNOWN
        colors[cells == 0] = FREE
        colors[cells == 100] = OCCUPIED
        cache.update(stamp=key, image=cv2.resize(np.flipud(colors), (704, 352), interpolation=cv2.INTER_NEAREST))
    panel = cache['image'].copy()
    ox, oy = row['origin_xyz'][:2]
    extent_x, extent_y = row['width']*row['resolution'], row['height']*row['resolution']
    sx, sy = 704/extent_x, 352/extent_y

    def xy(point):
        return (round((point[0]-ox)*sx), round((oy+extent_y-point[1])*sy))

    for x in range(math.ceil(ox), math.floor(ox+extent_x)+1, 2):
        u = xy((x, oy))[0]
        cv2.line(panel, (u, 0), (u, 351), (123, 130, 139), 1)
    for y in range(math.ceil(oy), math.floor(oy+extent_y)+1, 2):
        v = xy((ox, y))[1]
        cv2.line(panel, (0, v), (703, v), (123, 130, 139), 1)
    for name, color in (('odometry_ground_truth', DRONE), ('actor_pose_evaluation', PERSON)):
        table = tables[name]
        finish = table.index(stamp)+1
        points = np.array([xy(r['position']) for r in table.rows[:finish]], dtype=np.int32)
        if len(points) > 1:
            cv2.polylines(panel, [points.reshape(-1,1,2)], False, color, 2, cv2.LINE_AA)
    drone = tables['odometry_ground_truth'].at(stamp, 300_000_000)
    if drone:
        center = xy(drone['position'])
        qx, qy, qz, qw = drone['rotation_xyzw']
        yaw = math.atan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz))
        cv2.circle(panel, center, max(5, round(.55*sx)), DRONE, 2, cv2.LINE_AA)
        arrow = (round(center[0]+19*math.cos(yaw)), round(center[1]-19*math.sin(yaw)))
        cv2.arrowedLine(panel, center, arrow, DRONE, 2, cv2.LINE_AA, tipLength=.4)
    person = tables['actor_pose_evaluation'].at(stamp, 300_000_000)
    if person:
        cv2.circle(panel, xy(person['position']), 5, PERSON, -1, cv2.LINE_AA)
    if target:
        center = xy(target['position'])
        color = BELIEF if target['status'] != 'lost' else OCCUPIED
        if target['status'] != 'lost':
            axes = tuple(max(2, min(300, round(math.sqrt(v)*scale)))
                         for v, scale in zip(target['position_variance'][:2], (sx,sy)))
            cv2.ellipse(panel, center, axes, 0, 0, 360, color, 1, cv2.LINE_AA)
        cv2.drawMarker(panel, center, color, cv2.MARKER_DIAMOND, 15, 2, cv2.LINE_AA)
    age = (stamp-row['stamp_ns'])*1e-9
    label(panel, f'Scan age {age:.2f} s | 2 m grid', (12, 25), .48,
          (25,32,42) if age <= .75 else OCCUPIED, 1)
    if age > .75:
        cv2.rectangle(panel, (454, 6), (696, 33), (32,36,47), -1)
        label(panel, 'MAP UPDATE DELAYED', (464, 25), .45, PERSON)
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start', type=float, default=0., help='first source simulation second')
    parser.add_argument('--until', type=float, default=600., help='last source simulation second')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a new output path')
    data = json.loads((args.recording/'perception.json').read_text())
    manifest = json.loads((args.recording/'run.json').read_text())
    camera = Video(args.recording/'perception_camera.mp4', data['images'])
    overview = Video(args.recording/'perception_overview.mp4', data['overview_images'])
    first = max(camera.times[0], overview.times[0], round(args.start*1e9))
    last = min(camera.times[-1], overview.times[-1], round(args.until*1e9))
    if last <= first:
        parser.error('requested interval does not overlap both recorded videos')
    tables = {name:Table(data.get(name, [])) for name in ('targets','detections','controller_status',
        'odometry_ground_truth','actor_pose_evaluation','observed_maps')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw = args.output.with_name(args.output.stem+'.rendering.mp4')
    if raw.exists():
        parser.error('temporary output already exists')
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*'mp4v'), 15., (1280,736))
    if not writer.isOpened():
        raise RuntimeError('video encoder unavailable')
    cache = {}
    try:
        for stamp in range(first, last+1, round(1e9/15)):
            frame = np.full((736,1280,3), BG, np.uint8)
            label(frame, 'PERSON FOLLOWING | GAZEBO', (16,30), .86, TEXT, 2)
            label(frame, f'Simulation {stamp/1e9:6.1f} s', (1024,30), .65)
            human_peak = manifest.get('human_designed_peak_m_s', .75)
            label(frame, f'Camera + observed LiDAR map | Person peak {human_peak:.2f} m/s', (16,54), .53, MUTED)
            label(frame, 'FRONT CAMERA', (16,78), .57, GREEN, 1)
            label(frame, 'LIDAR OCCUPANCY MAP', (544,78), .57, DRONE, 1)
            rgb = camera.at(stamp)
            boxes = tables['detections'].at(stamp, 200_000_000)
            if boxes:
                for box in boxes['boxes']:
                    x,y = box['center_xy']; w,h = box['size_xy']
                    cv2.rectangle(rgb, (round(x-w/2),round(y-h/2)),
                                  (round(x+w/2),round(y+h/2)), GREEN, 2)
                    label(rgb, f"person {max(box['scores'], default=0.):.2f}",
                          (max(0,round(x-w/2)), max(18,round(y-h/2)-5)), .5, GREEN, 2)
            frame[88:472,16:528] = cv2.resize(rgb,(512,384))
            row = tables['targets'].at(stamp, 500_000_000)
            target = row.get('target') if row else None
            state = target['status'] if target else 'waiting'
            map_row = tables['observed_maps'].at(stamp)
            frame[88:440,544:1248] = map_panel(map_row,stamp,tables,target,cache)
            for x, color, title in ((544,UNKNOWN,'Unknown'),(670,FREE,'Observed free'),(851,OCCUPIED,'Occupied')):
                cv2.rectangle(frame,(x,454),(x+16,470),color,-1)
                label(frame,title,(x+24,468),.46,MUTED)
            label(frame,'Drone', (544,493),.48,DRONE)
            label(frame,'Person (simulator)', (644,493),.48,PERSON)
            label(frame,'Estimate + uncertainty', (856,493),.48,BELIEF)
            label(frame, 'GAZEBO WORLD (EVALUATION VIEW)', (16,499), .47, MUTED)
            frame[508:724,16:400] = cv2.resize(overview.at(stamp),(384,216))
            titles = {'tracking':'PERSON TRACKED','predicted':'PREDICTING / REACQUIRING',
                      'acquiring':'CONFIRMING PERSON','lost':'PERSON LOST','waiting':'WAITING FOR SELECTION'}
            state_color = GREEN if state == 'tracking' else (OCCUPIED if state == 'lost' else PERSON)
            identity = f" | ID {target['track_id']}" if target else ''
            label(frame,titles[state]+identity,(424,535),.77,state_color,2)
            odom = tables['odometry_ground_truth'].at(stamp,300_000_000)
            drone_speed = math.sqrt(sum(v*v for v in odom['linear_velocity'])) if odom else None
            person_speed = measured_actor_speed(tables['actor_pose_evaluation'],stamp)
            speed_text = lambda value: f'{value:.2f} m/s' if value is not None else 'unavailable'
            label(frame,f'Drone speed {speed_text(drone_speed)} | Person speed {speed_text(person_speed)}',
                  (424,570),.57)
            if target:
                age = (stamp-target['last_observed_ns'])*1e-9
                std = math.sqrt(max(target['position_variance']))
                label(frame,f'Last 3D observation {age:.2f} s ago | Uncertainty {std:.2f} m (1 sigma)',
                      (424,600),.51,MUTED)
            reason = controller_text(tables['controller_status'].at(stamp,2_000_000_000),state)
            for i,line in enumerate(textwrap.wrap('Controller: '+reason,78)[:2]):
                label(frame,line,(424,641+25*i),.53)
            label(frame,'Map: LiDAR returns only. Markers and trails: simulator poses + person belief.',
                  (424,718),.44,MUTED)
            writer.write(frame)
    finally:
        writer.release()
        camera.cap.release(); overview.cap.release()
    subprocess.run(['ffmpeg','-v','error','-n','-i',str(raw),'-c:v','libx264','-preset','fast',
                    '-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(args.output)],check=True)
    raw.unlink()
    print(args.output)


if __name__ == '__main__':
    main()
