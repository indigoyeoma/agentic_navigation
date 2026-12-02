#!/usr/bin/env python3
"""A headless live view of the Livox adapter's world cloud, in a browser on any computer that can reach this one.

    python3 scripts/native_drivers/lidar_view.py --port 8099 [--bench-pose 0.9]

Serves http://<this computer>:<port>/?t=<token> (the token is printed at start; without it the page refuses):
a top view and a side view of the voxel world (/track_fly/lidar/voxel_world: the cubes of the last seconds, grey to
coloured by height) under the current scan (/track_fly/lidar/world_cloud, bright), with the adapter's status (rate,
points in / kept / published, cubes in the world, processing time, backend) and the ground height.

--bench-pose Z publishes a fixed vehicle pose (track_fly_world -> base_link at height Z, level, heading 0) on
/track_fly/vehicle/odometry, for a LiDAR test without the autopilot: the adapter needs a pose to place the scan.
Read-only otherwise: it subscribes to the cloud, the status and the ground, and publishes nothing else.
"""
import argparse
import json
import math
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String

PAGE = """<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>LiDAR live</title><style>
body{margin:0;background:#111;color:#ddd;font:13px system-ui,sans-serif}
#bar{padding:6px 10px;display:flex;flex-wrap:wrap;gap:14px;background:#1b1b1b}
#bar b{color:#fff}.bad{color:#f66}canvas{display:block;width:100%;background:#000}
#views{display:grid;grid-template-columns:2fr 1fr;gap:4px}@media(max-width:800px){#views{grid-template-columns:1fr}}
.cap{padding:2px 8px;color:#999}
</style></head><body><div id=bar>loading...</div><div id=views>
<div><div class=cap>top view (x forward/east, y left/north), 1 grid line = 1 m, drone at the cross; dim cubes = voxel world, bright = this scan</div><canvas id=top height=640></canvas></div>
<div><div class=cap>side view (x, height)</div><canvas id=side height=640></canvas></div></div>
<script>
const T = new URLSearchParams(location.search).get('t'), range = 15;
function color(z, z0){ const h = Math.max(0, Math.min(1, (z - z0 + 0.5) / 3)); return `hsl(${240 - 240*h},90%,55%)`; }
function grid(c, ctx, s, cx, cy){ ctx.strokeStyle='#222'; ctx.lineWidth=1;
  for(let m=-range;m<=range;m++){ ctx.beginPath(); ctx.moveTo(cx+m*s,0); ctx.lineTo(cx+m*s,c.height); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0,cy+m*s); ctx.lineTo(c.width,cy+m*s); ctx.stroke(); } }
async function tick(){
  try{
    const r = await fetch('data?t=' + encodeURIComponent(T)); const d = await r.json();
    const s = d.status || {}, o = d.origin || [0,0,0], z0 = d.ground ? d.ground.z_m : o[2] - 1;
    const age = d.age_s == null ? null : d.age_s;
    document.getElementById('bar').innerHTML = [
      `<span class=${age==null||age>1?'bad':''}>cloud <b>${age==null?'none':age.toFixed(1)+' s ago'}</b></span>`,
      `rate <b>${(s.rate_hz||0).toFixed(1)} Hz</b>`, `points in <b>${s.points_in??'-'}</b>`, `returns <b>${s.returns??'-'}</b>`,
      `kept <b>${s.points_kept??'-'}</b>`, `published <b>${d.n}</b> (${s.voxel_m?('voxels '+s.voxel_m+' m'):'every point'})`,
      `voxel world <b>${d.nw}</b> cubes (${s.world_radius_m||'-'} m sphere)`,
      `processing <b>${s.processing_ms_p50!=null?s.processing_ms_p50.toFixed(2):'-'} ms</b> p50`,
      `backend <b>${s.backend||'-'}</b> ${s.device?'('+s.device+')':''}`, `deskew <b>${s.deskew||'-'}</b>`,
      `ground <b>${d.ground?d.ground.z_m.toFixed(2)+' m':'-'}</b>`].join(' &nbsp; ');
    for (const [id, side] of [['top', false], ['side', true]]){
      const c = document.getElementById(id); c.width = c.clientWidth; const ctx = c.getContext('2d');
      ctx.fillStyle='#000'; ctx.fillRect(0,0,c.width,c.height);
      const s2 = Math.min(c.width, c.height) / (2*range), cx = c.width/2, cy = c.height/2;
      grid(c, ctx, s2, cx, cy);
      const w = d.world || [];
      for (let i = 0; i < w.length; i += 3){
        const x = w[i]-o[0], y = w[i+1]-o[1], z = w[i+2];
        const u = cx + x*s2, v = side ? cy - (z-o[2])*s2 : cy - y*s2;
        const h = Math.max(0, Math.min(1, (z - z0 + 0.5) / 3));
        ctx.fillStyle = `hsla(${240 - 240*h},45%,40%,0.85)`; ctx.fillRect(u-1.5, v-1.5, Math.max(3, 0.2*s2), Math.max(3, 0.2*s2));
      }
      const p = d.points;
      for (let i = 0; i < p.length; i += 3){
        const x = p[i]-o[0], y = p[i+1]-o[1], z = p[i+2];
        const u = cx + x*s2, v = side ? cy - (z-o[2])*s2 : cy - y*s2;
        ctx.fillStyle = color(z, z0); ctx.fillRect(u-1, v-1, 2.5, 2.5);
      }
      ctx.strokeStyle='#fff'; ctx.beginPath(); ctx.moveTo(cx-6,cy); ctx.lineTo(cx+6,cy); ctx.moveTo(cx,cy-6); ctx.lineTo(cx,cy+6); ctx.stroke();
    }
  } catch(e){ document.getElementById('bar').innerHTML = '<span class=bad>no data: '+e+'</span>'; }
  setTimeout(tick, 200);
}
tick();
</script></body></html>"""


class View:
    def __init__(self, node, bench_z):
        self.lock = threading.Lock()
        self.cloud, self.cloud_t, self.status, self.ground, self.origin = None, None, None, None, [0., 0., 0.]
        self.world = None
        node.create_subscription(PointCloud2, '/track_fly/lidar/world_cloud', self.on_cloud, qos_profile_sensor_data)
        node.create_subscription(PointCloud2, '/track_fly/lidar/voxel_world', self.on_world, qos_profile_sensor_data)
        node.create_subscription(String, '/track_fly/lidar/status', self.on_status, 5)
        node.create_subscription(String, '/track_fly/lidar/ground', self.on_ground, 5)
        if bench_z is not None:
            self.odom = node.create_publisher(Odometry, '/track_fly/vehicle/odometry', qos_profile_sensor_data)
            self.bench_z = bench_z
            node.create_timer(0.02, lambda: self.publish_pose(node))
            self.origin = [0., 0., bench_z]

    def publish_pose(self, node):
        m = Odometry()
        m.header.stamp = node.get_clock().now().to_msg()
        m.header.frame_id, m.child_frame_id = 'track_fly_world', 'base_link'
        m.pose.pose.position.z = float(self.bench_z)
        m.pose.pose.orientation.w = 1.0
        self.odom.publish(m)

    def on_cloud(self, msg):
        if msg.point_step != 12 or msg.height != 1:
            return
        xyz = np.frombuffer(bytes(msg.data), dtype='<f4')
        with self.lock:
            self.cloud, self.cloud_t = xyz, time.time()

    def on_world(self, msg):
        if msg.point_step != 12 or msg.height != 1:
            return
        with self.lock:
            self.world = np.frombuffer(bytes(msg.data), dtype='<f4')

    def on_status(self, msg):
        try:
            with self.lock:
                self.status = json.loads(msg.data)
        except ValueError:
            pass

    def on_ground(self, msg):
        try:
            g = json.loads(msg.data)
        except ValueError:
            return
        with self.lock:
            self.ground = {'z_m': g.get('z_m')} if isinstance(g.get('z_m'), (int, float)) else None

    def data(self, max_points=30000):
        with self.lock:
            xyz, t, status, ground, world = self.cloud, self.cloud_t, self.status, self.ground, self.world
        pts = [] if xyz is None else xyz
        n = len(pts) // 3
        if n > max_points:
            pts = pts.reshape(-1, 3)[np.linspace(0, n - 1, max_points).astype(int)].reshape(-1)
        w = [] if world is None else world
        nw = len(w) // 3
        if nw > max_points:
            w = w.reshape(-1, 3)[np.linspace(0, nw - 1, max_points).astype(int)].reshape(-1)
        return {'points': [round(float(v), 2) for v in pts], 'n': n, 'age_s': None if t is None else time.time() - t,
                'world': [round(float(v), 2) for v in w], 'nw': nw,
                'status': status, 'ground': ground, 'origin': self.origin}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8099)
    ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--bench-pose', type=float, default=None, metavar='Z')
    a = ap.parse_args()
    token = secrets.token_urlsafe(9)
    rclpy.init()
    node = rclpy.create_node('lidar_view')
    view = View(node, a.bench_pose)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            u = urlparse(self.path)
            if parse_qs(u.query).get('t', [''])[0] != token:
                self.send_error(403, 'add ?t=<token> (printed when lidar_view started)')
                return
            if u.path == '/':
                body, kind = PAGE.encode(), 'text/html; charset=utf-8'
            elif u.path == '/data':
                body, kind = json.dumps(view.data()).encode(), 'application/json'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer((a.host, a.port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f'LiDAR view: http://<this computer>:{a.port}/?t={token}', flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
