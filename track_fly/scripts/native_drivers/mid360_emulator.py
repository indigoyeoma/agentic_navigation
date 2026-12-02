#!/usr/bin/env python3
"""A stand-in MID-360 on loopback: wire-format point and IMU packets with a known clock, for driver tests.

Sends what a powered MID-360 streams to its host (Livox SDK2 LivoxLidarEthernetPacket, little endian,
packed; see track_fly_drivers/livox_wire.hpp): 96-point Cartesian packets every 0.48 ms and an IMU sample
every 5 ms, stamped with a SENSOR clock that started `--sensor-start-s` before the run and runs
`--drift-ppm` fast. Each packet leaves after its capture time plus a delay (floor + exponential jitter,
and every `--stall-every-s` a stall), in order within its stream (a FIFO, as on the wire), so the receiving driver sees realistic, variable delays while the
truth is known exactly:

    capture host time of sensor time s  =  host_at_start + (s - sensor_start) * (1 + drift)

Every point of a packet carries the packet's sequence number (x = seq mm) and its index (y = index mm),
and every IMU sample its sequence number (acc_x), so an analyser can recover the true capture time of any
point or sample from the published messages alone. The truth parameters are written to `--truth`.

Loopback only: the destination must be 127.0.0.1. It never talks to a real sensor.
"""
import argparse
import json
import math
import random
import socket
import struct
import time

import numpy as np

HEADER = struct.Struct('<BHHHHBBB12xIQ')       # 36 bytes
POINTS = 96
POINT_PERIOD_NS = 480_000                      # 2,083 point packets/s
POINT_INTERVAL = 4800                          # 0.1 us units for the whole packet: 5 us per point
IMU_PERIOD_NS = 5_000_000                      # 200 Hz


POINT = np.dtype([('x', '<i4'), ('y', '<i4'), ('z', '<i4'), ('reflectivity', 'u1'), ('tag', 'u1')])
TEMPLATE = np.zeros(POINTS, POINT)
TEMPLATE['y'] = np.arange(POINTS)
TEMPLATE['z'] = -300
TEMPLATE['reflectivity'] = 10


def point_packet(seq, sensor_ns):
    points = TEMPLATE.copy()
    points['x'] = 1000 + seq
    body = points.tobytes()
    header = HEADER.pack(0, HEADER.size + len(body), POINT_INTERVAL, POINTS, seq & 0xFFFF, 0, 1, 0, 0, sensor_ns)
    return header + body


def imu_packet(seq, sensor_ns):
    body = struct.pack('<6f', 0.01, -0.02, 0.03, float(seq), 0.0, -0.988)
    return HEADER.pack(0, HEADER.size + len(body), 0, 1, seq & 0xFFFF, 0, 0, 0, 0, sensor_ns) + body


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--point-port', type=int, default=57301)
    parser.add_argument('--imu-port', type=int, default=57401)
    parser.add_argument('--duration-s', type=float, default=30.)
    parser.add_argument('--sensor-start-s', type=float, default=37.25, help='sensor uptime when the run starts')
    parser.add_argument('--drift-ppm', type=float, default=35.)
    parser.add_argument('--floor-us', type=float, default=300., help='smallest delay from capture to send')
    parser.add_argument('--jitter-us', type=float, default=1000., help='mean of the exponential extra delay')
    parser.add_argument('--stall-every-s', type=float, default=3., help='0: no stalls')
    parser.add_argument('--stall-ms', type=float, default=30.)
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--truth', default='', help='write the truth parameters (JSON) here')
    args = parser.parse_args()
    if args.host != '127.0.0.1':
        parser.error('the emulator sends on loopback only (127.0.0.1)')
    rng = random.Random(args.seed)
    out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sensor_start = int(args.sensor_start_s * 1e9)
    drift = args.drift_ppm * 1e-6
    host_start = time.time_ns() + 200_000_000          # first capture 0.2 s from now
    truth = {'host_at_sensor_start_ns': host_start, 'sensor_start_ns': sensor_start, 'drift': drift,
             'point_period_ns': POINT_PERIOD_NS, 'point_interval_ns': POINT_INTERVAL * 100 // POINTS,
             'imu_period_ns': IMU_PERIOD_NS, 'floor_us': args.floor_us, 'jitter_us': args.jitter_us,
             'stall_every_s': args.stall_every_s, 'stall_ms': args.stall_ms}
    if args.truth:
        with open(args.truth, 'w') as stream:
            json.dump(truth, stream)

    def capture_host(sensor_ns):
        return host_start + round((sensor_ns - sensor_start) * (1. + drift))

    # Every packet in capture order with its due send time; sent in due-time order.
    events = []
    packets = int(args.duration_s * 1e9 / POINT_PERIOD_NS)
    for seq in range(packets):
        s = sensor_start + seq * POINT_PERIOD_NS
        last_point = capture_host(s + (POINTS - 1) * (POINT_INTERVAL * 100 // POINTS))
        events.append((last_point, 'p', seq, s))
    for seq in range(int(args.duration_s * 1e9 / IMU_PERIOD_NS)):
        s = sensor_start + seq * IMU_PERIOD_NS
        events.append((capture_host(s), 'i', seq, s))
    events.sort()
    stall_period = int(args.stall_every_s * 1e9) if args.stall_every_s > 0 else 0
    due = []
    for captured, kind, seq, s in events:
        delay = args.floor_us * 1e3 + rng.expovariate(1. / (args.jitter_us * 1e3)) if args.jitter_us > 0 else \
            args.floor_us * 1e3
        if stall_period:
            phase = (captured - host_start) % stall_period
            if phase < args.stall_ms * 1e6:            # inside a stall: held until it ends
                delay += args.stall_ms * 1e6 - phase
        due.append((captured + int(delay), kind, seq, s))
    # Each stream is a FIFO, as on the wire: a packet never overtakes an earlier one of its own stream
    # (the point and IMU streams are independent, so they do interleave).
    last = {'p': 0, 'i': 0}
    for k, (when, kind, seq, s) in enumerate(due):
        when = max(when, last[kind])
        last[kind] = when
        due[k] = (when, kind, seq, s)
    due.sort()
    sent = late = 0
    for when, kind, seq, s in due:
        wait = (when - time.time_ns()) * 1e-9
        if wait > 3e-4:
            time.sleep(wait - 2e-4)
        while time.time_ns() < when:
            pass
        if time.time_ns() - when > 2_000_000:
            late += 1
        if kind == 'p':
            out.sendto(point_packet(seq, s), (args.host, args.point_port))
        else:
            out.sendto(imu_packet(seq, s), (args.host, args.imu_port))
        sent += 1
    print(json.dumps({'sent': sent, 'sent_over_2ms_late': late, 'duration_s': args.duration_s}))


if __name__ == '__main__':
    main()
