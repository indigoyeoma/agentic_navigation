"""Sensor mounts on the vehicle body: ``base_link`` (FLU) <- sensor frames.

Pure Python. The numbers come from ``config/vehicle_mounts.yaml`` and must be
measured on the actual airframe; nothing here estimates a calibration.

Camera convention: the optical frame has x right, y down, z forward. A camera
looking straight ahead along body x with no roll therefore has the fixed
rotation ``OPTICAL_IN_FLU``; ``pitch_down_deg`` tilts the boresight below the
body x axis (positive = looking down), ``yaw_deg`` turns it to the left and
``roll_deg`` rolls it about the boresight.
"""
from dataclasses import dataclass
import math

from .types import RigidTransform, finite_vector, valid_frame

# base_link(FLU) <- optical when the camera looks along +x: x_flu = z_opt,
# y_flu = -x_opt, z_flu = -y_opt. Hamilton quaternion x, y, z, w.
OPTICAL_IN_FLU = (-.5, .5, -.5, .5)


def quaternion_multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw*bx + ax*bw + ay*bz - az*by,
            aw*by - ax*bz + ay*bw + az*bx,
            aw*bz + ax*by - ay*bx + az*bw,
            aw*bw - ax*bx - ay*by - az*bz)


def quaternion_from_rpy(roll, pitch, yaw):
    """Body-fixed Z-Y-X (yaw, pitch, roll) rotation as x, y, z, w."""
    cr, sr = math.cos(roll/2), math.sin(roll/2)
    cp, sp = math.cos(pitch/2), math.sin(pitch/2)
    cy, sy = math.cos(yaw/2), math.sin(yaw/2)
    return (sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy,
            cr*cp*cy + sr*sp*sy)


def rotate(q, v):
    x, y, z, w = q
    vx, vy, vz = v
    # v' = v + 2*w*(q_v x v) + 2*q_v x (q_v x v)
    cx, cy, cz = y*vz - z*vy, z*vx - x*vz, x*vy - y*vx
    dx, dy, dz = y*cz - z*cy, z*cx - x*cz, x*cy - y*cx
    return (vx + 2*(w*cx + dx), vy + 2*(w*cy + dy), vz + 2*(w*cz + dz))


def _normalized(q):
    norm = math.sqrt(sum(v*v for v in q))
    return tuple(v/norm for v in q)


def _angles(section, names):
    values = tuple(section.get(name, 0.) for name in names)
    if not all(type(v) in (int, float) and math.isfinite(v) and abs(v) <= 180 for v in values):
        raise ValueError('mount angles must be finite degrees within +/-180')
    return tuple(math.radians(v) for v in values)


def _translation(section):
    value = section.get('translation_m')
    if isinstance(value, (list, tuple)):
        value = tuple(float(v) if type(v) is int else v for v in value)
    if not finite_vector(value) or any(abs(v) > 5 for v in value):
        raise ValueError('mount translation must be three finite metres within 5 m of base_link')
    return value


@dataclass(frozen=True)
class Mount:
    frame: str
    base_from_sensor: RigidTransform


def camera_mount(section):
    """``base_link <- camera optical frame`` from a config mapping."""
    frame = section.get('frame', 'camera_color_optical_frame')
    if not valid_frame(frame):
        raise ValueError('invalid camera frame name')
    roll, pitch_down, yaw = _angles(section, ('roll_deg', 'pitch_down_deg', 'yaw_deg'))
    # In FLU a positive rotation about y tilts the x axis downwards.
    housing = quaternion_from_rpy(roll, pitch_down, yaw)
    return Mount(frame, RigidTransform(_translation(section),
                                       _normalized(quaternion_multiply(housing, OPTICAL_IN_FLU))))


def lidar_mount(section):
    """``base_link <- LiDAR frame``; the LiDAR frame is FLU-like (x forward, z up)."""
    frame = section.get('frame', 'livox_frame')
    if not valid_frame(frame):
        raise ValueError('invalid LiDAR frame name')
    roll, pitch, yaw = _angles(section, ('roll_deg', 'pitch_deg', 'yaw_deg'))
    return Mount(frame, RigidTransform(_translation(section),
                                       _normalized(quaternion_from_rpy(roll, pitch, yaw))))


def load_mounts(config):
    """Validate a parsed ``vehicle_mounts.yaml`` mapping; returns ``{'camera', 'lidar'}``."""
    if not isinstance(config, dict) or not isinstance(config.get('camera'), dict) or \
            not isinstance(config.get('lidar'), dict):
        raise ValueError('mount configuration needs camera and lidar sections')
    return {'camera': camera_mount(config['camera']), 'lidar': lidar_mount(config['lidar'])}
