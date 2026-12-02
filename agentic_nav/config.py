"""Typed configuration: config/default.yaml -> nested dataclasses, with strict key checking.

Unknown keys are an error (a typo in a safety limit must never be silently ignored)."""
from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml

PKG_ROOT = Path(__file__).resolve().parent.parent          # agentic_nav/ (project root)
DEFAULT_CONFIG = PKG_ROOT / "config" / "default.yaml"


@dataclass
class CameraCfg:
    width: int = 640
    height: int = 480
    fps: int = 30
    mount_xyz: list = field(default_factory=lambda: [0.20, 0.0, -0.05])
    mount_roll_deg: float = 0.0
    mount_pitch_down_deg: float = 0.0
    mount_yaw_deg: float = 0.0
    min_depth_m: float = 0.3
    max_depth_m: float = 8.0
    ros_color_topic: str = "/mavros/realsense/color/image_raw"
    ros_depth_topic: str = "/mavros/realsense/aligned_depth_to_color/image_raw"
    ros_info_topic: str = "/mavros/realsense/color/camera_info"
    ros_transport: str = "compressed"
    ros_width: int = 640


@dataclass
class VlmCfg:
    backend: str = "qwen"              # qwen: the llama.cpp server of scripts/qwen_server.sh (agentic_nav/qwen.py);
                                       # molmo: the Molmo2-ER vLLM server of scripts/molmo_vllm.sh
    url: str = "http://127.0.0.1:8082"         # the server of that backend (Molmo2's is on 8092)
    molmo_url: str = "http://127.0.0.1:8092"   # for the Molmo2-only scripts (scripts/molmo_*.py), whatever the backend
    decide_width_px: int = 1120        # qwen: the agent's decision image (views + map, 1938 px wide) is shrunk to this.
                                       # Measured 2026-11-24 on the 27B: 1938 px = 1779 prompt tokens, 19 s a choice;
                                       # 1120 px = 805 tokens, 12 s, the same choices; 896 px 11 s, wording drifts
    thought_chars: int = 90            # qwen: longest "thought" in a tool choice (0.13 s per output token)
    point_mode: str = "fast"
    acquire_max_crops: int = 0
    verify_max_crops: int = 2
    verify_period_s: float = 2.0
    confirmations: int = 2
    confirm_tol_m: float = 0.6
    yes_no_check: bool = True
    reacquire_tol_m: float = 1.2
    goal_ttl_s: float = 8.0
    max_target_range_m: float = 8.0
    timeout_s: float = 20.0
    far_bearing_tol_deg: float = 4.0
    far_reacquire_deg: float = 10.0


@dataclass
class DetectorCfg:
    enabled: bool = True
    engine: str = "models/yolo26s_480x640_fp16.engine"
    conf: float = 0.35
    iou: float = 0.5
    max_det: int = 100
    track_buffer: int = 30
    history_s: float = 4.0


@dataclass
class MapCfg:
    resolution_m: float = 0.10
    size_xy_m: float = 40.0
    z_min_m: float = -1.0
    z_max_m: float = 6.0
    ground_z_m: float = 0.0
    obstacle_min_height_m: float = 0.30
    band_below_m: float = 1.0
    band_above_m: float = 0.8
    integrate_hz: float = 10.0
    pixel_stride: int = 4
    hit_logodds: float = 0.85
    miss_logodds: float = -0.25
    min_logodds: float = -2.0
    max_logodds: float = 3.5
    occupied_logodds: float = 0.6
    forget_after_s: float = 8.0        # with a 360-degree LiDAR in the map: an occupied voxel no ray has hit for
                                       # this long becomes unconfirmed (0 = never; mapping.py, enable_forgetting)
    forgotten_logodds: float = 0.3     # ... at this value: not an obstacle, suspect until seen through or hit again


@dataclass
class PlannerCfg:
    robot_radius_m: float = 0.55
    safety_margin_m: float = 0.35
    soft_margin_m: float = 1.0
    escape_radius_m: float = 1.0
    # There is no route planner in this stack (30 November 2026): every way to a place is SUPER's, in Track Fly
    # (agentic_nav/super_goal.py, the "super" section). These settings shape this stack's own costmap, which the
    # gate, the reflex, the agent's move checks and the choice of hover points query.


@dataclass
class FlightCfg:
    altitude_m: float = 1.5
    max_speed_m_s: float = 0.5
    max_yaw_rate_deg_s: float = 30.0
    yaw_first_deg: float = 25.0
    lookahead_m: float = 1.2
    standoff_m: float = 2.0
    arrive_tol_m: float = 0.35
    arrive_yaw_tol_deg: float = 12.0
    setpoint_hz: float = 10.0
    takeoff_alt_tol_m: float = 0.25


@dataclass
class GeofenceCfg:
    radius_m: float = 12.0
    min_alt_m: float = 0.8
    max_alt_m: float = 4.0


@dataclass
class SafetyCfg:
    pose_timeout_s: float = 0.5
    camera_timeout_s: float = 0.5
    map_timeout_s: float = 1.0
    min_clearance_m: float = 0.75
    still_radius_m: float = 0.15       # a step this short needs no fresh camera/map (a hold, a turn in place; on stale data it holds exactly in place); obstacles and people are checked for any step
    latency_s: float = 0.3             # reaction time before braking starts (pose age + link + autopilot)
    max_decel_m_s2: float = 1.5        # braking the vehicle can be counted on for (ArduCopter default: 2.5)
    person_keepout_m: float = 2.0      # no setpoint may move the vehicle closer to a person than this
    person_zone_m: float = 4.0         # ... and within this distance of a person, no step may bring it closer to them


@dataclass
class MissionCfg:
    require_goal_approval: bool = True
    search_yaw_step_deg: float = 40.0
    search_settle_s: float = 1.0
    hold_s: float = 5.0
    return_home: bool = False
    shadow_turn_wait_s: float = 3.0
    far_targets: bool = False
    far_step_m: float = 4.0
    far_max_hops: int = 12


@dataclass
class LinkCfg:
    kind: str = "none"
    mode: str = "shadow"
    url: str = "tcp:127.0.0.1:5760"
    mavros_ns: str = "/mavros"
    bench_pose_xyz: list = field(default_factory=lambda: [0.0, 0.0, 0.92])
    bench_yaw_deg: float = 90.0
    # kind none with a live camera: measure the parked drone's roll, pitch and height from the floor and keep the bench
    # pose level with it (agentic_nav/bench.py). The configured pose is the starting point and stays the fallback.
    bench_autolevel: bool = True
    # live commanding through MAVROS (agentic_nav/fc_link.py, MavrosLink)
    setpoint_interface: str = "auto"   # auto (position if MAVROS subscribes to it, else velocity) | position | velocity
    start_commanding: bool = False     # live: the console's commanding switch starts on (off: shows what would be sent)
    request_rates_hz: float = 30.0     # live: ask for LOCAL_POSITION_NED and ATTITUDE at this rate (0: do not ask)
    velocity_gain: float = 1.0         # velocity interface: m/s per m of offset (ArduPilot's PSC_POSXY_P is 1.0)
    max_speed_m_s: float = 1.5         # ... horizontal speed cap (the follower proposes up to 1.2 m/s)
    max_climb_m_s: float = 0.5         # ... vertical speed cap
    yaw_gain: float = 2.0              # ... yaw rate per rad of heading error (1/s)
    max_yaw_rate_deg_s: float = 45.0   # ... yaw rate cap (the setpoint's own yaw moves at flight.max_yaw_rate_deg_s)
    guided_timeout_s: float = 3.0      # ... the autopilot's GUID_TIMEOUT (3 s on the X6, read 2026-11-14)
    coast_guard: bool = True           # ... cap speeds so a GUID_TIMEOUT coast stays clear (safety.coast_speed)
    stall_brake_s: float = 0.5         # ... zero velocity when no setpoint went out for this long while commanding


@dataclass
class SpineCfg:
    """Track Fly's topics as the stack's pose, second map sensor and person tracker (agentic_nav/spine.py).
    Used with --link spine."""
    ns: str = "/track_fly"
    measurements: str = "mono"         # mono (range from the image and the LiDAR) | rgbd
    lidar: bool = True                 # integrate /track_fly/lidar/world_cloud into the voxel map
    lidar_max_range_m: float = 20.0    # farther returns become free-space rays cut here
    lidar_max_points: int = 8000
    lidar_integrate_hz: float = 5.0
    use_ground: bool = True            # the LiDAR's ground height replaces map.ground_z_m while it is fresh
    ground_step_m: float = 0.05        # ... in steps of this size (a new band rebuilds the costmap)
    person_unmark_m: float = 0.6       # returns within this of a person Track Fly measures (plus its uncertainty, up to
                                       # 0.5 m) are not obstacles of the static map: people move, the gate keeps 2 m
                                       # from them. Without it a walking person left a trail on the follower's route
    lost_keepout_s: float = 10.0       # the followed person's last estimate stays in the gate's keep-out this long after
                                       # the tracker lost them (a person too close to be detected is lost first)


@dataclass
class SuperCfg:
    """Every way to a place: a goal flown by Track Fly's SUPER follower (agentic_nav/super_goal.py)."""
    heartbeat_hz: float = 2.0          # the goal is repeated this often (Track Fly holds after 2 s without it)
    proposal_timeout_s: float = 0.6    # no fresh proposal for this long: hold
    carrot_s: float = 1.0              # the setpoint leads the vehicle by the proposed velocity (3-D) times this
    yaw_lead_s: float = 0.5            # ... and the heading by the proposed yaw rate times this
    arrive_tol_m: float = 0.35         # arrived within this horizontally and vertically (this stack's own pose)
    blocked_s: float = 10.0            # Track Fly holding (or silent) this long: the move ends (goto_point aborts)
    accept_s: float = 10.0             # Track Fly has not taken the goal after this long: the move fails


@dataclass
class FollowCfg:
    """follow_person: Track Fly's follower proposes, this stack's gate and link dispose (agentic_nav/follow.py)."""
    carrot_s: float = 1.0              # the position setpoint leads the vehicle by the proposed velocity times this
    yaw_lead_s: float = 0.5            # ... and the heading by the proposed yaw rate times this
    proposal_timeout_s: float = 0.6    # no fresh proposal for this long: hold
    select_timeout_s: float = 20.0     # give up selecting the person after this long
    select_iou: float = 0.3            # a tracked box and a Track Fly person box are the same person above this overlap
    lost_abort_s: float = 60.0         # the person lost for this long: end the mission (the follower's search ran out)
    close_retreat_m_s: float = 0.8     # the person lost or unpredictable inside the keep-out: back away at this speed
    altitude_m: float = 1.7            # the follower's nominal height above ground


@dataclass
class AgentCfg:
    """The tool-calling harness (agentic_nav/agent/): Molmo2 chooses tools, deterministic code does the rest."""
    views: int = 6                     # images per decision point: 1 (ahead; the model may ask to look elsewhere),
                                       # 4 (a quarter turn apart: 34 deg gaps, the camera sees 56 deg) or 6 (4 deg gaps)
    max_steps: int = 14                # decision points per mission
    max_turns: int = 6                 # model turns per decision point (query_depth / recall before a move or stop)
    max_reselects: int = 4             # rejected move_to targets per decision point before the step is given up
    max_step_m: float = 3.0            # farthest one move_to flies (rho_max)
    step_quantum_m: float = 0.25       # moves are whole multiples of this (Delta)
    stop_margin_m: float = 0.9         # stop this far short of the surface the model pointed at (m)
    min_step_m: float = 0.5            # a shorter move is refused: point farther or stop
    cache_views: int = 24              # past images kept for recall
    view_crops: int = 8                # Molmo2 image crops for the decision image (fewer = faster, coarser)
    point_crops: int = 0               # ... and for pointing at the move target (0 = the model default)
    stop_check: bool = True            # a stop is accepted only after a closed yes/no check of the instruction's end
    max_stop_rejects: int = 3          # ... which may disagree this many times per mission (once per decision
                                       # point: a second stop at the same place is accepted)
    mission_timeout_s: float = 600.0
    approve_moves: str = "first"       # operator approval of move_to targets: first | all | none


@dataclass
class PilotCfg:
    """The pilot mission (agentic_nav/pilot.py): the model looks and writes the next pose, SUPER flies it.
    Defaults live here, not in default.yaml (like LidarCfg)."""
    max_rounds: int = 12               # model answers per mission
    mission_timeout_s: float = 300.0   # the time budget
    max_step_m: float = 3.0            # longest horizontal move; a longer pose is shortened (and the model told)
    min_move_m: float = 0.4            # a shorter horizontal move is a turn in place (more than super.arrive_tol_m:
                                       # a 0.3 m move "arrived" at once in the first Gazebo run, 1 December 2026)
    use_z: bool = False                # THE 3-D SWITCH: false = z is parsed, recorded and ignored (mission altitude)
    max_climb_m: float = 1.0           # use_z: largest height change per move
    history_rounds: int = 6            # earlier rounds given as text (no earlier images)
    history_thought_chars: int = 160   # ... each thought cut to this
    thought_chars: int = 300           # the thought's longest length (server-enforced); chosen from the speed test
    image_width_px: int = 640          # the camera image sent (wider frames are shrunk)
    map_px: int = 448                  # the map image sent (square)
    map_span_m: float = 16.0           # metres across the map image
    jpeg_quality: int = 90
    still_m_s: float = 0.08            # the vehicle counts as still below this (and a slow turn)
    settle_s: float = 0.5              # ... for this long before the image is taken
    observe_timeout_s: float = 6.0     # take the image anyway after this long (the state text says it moved)
    move_timeout_extra_s: float = 30.0 # a move's time limit: 3 x length / flight.max_speed_m_s + this
    turn_tol_deg: float = 6.0
    turn_timeout_s: float = 20.0
    fence_margin_m: float = 1.0        # goals must be this far inside the geofence
    parked_move_s: float = 2.0         # on the bench (nothing flies) a move ends after this long, "not flown"
    model_timeout_s: float = 180.0
    keep_images: int = 30              # rounds whose images the console can still show
    save_trace: bool = True            # <run_dir>/pilot/: every image sent, prompt, raw reply, outcome


@dataclass
class ReflexCfg:
    """What the vehicle does by itself while the mission stands still (agentic_nav/reflex.py): the model takes
    seconds to answer, and the vehicle must not wait for it to get out of the way of something that moves."""
    enabled: bool = True
    clear_m: float = 1.2               # with this much free space around the vehicle nothing is done
    drop_m: float = 0.25               # ... nor until the free space is this much less than it was when the hold began
                                       # (the agent stops 0.9 m from things: standing next to one is not a threat)
    hard_m: float = 0.6                # ... but below this it always moves away
    release_m: float = 0.3             # the threat is over when the free space is this much above the trigger
    step_m: float = 1.0                # how far ahead the dodge setpoint is put (the link flies 1 m/s per metre)
    brake_m: float = 0.7               # the gate checks a step lengthened by the stopping distance: so does this
    max_excursion_m: float = 3.0       # never farther than this from the point the mission holds
    return_after_s: float = 1.5        # the hold point must have been free for this long before flying back
    still_s: float = 0.3               # the mission's setpoint must have stood still this long (a hold, a turn in place)
    repick_s: float = 0.5              # a dodge target is kept this long before a better one may replace it


@dataclass
class RecordCfg:
    enabled: bool = False
    hz: float = 5.0
    dir: str = "results/recordings"


@dataclass
class ConsoleCfg:
    port: int = 8096
    host: str = "127.0.0.1"


@dataclass
class LidarCfg:
    """The drone console's Livox MID-360 as a second map sensor (agentic_nav/lidar.py). Off unless --lidar.
    Defaults live here, not in default.yaml, so a running stack that re-reads its YAML never meets a new key."""
    enabled: bool = False
    topic: str = "/mavros/livox/lidar"
    imu_topic: str = "/mavros/livox/imu"   # the MID-360's IMU: verifies the mount without needing ground in view
    # LiDAR origin in the body (FLU, m) and how it is turned (deg, Rz(yaw) Ry(pitch) Rx(roll) on the FLU-like
    # livox_frame; upside down = roll 180). Measured on the X6 parked on the lab bench, 2026-11-10 (DRONE_CONSOLE.md):
    # roll/pitch from the LiDAR's IMU, assuming the drone stood level. Yaw (nominally 90, measured 85-93) and xyz (about
    # +-0.1 m horizontally, +-0.05 m in z) from the depth camera, so they are relative to camera.mount_xyz, itself
    # unmeasured. Re-measure on level ground with scripts/calibrate_lidar.py + calibrate_lidar_camera.py; xyz needs a tape.
    mount_xyz: list = field(default_factory=lambda: [0.10, -0.10, -0.04])
    mount_roll_deg: float = -178.9
    mount_pitch_deg: float = -0.08
    mount_yaw_deg: float = 90.0
    min_range_m: float = 0.6          # closer returns are the airframe, props and legs
    max_range_m: float = 20.0         # farther returns become free-space rays cut here (no hit)
    max_points: int = 8000            # rays per cloud (evenly thinned); ~20k points arrive per 10 Hz scan
    integrate_hz: float = 5.0
    max_pose_gap_s: float = 0.15      # cloud time must lie inside the pose history (or this close to it)
    scan_s: float = 0.1               # one MID-360 frame; the pose is taken at the middle of it
    require_level_ground: bool = True # integrate only after the ground looked level with this mount
    ground_tol_deg: float = 8.0
    gravity_tol_deg: float = 15.0     # IMU vs mount; wider than the ground check because hover is never perfectly still


@dataclass
class Config:
    camera: CameraCfg = field(default_factory=CameraCfg)
    vlm: VlmCfg = field(default_factory=VlmCfg)
    detector: DetectorCfg = field(default_factory=DetectorCfg)
    map: MapCfg = field(default_factory=MapCfg)
    planner: PlannerCfg = field(default_factory=PlannerCfg)
    flight: FlightCfg = field(default_factory=FlightCfg)
    geofence: GeofenceCfg = field(default_factory=GeofenceCfg)
    safety: SafetyCfg = field(default_factory=SafetyCfg)
    mission: MissionCfg = field(default_factory=MissionCfg)
    link: LinkCfg = field(default_factory=LinkCfg)
    record: RecordCfg = field(default_factory=RecordCfg)
    console: ConsoleCfg = field(default_factory=ConsoleCfg)
    lidar: LidarCfg = field(default_factory=LidarCfg)
    spine: SpineCfg = field(default_factory=SpineCfg)
    follow: FollowCfg = field(default_factory=FollowCfg)
    super: SuperCfg = field(default_factory=SuperCfg)
    agent: AgentCfg = field(default_factory=AgentCfg)
    reflex: ReflexCfg = field(default_factory=ReflexCfg)
    pilot: PilotCfg = field(default_factory=PilotCfg)

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)

    def validate(self) -> "Config":
        """Cross-field checks for settings that would make the stack unsafe or meaningless."""
        errs = []
        if self.vlm.backend not in ("qwen", "molmo"):
            errs.append(f"vlm.backend {self.vlm.backend!r} must be qwen or molmo")
        if self.link.kind not in ("none", "mavlink", "mavros", "spine", "replay"):
            errs.append(f"link.kind {self.link.kind!r} must be none, mavlink, mavros, spine or replay")
        if self.link.mode not in ("shadow", "sitl", "live"):
            errs.append(f"link.mode {self.link.mode!r} must be shadow, sitl or live")
        if self.link.mode == "sitl" and self.link.kind != "mavlink":
            errs.append("link.mode sitl needs link.kind mavlink (an autopilot that proves it is a simulator)")
        if self.link.setpoint_interface not in ("auto", "position", "velocity"):
            errs.append("link.setpoint_interface must be auto, position or velocity")
        if not (0 < self.link.velocity_gain <= 3 and 0 < self.link.max_speed_m_s <= 5 and 0 < self.link.max_climb_m_s <= 2
                and 0 < self.link.yaw_gain <= 5 and 0 < self.link.max_yaw_rate_deg_s <= 90 and self.link.request_rates_hz >= 0
                and 0.1 <= self.link.guided_timeout_s <= 5 and 0.2 <= self.link.stall_brake_s <= 2):
            errs.append("link velocity settings out of range (gain 0-3/s, speed 0-5 m/s, climb 0-2 m/s, yaw gain 0-5/s, "
                        "yaw rate 0-90 deg/s, request_rates_hz >= 0, guided_timeout_s 0.1-5, stall_brake_s 0.2-2)")
        if self.link.mode == "live" and self.link.kind not in ("mavros", "spine"):
            errs.append("link.mode live is only possible through MAVROS (link.kind mavros or spine)")
        if not (0.5 <= self.super.heartbeat_hz <= 10 and 0 < self.super.proposal_timeout_s <= 2
                and 0 < self.super.carrot_s <= 2 and 0 < self.super.arrive_tol_m <= 1):
            errs.append("super settings out of range (heartbeat 0.5-10 Hz, proposal timeout 0-2 s, carrot 0-2 s, "
                        "arrive_tol_m 0-1)")
        if self.spine.measurements not in ("mono", "rgbd"):
            errs.append("spine.measurements must be mono or rgbd")
        if self.agent.views not in (1, 4, 6) or self.agent.approve_moves not in ("first", "all", "none"):
            errs.append("agent.views must be 1, 4 or 6 and agent.approve_moves first, all or none")
        if not (0 < self.agent.min_step_m <= self.agent.max_step_m) or self.agent.step_quantum_m <= 0:
            errs.append("agent steps need 0 < min_step_m <= max_step_m and step_quantum_m > 0")
        pc = self.pilot
        if not (0 < pc.min_move_m < pc.max_step_m <= 10 and pc.max_rounds >= 1 and pc.mission_timeout_s > 0
                and 0 <= pc.max_climb_m <= 3 and pc.history_rounds >= 0 and pc.map_span_m > 2 and pc.map_px >= 128):
            errs.append("pilot settings out of range (0 < min_move_m < max_step_m <= 10, max_rounds >= 1, "
                        "mission_timeout_s > 0, max_climb_m 0-3, history_rounds >= 0, map_span_m > 2, map_px >= 128)")
        if pc.min_move_m <= self.super.arrive_tol_m:
            errs.append("pilot.min_move_m must exceed super.arrive_tol_m (a shorter move would count as arrived at once)")
        if self.safety.max_decel_m_s2 <= 0 or self.safety.latency_s < 0 or self.safety.person_keepout_m < 0:
            errs.append("safety.max_decel_m_s2 must be positive, latency_s and person_keepout_m not negative")
        if self.safety.person_zone_m < self.safety.person_keepout_m:
            errs.append("safety.person_zone_m must be at least safety.person_keepout_m")
        if self.flight.standoff_m < self.planner.robot_radius_m + self.planner.safety_margin_m + 0.2:
            errs.append("flight.standoff_m must exceed robot_radius_m + safety_margin_m + 0.2: the hover "
                        "point would be inside the target's forbidden zone")
        if not (self.geofence.min_alt_m <= self.flight.altitude_m <= self.geofence.max_alt_m):
            errs.append("flight.altitude_m must be inside [geofence.min_alt_m, geofence.max_alt_m]")
        if self.flight.max_speed_m_s <= 0 or self.flight.max_speed_m_s > 3.0:
            errs.append("flight.max_speed_m_s must be in (0, 3]")
        if self.map.z_max_m <= self.map.z_min_m:
            errs.append("map.z_max_m must exceed map.z_min_m")
        if self.vlm.point_mode not in ("full", "fast", "fastest"):
            errs.append("vlm.point_mode must be full, fast or fastest")
        if self.map.resolution_m <= 0.02 or self.map.size_xy_m / self.map.resolution_m > 1200:
            errs.append("map grid too fine/large (keep size_xy_m / resolution_m <= 1200)")
        lc = self.lidar
        if any(abs(a) > 180 for a in (lc.mount_roll_deg, lc.mount_pitch_deg, lc.mount_yaw_deg)):
            errs.append("lidar.mount_*_deg must be within +-180")
        if any(abs(v) > 3 for v in lc.mount_xyz):
            errs.append("lidar.mount_xyz must be within 3 m of the body origin")
        if not (0 <= lc.min_range_m < lc.max_range_m <= 70):
            errs.append("lidar ranges need 0 <= min_range_m < max_range_m <= 70")
        if not (0 < lc.integrate_hz <= 20) or lc.max_points < 100:
            errs.append("lidar.integrate_hz must be in (0, 20] and lidar.max_points >= 100")
        if errs:
            raise ValueError("invalid configuration:\n  - " + "\n  - ".join(errs))
        return self


def _merge(dc, data: dict, path: str):
    names = {f.name: f for f in dataclasses.fields(dc)}
    for k, v in (data or {}).items():
        if k not in names:
            raise KeyError(f"unknown config key {path}{k!r}")
        cur = getattr(dc, k)
        if dataclasses.is_dataclass(cur):
            if not isinstance(v, dict):
                raise TypeError(f"config {path}{k} must be a mapping")
            _merge(cur, v, f"{path}{k}.")
        else:
            setattr(dc, k, _coerce(cur, v, f"{path}{k}"))


def _coerce(cur, v, name):
    if v is None or cur is None:
        return v
    if isinstance(cur, bool):
        if isinstance(v, str):
            if v.lower() in ("1", "true", "yes", "on"):
                return True
            if v.lower() in ("0", "false", "no", "off"):
                return False
            raise ValueError(f"{name}: expected a boolean, got {v!r}")
        return bool(v)
    if isinstance(cur, int) and not isinstance(cur, bool):
        if isinstance(v, float) and not v.is_integer():
            raise ValueError(f"{name}: expected an integer, got {v!r}")
        return int(v)
    if isinstance(cur, float):
        return float(v)
    if isinstance(cur, list):
        if isinstance(v, str):
            v = yaml.safe_load(v)
        if not isinstance(v, list) or len(v) != len(cur):
            raise ValueError(f"{name}: expected a list of {len(cur)} values")
        return [float(x) for x in v]
    return str(v) if isinstance(cur, str) else v


def load_config(*paths: str | Path, overrides: list[str] | None = None) -> Config:
    """default.yaml, then each extra YAML in order, then 'section.key=value' overrides."""
    cfg = Config()
    for p in (DEFAULT_CONFIG, *paths):
        with open(p) as f:
            _merge(cfg, yaml.safe_load(f) or {}, "")
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"override {ov!r} must look like section.key=value")
        key, val = ov.split("=", 1)
        parts = key.strip().split(".")
        data: dict = {}
        cur = data
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = yaml.safe_load(val)
        _merge(cfg, data, "")
    return cfg.validate()


def clone(cfg: Config) -> Config:
    return copy.deepcopy(cfg)
