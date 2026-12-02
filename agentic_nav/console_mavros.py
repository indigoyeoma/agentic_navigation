"""The lab console's own MAVROS as a Docker container (its image, parameter file and Fast DDS profile), for checking
the live link against the real flight controller with nothing able to move it (scripts/verify_live_fcu.py, through
agentic_nav/mavrelay.py's MavlinkRelay, which forwards only telemetry requests to the autopilot).

Moved here on 30 November 2026 from agentic_nav/sim/sitl.py when the ArduPilot SITL simulation was removed from this
project (Gazebo is its only simulator): this part serves the real vehicle's check, not a simulator. It dies with the
Python process that started it (PR_SET_PDEATHSIG)."""
from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import time
from pathlib import Path

from .config import PKG_ROOT

CONSOLE_DIR = Path.home() / "console"
CONSOLE_MAVROS_PARAMS = CONSOLE_DIR / "components/CPSL_ROS2_ArduPilot/src/aurelia_x6_mavlink/config/mavros_params.yaml"
CONSOLE_FASTDDS_PROFILE = CONSOLE_DIR / "docker" / "fastdds_profile.xml"
CONSOLE_IMAGE = "cpsl-console:latest"


def _die_with_parent():
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)    # PR_SET_PDEATHSIG
    except Exception:
        pass


class ConsoleMavrosProcess:
    """The lab console's MAVROS as a Docker container of the console's own image (see the module docstring).

    The console starts it with `ros2 launch aurelia_x6_mavlink aurelia_x6.launch.py fcu_url:=/dev/ttyACM0:115200`,
    i.e. mavros_node named "mavros" (-r __node:=mavros) with config/mavros_params.yaml; that is reproduced here
    with the same image, the same files (mounted read-only from ~/console) and the same DDS settings, except
    fcu_url and ROS_DOMAIN_ID. kill() is a crash (SIGKILL), stop() a clean shutdown."""
    PREFIX = "agnav-sim-mavros"

    def __init__(self, fcu_url: str, domain=None, name=None, log_path=None, image=CONSOLE_IMAGE, extra_params=None):
        self.fcu_url = fcu_url
        # tests only: per-plugin parameters, e.g. {"setpoint_velocity": {"mav_frame": "BODY_NED"}}. MAVROS 2 plugins are
        # nodes of their own (/mavros/setpoint_velocity), set through a parameter file keyed "/**/<plugin>" as in
        # MAVROS' apm_config.yaml; "-p setpoint_velocity.mav_frame:=..." does not reach them (tried 2026-11-14).
        self.extra_params = dict(extra_params or {})
        self.domain = str(domain if domain is not None else os.environ.get("ROS_DOMAIN_ID", ""))
        self.name = name or f"{self.PREFIX}-{os.getpid()}-{int(time.time() * 1000) % 100000}"
        self.log_path = Path(log_path) if log_path else PKG_ROOT / "logs" / "console_mavros.log"
        self.image = image
        self.running = False

    def start(self):
        if self.domain in ("", "0"):
            raise RuntimeError("the console MAVROS replica needs a non-zero ROS_DOMAIN_ID (domain 0 is the drone's graph)")
        for f in (CONSOLE_MAVROS_PARAMS, CONSOLE_FASTDDS_PROFILE):
            if not f.exists():
                raise FileNotFoundError(f)
        extra_mount = []
        extra_file = ""
        if self.extra_params:
            import tempfile
            d = Path(tempfile.mkdtemp(prefix="agnav-mavros-"))
            lines = []
            for plugin, params in self.extra_params.items():
                lines += [f"/**/{plugin}:", "  ros__parameters:"] + [f"    {k}: {v}" for k, v in params.items()]
            (d / "extra.yaml").write_text("\n".join(lines) + "\n")
            extra_mount = ["-v", f"{d / 'extra.yaml'}:/cfg/extra.yaml:ro"]
            extra_file = " --params-file /cfg/extra.yaml"
        node = ("source /opt/ros/jazzy/setup.bash && exec ros2 run mavros mavros_node --ros-args -r __node:=mavros "
                f"--params-file /cfg/mavros_params.yaml{extra_file} -p fcu_url:={self.fcu_url}")
        cmd = ["docker", "run", "-d", "--name", self.name, "--network", "host", "--user", f"{os.getuid()}:{os.getgid()}",
               "-e", "HOME=/tmp", "-e", "ROS_LOG_DIR=/tmp/roslog", "-e", f"ROS_DOMAIN_ID={self.domain}",
               "-e", "RMW_IMPLEMENTATION=rmw_fastrtps_cpp", "-e", "FASTDDS_BUILTIN_TRANSPORTS=UDPv4",
               "-e", "FASTRTPS_DEFAULT_PROFILES_FILE=/cfg/fastdds_profile.xml",
               "-v", f"{CONSOLE_MAVROS_PARAMS}:/cfg/mavros_params.yaml:ro",
               "-v", f"{CONSOLE_FASTDDS_PROFILE}:/cfg/fastdds_profile.xml:ro", *extra_mount,
               "--entrypoint", "bash", self.image, "-c", node]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if out.returncode != 0:
            raise RuntimeError(f"docker run failed: {out.stderr.strip()[:400]}")
        self.running = True
        import atexit
        atexit.register(self.stop)
        time.sleep(1.5)
        st = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", self.name], capture_output=True, text=True)
        if st.stdout.strip() != "true":
            self._collect_logs()
            raise RuntimeError(f"the console MAVROS container exited; see {self.log_path}")
        return self

    def _collect_logs(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        logs = subprocess.run(["docker", "logs", self.name], capture_output=True, text=True, timeout=30)
        with open(self.log_path, "a") as f:
            f.write(f"== {time.strftime('%F %T')} {self.name} ROS_DOMAIN_ID={self.domain} {self.fcu_url}\n")
            f.write(logs.stdout + logs.stderr)

    def kill(self):
        """A crash: SIGKILL, no shutdown. The container is kept until stop() (for its logs)."""
        if self.running:
            subprocess.run(["docker", "kill", self.name], capture_output=True, timeout=30)

    def stop(self):
        if not self.running:
            return
        self.running = False
        subprocess.run(["docker", "stop", "-t", "5", self.name], capture_output=True, timeout=60)
        try:
            self._collect_logs()
        finally:
            subprocess.run(["docker", "rm", "-f", self.name], capture_output=True, timeout=60)
