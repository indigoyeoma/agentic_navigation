#!/usr/bin/env python3
"""The altitude band this stack's gate enforces, for Track Fly's launch with the SUPER backend.

    venv/bin/python scripts/super_band.py [run_nav.py arguments]    ->  "min_altitude_m:=0.8 max_altitude_m:=4.0"

SUPER plans anywhere inside Track Fly's band and the gate clamps every setpoint into geofence.min_alt_m..max_alt_m:
the two must be the same band, or the gate would cut a climb SUPER planned (agentic_nav/super_goal.py holds the
goal when they differ). Reads the same --config files and --set overrides run_nav.py is given.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agentic_nav.config import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--config", action="append")
    ap.add_argument("--set", action="append")
    args, _ = ap.parse_known_args()
    overrides = [o for o in (args.set or []) if o.split("=", 1)[0].strip().startswith("geofence.")]
    gf = load_config(*(args.config or []), overrides=overrides).geofence
    print(f"min_altitude_m:={gf.min_alt_m} max_altitude_m:={gf.max_alt_m}")


if __name__ == "__main__":
    main()
