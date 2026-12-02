#!/usr/bin/env python3
"""Print the running stack's preflight checklist (the console's Preflight card) in the terminal.

  venv/bin/python scripts/preflight.py            # once
  venv/bin/python scripts/preflight.py --watch    # refresh every 2 s until Ctrl-C

Exit code 1 if any check fails (camera, pose, flight controller, Molmo2, ...), 2 if the stack is not running."""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request

COL = {"ok": "\033[32m", "warn": "\033[33m", "fail": "\033[31m", "info": "\033[36m"}
RESET = "\033[0m"


def fetch(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=3) as r:
        return json.load(r)


def show(s, color=True):
    link = s["link"]
    banner = {"shadow": "SHADOW: nothing is sent to the drone", "sitl": "SIMULATOR",
              "live": "LIVE: setpoints reach the autopilot when every gate is open"}.get(link["mode"], link["mode"])
    print(f"agentic_nav  link {link['kind']}/{link['mode']}  ->  {banner}")
    worst = "ok"
    for c in s.get("preflight", []):
        st = c["status"]
        tag = f"{COL[st]}{st.upper():4}{RESET}" if color else f"{st.upper():4}"
        print(f"  [{tag}] {c['name']:<18} {c['value']}")
        if c.get("hint") and st in ("warn", "fail"):
            print(f"         {'':<18} -> {c['hint']}")
        if st == "fail":
            worst = "fail"
        elif st == "warn" and worst == "ok":
            worst = "warn"
    m = s.get("mission")
    a = s.get("action")
    print(f"  mission: {m['state'] if m else 'none'}" + (f"   action [{a['status']}]: {a['text']}" if a else ""))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8096)
    ap.add_argument("--watch", action="store_true")
    args = ap.parse_args()
    color = sys.stdout.isatty()
    while True:
        try:
            s = fetch(args.port)
        except Exception as exc:
            print(f"agentic_nav is not answering on port {args.port} ({exc}); start it with bash flight_test.sh")
            return 2
        if args.watch:
            print("\033[2J\033[H" if color else "", end="")
        worst = show(s, color)
        if not args.watch:
            return 1 if worst == "fail" else 0
        time.sleep(2)


if __name__ == "__main__":
    sys.exit(main())
