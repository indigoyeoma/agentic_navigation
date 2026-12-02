#!/usr/bin/env python3
"""Post-flight review of one agentic_nav run: a self-contained HTML page next to the run's logs.

  venv/bin/python scripts/flight_report.py                       # newest run in results/runs
  venv/bin/python scripts/flight_report.py results/runs/<date>/<time>_<tag>
  venv/bin/python scripts/flight_report.py --sim                 # newest run in results/sim_runs

It answers "what did the stack want the drone to do, and when?":
  - top-down plot: the flown track, the setpoints it proposed (or sent), goals, Molmo2 points, home, geofence
  - over time: altitude flown vs proposed, distance between the drone and the proposal, obstacle clearance,
    mission state, Molmo2 latency
  - the action log (what it would have commanded, with SHADOW / SENT / BLOCKED), mission events, every
    Molmo2 answer, and the operator's questions from the console with the commands each answer gave
Inputs: config.json, events.jsonl, ticks.jsonl, sightings.jsonl, asks.jsonl (written by the stack during the run)."""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
STATE_ORDER = ["IDLE", "INIT", "TAKEOFF", "SEARCH", "CONFIRM", "WAIT_APPROVAL", "APPROACH", "HOLD", "RETURN", "LAND",
               "DONE", "ABORTED"]


def read_jsonl(p: Path) -> list:
    out = []
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass                                   # a line cut by a power loss
    return out


def fig_png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def style(ax):
    ax.set_facecolor("#11161b")
    ax.tick_params(colors="#c9d1d9", labelsize=8)
    for s in ax.spines.values():
        s.set_color("#2a323b")
    ax.grid(color="#26303a", lw=0.6)
    ax.xaxis.label.set_color("#c9d1d9")
    ax.yaxis.label.set_color("#c9d1d9")
    ax.title.set_color("#e6e9ec")


def ts(t):
    return datetime.fromtimestamp(t).strftime("%H:%M:%S")


def build(run: Path) -> Path:
    cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
    ticks = read_jsonl(run / "ticks.jsonl")
    events = read_jsonl(run / "events.jsonl")
    sights = read_jsonl(run / "sightings.jsonl")
    asks = read_jsonl(run / "asks.jsonl")
    if not ticks:
        raise SystemExit(f"{run}: no ticks.jsonl entries")
    t0, t1 = ticks[0]["t"], ticks[-1]["t"]
    rel = lambda t: t - t0  # noqa: E731
    poses = [(k["t"], *k["pose"]["xyz"]) for k in ticks if k.get("pose")]
    P = np.array(poses) if poses else np.zeros((0, 4))
    props = [(k["t"], *k["sent"]["xyz"], k.get("action", {}) and (k.get("action") or {}).get("status"))
             for k in ticks if k.get("sent")]
    goals = [(k["goal"]["target_w"], k["goal"].get("source")) for k in ticks if k.get("goal")]
    link = (ticks[-1].get("link") or {})
    status_counts = Counter((k.get("action") or {}).get("status") for k in ticks if k.get("action"))
    gf = cfg.get("geofence", {})
    home = None
    imgs = {}

    # ---------------------------------------------------------------- top-down
    fig, ax = plt.subplots(figsize=(7.5, 7.5), facecolor="#191e24")
    style(ax)
    if len(P):
        ax.plot(P[:, 1], P[:, 2], color="#4ea1ff", lw=1.2, alpha=0.6, zorder=3)
        sc = ax.scatter(P[:, 1], P[:, 2], c=P[:, 0] - t0, cmap="cool", s=9, zorder=3, label="flown track")
        cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label("time (s)", color="#c9d1d9")
        cb.ax.tick_params(colors="#c9d1d9", labelsize=8)
        home = P[0, 1:3]
    if props:
        A = np.array([p[1:4] for p in props], float)
        cols = ["#3fbf6f" if p[4] == "SHADOW" else "#ff9a4a" if p[4] == "SENT" else "#e3a33b" for p in props]
        ax.scatter(A[:, 0], A[:, 1], c=cols, s=9, marker="x", lw=0.8, zorder=2, label="proposed setpoints")
    for g, src in {(tuple(np.round(g, 1)), src) for g, src in goals}:
        if src == "bearing":                   # step targets of a bearing approach (target beyond depth range)
            ax.plot(g[0], g[1], "D", mfc="none", mec="#e5534b", ms=5, zorder=4)
        else:
            ax.plot(g[0], g[1], "X", color="#e5534b", ms=11, zorder=4)
    sp = [s for s in sights if s.get("ok") and s.get("chosen") is not None and s["world"][s["chosen"]]]
    if sp:
        W = np.array([s["world"][s["chosen"]] for s in sp])
        ax.scatter(W[:, 0], W[:, 1], s=26, facecolors="none", edgecolors="#ffd400", lw=1.2, zorder=4, label="Molmo2 points")
    if home is not None:
        ax.plot(*home, marker="s", color="#ff8c1a", ms=7, zorder=5)
        ax.annotate("start", home, color="#ff8c1a", fontsize=8, xytext=(5, 5), textcoords="offset points")
        if gf.get("radius_m"):
            th = np.linspace(0, 2 * math.pi, 200)
            ax.plot(home[0] + gf["radius_m"] * np.cos(th), home[1] + gf["radius_m"] * np.sin(th), "--", color="#ff8c1a",
                    lw=0.8, label="geofence")
    ax.plot([], [], "X", color="#e5534b", label="goal (3D target)")
    if any(src == "bearing" for _, src in goals):
        ax.plot([], [], "D", mfc="none", mec="#e5534b", ms=5, ls="none", label="step along a bearing")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("east (m)")
    ax.set_ylabel("north (m)")
    ax.set_title("Top-down: flown track vs. what it proposed")
    lg = ax.legend(loc="best", fontsize=8, facecolor="#191e24", edgecolor="#2a323b")
    for t in lg.get_texts():
        t.set_color("#c9d1d9")
    if len(P):
        parts = [P[:, 1:3]] + ([np.array([p[1:3] for p in props])] if props else []) \
            + ([np.array([g[:2] for g, _ in goals])] if goals else []) + ([W[:, :2]] if sp else [])
        allxy = np.vstack(parts)
        lo, hi = allxy.min(0) - 2, allxy.max(0) + 2
        c, h = (lo + hi) / 2, max(hi - lo) / 2
        ax.set_xlim(c[0] - h, c[0] + h)
        ax.set_ylim(c[1] - h, c[1] + h)
    imgs["topdown"] = fig_png(fig)

    # ---------------------------------------------------------------- over time
    fig, axs = plt.subplots(4, 1, figsize=(10, 9.5), sharex=True, facecolor="#191e24",
                            gridspec_kw={"height_ratios": [1, 1.4, 1.4, 1.4]})
    for a in axs:
        style(a)
    st = [(rel(k["t"]), k["state"]) for k in ticks]
    names = [s for s in STATE_ORDER if any(x[1] == s for x in st)]
    axs[0].step([x[0] for x in st], [names.index(x[1]) for x in st], where="post", color="#4ea1ff")
    axs[0].set_yticks(range(len(names)))
    axs[0].set_yticklabels(names, fontsize=7)
    axs[0].set_title("Mission state")
    if len(P):
        axs[1].plot(P[:, 0] - t0, P[:, 3], color="#4ea1ff", lw=1.4, label="altitude flown")
    if props:
        A = np.array([(p[0], p[3]) for p in props], float)
        axs[1].plot(A[:, 0] - t0, A[:, 1], color="#ff9a4a", lw=1, ls="--", label="altitude proposed")
    axs[1].set_ylabel("m")
    axs[1].set_title("Altitude")
    off = [(rel(k["t"]), (k.get("action") or {}).get("relative", {}) and k["action"]["relative"].get("distance_m"))
           for k in ticks if k.get("action") and k["action"].get("relative")]
    if off:
        axs[2].plot([o[0] for o in off], [o[1] for o in off], color="#ff9a4a", lw=1.2, label="proposal ahead of drone")
    clr = [(rel(k["t"]), k["sent"]["clearance_m"]) for k in ticks if k.get("sent") and k["sent"].get("clearance_m") is not None]
    if clr:
        axs[2].plot([c[0] for c in clr], [c[1] for c in clr], color="#3fbf6f", lw=1.2, label="segment clearance")
        axs[2].axhline(cfg.get("safety", {}).get("min_clearance_m", 0.75), color="#e5534b", lw=0.8, ls=":",
                       label="min clearance")
    axs[2].set_ylabel("m")
    axs[2].set_title("Proposed setpoint distance and obstacle clearance")
    ms = [(s.get("stamp", t0) - t0 + (s.get("latency_s") or 0), s.get("model_ms")) for s in sights if s.get("model_ms")]
    if ms:
        axs[3].scatter([m[0] for m in ms], [m[1] / 1000 for m in ms], s=14,
                       c=["#3fbf6f" if s.get("ok") else "#e5534b" for s in sights if s.get("model_ms")])
    axs[3].set_ylabel("s")
    axs[3].set_title("Molmo2 answers (green: target located, red: not located)")
    axs[3].set_xlabel("time since start (s)")
    for a in axs[1:3]:
        lg = a.legend(loc="upper right", fontsize=8, facecolor="#191e24", edgecolor="#2a323b")
        for t in lg.get_texts():
            t.set_color("#c9d1d9")
    imgs["time"] = fig_png(fig)

    # ---------------------------------------------------------------- tables
    acts, last = [], None
    for k in ticks:
        a = k.get("action")
        if not a:
            continue
        key = (k["state"], a.get("status"), (a.get("text") or "").split(":")[0])
        if key != last:
            acts.append((k["t"], k["state"], a.get("status"), a.get("text")))
            last = key
    esc = html.escape
    rows_act = "".join(f"<tr><td>{ts(t)}</td><td>{esc(s)}</td><td class='st-{esc(str(stt))}'>{esc(str(stt))}</td><td>{esc(x or '')}</td></tr>"
                       for t, s, stt, x in acts[-400:])
    rows_ev = "".join(f"<tr><td>{ts(e['t'])}</td><td>{esc(e.get('kind', ''))}</td><td>{esc(e.get('msg', ''))}</td></tr>" for e in events)
    rows_s = "".join(
        f"<tr><td>{ts(s.get('stamp', t0))}</td><td>{esc(s.get('state', ''))}</td><td>{esc(s.get('target', ''))}</td>"
        f"<td>{'yes' if s.get('ok') else 'no'}</td><td>{esc(s.get('reason', ''))}</td>"
        f"<td>{'' if s.get('chosen') is None else s['depths'][s['chosen']]}</td><td>{s.get('model_ms', '')}</td></tr>"
        for s in sights)
    rows_ask = "".join(
        f"<tr><td>{ts(a.get('t', t0))}</td><td>{esc(a.get('question', ''))}</td><td>{esc(a.get('intent', ''))} / "
        f"{esc(a.get('status', ''))}</td><td>{esc(a.get('headline') or '')}"
        + ("<ol>" + "".join(f"<li>{esc(s.get('text', ''))}</li>" for s in a.get("steps") or []) + "</ol>" if a.get("steps") else "")
        + f"</td><td>{a.get('model_ms') or ''}</td></tr>"
        for a in asks if a.get("status") not in ("pending", "queued"))
    mission_results = [e["msg"] for e in events if e.get("kind") == "state" and ("DONE" in e["msg"] or "ABORTED" in e["msg"])]
    summary = [
        ("run", str(run)),
        ("time", f"{ts(t0)} - {ts(t1)} ({t1 - t0:.0f} s)"),
        ("link", f"{cfg.get('link', {}).get('kind')} / {cfg.get('link', {}).get('mode')}"),
        ("actions", ", ".join(f"{k}: {v} ticks" for k, v in status_counts.items() if k) or "none"),
        ("setpoints sent", sum(1 for k in ticks if k.get("commanded"))),
        ("safety brakes", sum(1 for k in ticks if k.get("sent") and k["sent"].get("held"))),
        ("Molmo2 answers", f"{len(sights)} ({sum(1 for s in sights if s.get('ok'))} located)"),
        ("operator questions", f"{len(asks)}" + (f" ({sum(1 for a in asks if a.get('steps'))} with commands)" if asks else "")),
        ("distance flown", f"{float(np.sum(np.linalg.norm(np.diff(P[:, 1:3], axis=0), axis=1))) if len(P) > 1 else 0:.1f} m"),
        ("end", "; ".join(mission_results) or "no mission ended"),
        ("vehicle at end", f"{link.get('mode')} {'ARMED' if link.get('armed') else 'disarmed'}"),
    ]
    rows_sum = "".join(f"<tr><td>{esc(k)}</td><td>{esc(str(v))}</td></tr>" for k, v in summary)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Flight Report</title><style>
body{{margin:0;background:#0f1215;color:#e6e9ec;font:14px/1.45 system-ui,sans-serif}} main{{max-width:1100px;margin:0 auto;padding:16px}}
h1{{font-size:20px}} h2{{font-size:13px;text-transform:uppercase;letter-spacing:.05em;color:#97a2ac;margin-top:26px}}
table{{width:100%;border-collapse:collapse;font-size:12px}} td{{padding:3px 6px;border-bottom:1px solid #2a323b;vertical-align:top}}
td:first-child{{color:#97a2ac;white-space:nowrap}} img{{max-width:100%;border-radius:6px}}
.scroll{{max-height:420px;overflow:auto;background:#11161b;border-radius:6px}}
.st-SHADOW{{color:#7fe0a3}} .st-SENT{{color:#ffb27a}} .st-BLOCKED{{color:#ffd27a}} .st-DISENGAGED{{color:#aab4bd}}
</style></head><body><main>
<h1>Flight report: {esc(run.name)}</h1>
<table>{rows_sum}</table>
<h2>Top-down</h2><img alt="Top-down plot of the flown track and the proposed setpoints" src="data:image/png;base64,{imgs['topdown']}">
<h2>Over time</h2><img alt="Mission state, altitude, clearance and Molmo2 answers over time" src="data:image/png;base64,{imgs['time']}">
<h2>Action log (what it would command)</h2><div class="scroll"><table>{rows_act}</table></div>
<h2>Mission events</h2><div class="scroll"><table>{rows_ev}</table></div>
<h2>Molmo2 answers</h2><div class="scroll"><table><tr><td>time</td><td>state</td><td>target</td><td>located</td><td>reason</td><td>depth m</td><td>ms</td></tr>{rows_s}</table></div>
<h2>Operator questions (console "Ask Molmo2")</h2><div class="scroll"><table><tr><td>time</td><td>question</td><td>type / result</td><td>answer and commands</td><td>Molmo2 ms</td></tr>{rows_ask or "<tr><td colspan='5'>none</td></tr>"}</table></div>
</main></body></html>"""
    out = run / "report.html"
    out.write_text(page)
    return out


def newest(root: Path) -> Path:
    runs = sorted((p for p in root.glob("*/*") if (p / "ticks.jsonl").exists()), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise SystemExit(f"no runs under {root}")
    return runs[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", help="run directory (default: the newest)")
    ap.add_argument("--sim", action="store_true", help="newest run in results/sim_runs instead of results/runs")
    args = ap.parse_args()
    run = Path(args.run) if args.run else newest(ROOT / "results" / ("sim_runs" if args.sim else "runs"))
    out = build(run.resolve())
    print(out)


if __name__ == "__main__":
    sys.exit(main())
