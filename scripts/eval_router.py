#!/usr/bin/env python3
"""How well operator sentences are sorted into the closed skill list: the rules, Molmo2-ER alone, and the
shipped combination (rules, the model only where the rules find no pattern).

    venv/bin/python scripts/eval_router.py            # needs the Molmo2 server for the model columns
    venv/bin/python scripts/eval_router.py --rules    # the rules only

Writes results/router_eval.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentic_nav.agent.router import SKILLS, choose_skill_prompt, route, route_by_rules  # noqa: E402

LABELLED = [
    ("Fly to the red box.", "goto_object"), ("go to the blue barrel", "goto_object"), ("Approach the white van", "goto_object"),
    ("fly over to the picnic table", "goto_object"), ("find the fire extinguisher", "goto_object"),
    ("Head toward the big oak tree", "goto_object"), ("go to that orange cone", "goto_object"),
    ("navigate to the parked bicycle", "goto_object"), ("move to the yellow pole", "goto_object"),
    ("inspect the solar panel", "goto_object"), ("go and look at the mailbox", "goto_object"),
    ("please fly to the tall cabinet", "goto_object"), ("reach the green crate", "goto_object"),
    ("Follow me.", "follow_person"), ("follow the person in the red jacket", "follow_person"),
    ("track the man with the backpack", "follow_person"), ("Follow that woman in blue", "follow_person"),
    ("keep up with the person wearing a yellow vest", "follow_person"), ("follow him", "follow_person"),
    ("stay with the hiker in the orange coat", "follow_person"), ("start following the cyclist in the white helmet", "follow_person"),
    ("go after the guy in the green shirt", "follow_person"), ("escort the person", "follow_person"),
    ("Go through the doorway into the next room and stop there.", "instruction"),
    ("Fly past the table, then go to the red box.", "instruction"),
    ("go around the gray wall to the red box behind it", "instruction"),
    ("Fly to the table first, then fly to the red box.", "instruction"),
    ("exit the room and turn left", "instruction"), ("fly between the two trees and stop at the fence", "instruction"),
    ("go down the corridor until you reach the last door", "instruction"),
    ("Turn around and fly to the green crate.", "instruction"), ("head to the gate, then come back", "instruction"),
    ("fly along the wall and stop at the corner", "instruction"), ("go to the car and then to the shed", "instruction"),
    ("fly to the doorway and stop in front of it", "instruction"), ("move past the barrel and land near the pole", "instruction"),
    ("follow the fence to the gate", "instruction"), ("follow the road until the bridge", "instruction"),
    ("Look around and tell me what you see.", "survey"), ("survey the area", "survey"), ("what do you see", "survey"),
    ("scan the room", "survey"), ("describe the surroundings", "survey"), ("take a look around", "survey"),
    ("what's around", "survey"),
    ("Come back.", "return_home"), ("return to launch", "return_home"), ("fly home", "return_home"),
    ("go back to the start", "return_home"), ("come back to me", "return_home"), ("return", "return_home"),
    ("head home now", "return_home"), ("go back", "return_home"),
    ("Stop.", "hold"), ("hold position", "hold"), ("hover", "hold"), ("wait here", "hold"), ("stay where you are", "hold"),
    ("halt", "hold"), ("stop following", "hold"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", action="store_true", help="skip the model")
    args = ap.parse_args()
    pol = None
    if not args.rules:
        from agentic_nav.agent.policy import MolmoPolicy
        from agentic_nav.config import load_config
        from agentic_nav.vlm import make_backend, make_policy
        pol = make_policy(make_backend(load_config().vlm), load_config().vlm)
    rows, n = [], len(LABELLED)
    score = {"rules": 0, "rules_decided": 0, "model": 0, "shipped": 0}
    t_model = []
    for text, label in LABELLED:
        r = route_by_rules(text)
        row = {"text": text, "label": label, "rules": None if r is None else r.skill}
        score["rules_decided"] += r is not None
        score["rules"] += r is not None and r.skill == label
        if pol is not None:
            t0 = time.perf_counter()
            row["model"] = pol.choose(choose_skill_prompt(text), list(SKILLS))
            t_model.append(time.perf_counter() - t0)
            score["model"] += row["model"] == label
        s = route(text, pol.choose if pol is not None else None)
        row["shipped"], row["how"], row["target"] = s.skill, s.how, s.target
        score["shipped"] += s.skill == label
        rows.append(row)
        if row["shipped"] != label or (pol is not None and row["model"] != label):
            print(f"  {text!r}: label {label}, rules {row['rules']}, model {row.get('model')}, shipped {row['shipped']}")
    out = {"n": n, "correct": score, "model_ms_median": round(1000 * sorted(t_model)[len(t_model) // 2]) if t_model else None,
           "rows": rows}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "router_eval.json").write_text(json.dumps(out, indent=1))
    print(f"{n} commands: rules decided {score['rules_decided']}, right {score['rules']}; "
          + (f"model alone right {score['model']} ({out['model_ms_median']} ms each); " if pol else "")
          + f"shipped (rules, model only without a pattern) right {score['shipped']}")


if __name__ == "__main__":
    main()
