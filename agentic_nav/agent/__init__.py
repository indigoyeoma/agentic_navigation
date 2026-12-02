"""The agent harness: Molmo2 follows an instruction by calling tools; deterministic code does the rest.

After "AgenticNav: Zero-Shot Vision-and-Language Navigation as a Tool-Calling Harness" (arXiv 2606.10577),
adapted to a pointing model on a drone:

  tools.py     query_depth and move_to as deterministic functions of a pixel (depth, stopping margin, step
               limit, map check) -> Execute | Reselect(reason)
  memory.py    the map image with numbered decision points, the bounded cache of past views (recall), and the
               one composite image a request carries (the Molmo2 server takes one image per prompt)
  policy.py    the two model calls of a turn: choose a tool (JSON constrained to the tool list), then point at
               the target in the chosen view (Molmo2's native pointing)
  mission.py   the state machine that owns everything the model must not: the step, turn and reselect budgets,
               operator approval, the stop check, time limits, and flying each move through the stack's
               follower and gate
  router.py    one sentence from the operator -> one skill of a closed list (go to an object, follow a person,
               follow an instruction, survey, return, hold)
"""
