"""Operator questions to Molmo2 ("Ask Molmo2" in the console), answered with exact, grounded output.

Asked "how do I get to the person farthest from me?", Molmo2 on its own answers in words ("navigate around the
table ...") and, pressed for commands, guesses them: on 2026-11-06 it said "turn left 30 degrees" for a person on
the right of the frame. Its pointing, though, is accurate (RefCOCO 94 %, 6/6 referring expressions in the lab).
So a navigation question is answered the way missions fly, each layer doing what it is good at:

    Molmo2         points at the target ("Point to the person farthest from the camera."), then a yes/no check
                   ("Is there a ... in this image?") against an invented target
    depth + pose   lift the point to 3D with the drone's pose at the frame's capture time
    map            the hover point stand-off from the object's near edge, in the free region connected to the drone
                   (the margins and rules a mission uses); the way there is SUPER's when a mission flies it (Track
                   Fly, 3-D), so the answer gives the straight line when it keeps clear, else the direction and that
                   SUPER plans the way round (there is no 2-D route planner any more, 30 November 2026)
    commands       the straight line as the steps the drone would fly: climb, turn, fly forward, face the target,
                   hold; each with the GUIDED position + yaw setpoint (local ENU) and a time at the configured speeds

Intents (parse()):
    goto     "how do I get to X", "fly to X", "best route to X", ...   point, check, 3D, route, commands
    locate   "where is X", "how far is X", "find X", ...              the same, worded as a position
    home     "fly home", "how do I get back to the start"             route to home (no Molmo2)
    move     "fly 3 m forward", "turn left 90", "climb 1 m", ...     route on the map alone (no Molmo2)
    clear    "is the path ahead clear?", "any obstacles ahead?"       Molmo2's view + the depth map's measurement
    ask      anything else                                              Molmo2, concise; points it makes in its answer
                                                                        are drawn and lifted to 3D
A question the rules read as no command ("ask", "extract") is read once more by Molmo2's language model, text only,
constrained to one slot line ("goto: chair on the left", "move: forward 6 in", "clear:"), and the reading is kept only
if the question supports it (read_with_model, intent_from_reading). A question that still sounds like navigation but has
no destination ("extract") is resolved by asking Molmo2 which object is meant; the reply is used only if that object is
named in the question (it answered "Office" for "what is the optimal route?"). Otherwise the answer asks for the
destination ("clarify"). A route that runs through space the camera has not seen ends with status "unseen" (a guess).

Every answer is kept for the console (with its frame, for 'What Molmo2 saw'), logged to the run's asks.jsonl, and
'Fly this route' starts the mission that flies it (goto_object seeded with the sighting, or goto_point)."""
from __future__ import annotations

import math
import re
import threading
import time
import traceback
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from . import durable
from .geometry import wrap_pi
from .mission import TERMINAL, far_hop, ground_range
from .planner import (FALLBACK_EXTRA_M, approach_goal, build_costmap, fallback_limit, object_edge_point,
                      reachable_mask, segment_clearance)
from .vlm import Sighting, VlmRequest, lift_points, strip_point_markup, trim_repetition

# ============================================================================================== parsing
_DET = r"(?:the|a|an|that|this|those|these|my|your|our|his|her|their|its)"
_SUBJ = r"(?:i|we|you|u|the\s+drone|the\s+uav|the\s+quad(?:copter)?|it|one)"
_MODAL = r"(?:do|does|would|can|could|should|might|will|shall|must|to|am\s+i\s+supposed\s+to)"
_ADV = r"(?:(?:best|optimally|safely|quickly|fastest|efficiently|most\s+efficiently|directly)\s+)?"
_GO = (r"(?:get|go|fly|travel|move|navigate|head|come|proceed|drive|hover|end\s+up|arrive|land|steer|set\s+down"
       r"|touch\s+down"
       r"|make\s+(?:it|my\s+way|our\s+way|your\s+way|its\s+way))")
_PREP = (r"(?:(?:over|up|down|back|across|all\s+the\s+way|right|straight|safely|directly|forwards?|ahead)\s+)?"
         r"(?:to|towards?|near|next\s+to|close\s+to|closer\s+to|in\s+front\s+of|beside|by|up\s+to|at)")
_REACH = r"(?:reach|approach|visit|get\s+(?:close|closer|near|nearer)\s+to)"
_MOTION = rf"(?:{_GO}\s+{_PREP}|{_REACH})"
_SUPER = (r"(?:best|optimal|optimum|fastest|quickest|shortest|safest|easiest|most\s+efficient|efficient|good|right"
          r"|correct|ideal|direct|exact)")
_PATHW = r"(?:way|route|path|directions?|flight\s+plan|trajectory|course)"
_STEPW = r"(?:commands?|actions?|steps?|maneuvers?|manoeuvres?|moves?|instructions?|sequence)"
_LEAD = r"(?:(?:please|now|ok|okay|then|so|just|and|hey)\s+)*"

_GOTO_RE = [re.compile(p) for p in (
    # is the path to X clear?
    rf"^(?:is|are)\s+(?:the\s+|my\s+|a\s+)?{_PATHW}\s+(?:to|towards?)\s+(?P<t>.+?)\s+(?:clear|free|open|blocked|safe"
    r"|obstructed|passable)$",
    # how do I get to X / how to fly to X / how would the drone best reach X
    rf"^how\s+(?:{_MODAL}\s+)?(?:{_SUBJ}\s+)?{_ADV}{_MOTION}\s+(?P<t>.+)$",
    # how do I get behind the table / between the chairs (a place next to an object)
    rf"^(?:how\s+(?:{_MODAL}\s+)?(?:{_SUBJ}\s+)?{_ADV}|{_LEAD}|(?:can|could|would|will)\s+{_SUBJ}\s+)"
    r"(?:get|go|fly|move|navigate|head|travel)\s+(?:over\s+)?(?P<rel>behind|past|beyond|between)\s+(?P<t>.+)$",
    # how would I navigate around the table to the backpack (anything, then 'to' + a noun phrase)
    rf"^how\s+(?:{_MODAL}\s+)?(?:{_SUBJ}\s+)?{_ADV}(?:{_GO}|{_REACH})\b.*?\b(?:to|towards?)\s+(?P<t>{_DET}\s.+)$",
    # what's the best way to get to X / the optimal path to X / directions to X / commands to reach X
    rf"^(?:.*?\b)?(?:{_SUPER}\s+)?(?:{_PATHW}|{_STEPW})\s+(?:(?:that\s+)?(?:would|will|can|could|should)\s+"
    rf"(?:get|take|bring)\s+(?:me|us|the\s+drone|it)\s+{_PREP}\s+|to\s+{_MOTION}\s+|for\s+(?:getting|going|flying"
    rf"|moving|travell?ing|navigating)\s+{_PREP}\s+)(?P<t>.+)$",
    rf"^(?:.*?\b)?{_PATHW}\s+(?:to|towards?|over\s+to|up\s+to)\s+(?P<t>{_DET}\s.+)$",
    # ... the quickest way over there to that guy (anything after way/route/path, then 'to' + a noun phrase)
    rf"^(?:.*?\b)?{_PATHW}\b.*?\b(?:to|towards?)\s+(?P<t>{_DET}\s.+)$",
    # fly to X / go over to X / approach X / please navigate towards X
    rf"^{_LEAD}{_MOTION}\s+(?P<t>.+)$",
    rf"^{_LEAD}(?:take|bring|lead|guide|get|fly|send|move)\s+(?:me|us|it|the\s+drone)\s+{_PREP}\s+(?P<t>.+)$",
    # can you fly to X / could the drone reach X / can i get to X
    rf"^(?:can|could|may|would|will)\s+{_SUBJ}\s+(?:please\s+)?(?:{_MOTION}|(?:take|bring|fly|get|guide|lead)\s+"
    rf"(?:me|us)\s+{_PREP})\s+(?P<t>.+)$",
    rf"^is\s+it\s+(?:possible|safe|ok|okay|feasible)\s+(?:for\s+(?:me|us|you|the\s+drone)\s+)?to\s+{_MOTION}\s+(?P<t>.+)$",
    # what commands would you send to get to X / what would you do to reach X
    rf"^what\s+(?:exact\s+|specific\s+)?{_STEPW}\s+(?:would|should|do|will|can|must|need)\s+(?:{_SUBJ}\s+)?"
    rf"(?:\w+\s+)?(?:to\s+)?{_MOTION}\s+(?P<t>.+)$",
    rf"^what\s+(?:would|should|do|will|must)\s+{_SUBJ}\s+(?:need\s+to\s+)?do\s+to\s+{_MOTION}\s+(?P<t>.+)$",
    # i want to go to X / i'd like to reach X / let's fly to X / help me get to X
    rf"^(?:i\s+want|i'd\s+like|i\s+would\s+like|i\s+need|we\s+need|we\s+want|let's|lets|let\s+us|time\s+to|help\s+me)"
    rf"\s+(?:to\s+)?{_MOTION}\s+(?P<t>.+)$",
    rf"^(?:navigation|navigate|route|path|directions?|way)\s+(?:to|towards?)\s+(?P<t>.+)$",
    # anything, then the LAST 'get/go/fly ... to <a noun phrase>': 'how would you dodge all obstacles and get to the
    # second monitor on the left', 'where should I fly to get to the whiteboard', "don't go to the chair, go to the X"
    rf"^(?:how|where|what|which|can|could|would|will|i|we|ok|okay|so|please|now|just|don't|dont|do\s+not|for|let's)\b.*"
    rf"\b(?:{_GO}|take|bring|guide|lead)\s+(?:me\s+|us\s+|it\s+|the\s+drone\s+)?{_PREP}\s+(?P<t>{_DET}\s.+)$",
)]

# trailing words of a 'where is / how far is' question that are not part of the target; 'from me' only when it does
# not complete a relation ('the person farthest from me' keeps it)
_LOC_TAIL = (r"(?:\s+(?:located|right\s+now|now|away|in\s+(?:the\s+)?(?:image|picture|view|frame|room))"
             r"|(?<!farthest)(?<!furthest)(?<!closest)(?<!nearest)\s+(?:from\s+(?:here|me|us|the\s+drone"
             r"|the\s+camera|you)|relative\s+to\s+(?:me|us|the\s+drone|you)))*")
_LOCATE_RE = [re.compile(p) for p in (
    rf"^where(?:\s+(?:is|are|was|were)|'s|s)\s+(?P<t>.+?){_LOC_TAIL}$",
    r"^where\s+(?:can|could|do|would|should)\s+(?:i|we|you)\s+(?:find|see|spot)\s+(?P<t>.+)$",
    rf"^how\s+far\s+(?:away\s+)?(?:is|are|'s)\s+(?P<t>.+?){_LOC_TAIL}$",
    r"^how\s+far\s+(?:away\s+)?(?:am\s+i|are\s+we|is\s+the\s+drone|are\s+you|is\s+it)\s+from\s+(?P<t>.+)$",
    r"^(?:(?:what(?:\s+is|'s|s)|tell\s+me|give\s+me|i\s+need)\s+)?(?:the\s+)?(?:distance|range|bearing|direction|heading)"
    r"\s+(?:to|of|towards?)\s+(?P<t>.+)$",
    rf"^how\s+(?:close|near|high(?:\s+up)?|low)\s+(?:is|are|'s)\s+(?P<t>.+?){_LOC_TAIL}$",
    r"^how\s+many\s+(?:meters?|metres?|feet|m)\s+(?:away\s+)?(?:to|is|are)\s+(?P<t>.+?)(?:\s+away)?$",
    r"^(?:is|are)\s+(?P<t>.+?)\s+(?:to|on)\s+(?:the\s+|my\s+|our\s+)?(?:left|right)\s+or\s+(?:the\s+)?(?:right|left)"
    r"(?:\s+of\s+(?:me|us|the\s+drone))?$",
    r"^(?:which|what)\s+side\s+(?:is|are)\s+(?P<t>.+?)\s+on$",
    rf"^.*?\btell\s+me\s+how\s+far\s+(?:away\s+)?(?P<t>.+?)\s+(?:is|are){_LOC_TAIL}$",
    rf"^.*?\btell\s+me\s+where\s+(?P<t>.+?)\s+(?:is|are){_LOC_TAIL}$",
    r"^(?:which|what)\s+direction\s+(?:is|are)\s+(?P<t>.+?)(?:\s+in)?$",
    rf"^{_LEAD}(?:find|locate|spot|look\s+for|search\s+for|point\s+(?:to|at|out)|show\s+me)\s+(?P<t>.+)$",
    r"^(?:can|do|could)\s+(?:you|we|i)\s+(?:see|find|spot|locate)\s+(?P<t>.+?)(?:\s+(?:anywhere|here|from\s+here"
    r"|in\s+(?:the\s+)?(?:image|view|frame|picture)))*$",
)]

_HOMEDEST = (r"(?:home(?:\s+(?:position|point|base))?|base|launch(?:\s+(?:point|site|pad|position))?|the\s+(?:home"
             r"(?:\s+(?:position|point|base))?|start(?:ing)?(?:\s+(?:point|position|spot))?|take-?off\s+(?:point|spot|position)|launch"
             r"\s+(?:point|site|pad)|base|landing\s+pad)|where\s+(?:i|we|you|it)\s+(?:started|took\s+off|launched)"
             r"(?:\s+from)?)")
_HOME_RE = re.compile(
    rf"^(?:[^,]*,\s*)?(?:{_LEAD}(?:fly|go|get|head|come|return|navigate|move|land|take\s+(?:it|us|me|the\s+drone)"
    rf"|bring\s+(?:it|us|me|the\s+drone))\s+(?:back\s+)?(?:to\s+|at\s+)?|how\s+(?:{_MODAL}\s+)?"
    rf"(?:{_SUBJ}\s+)?{_ADV}(?:get|go|fly|head|come|return|navigate|make\s+it)\s+(?:back\s+)?(?:to\s+)?|return\s+to\s+"
    r"|(?:can|could|would|will)\s+(?:you|we|i)\s+(?:please\s+)?(?:fly|go|get|head|come|return|navigate|take|bring|land)"
    r"\s+(?:it\s+|us\s+|me\s+|the\s+drone\s+)?(?:back\s+)?(?:to\s+|at\s+)?"
    r"|(?:what(?:'s|\s+is)\s+)?(?:the\s+)?(?:way|route|path)\s+(?:back\s+)?(?:to\s+)?)"
    rf"{_HOMEDEST}(?:\s+(?:please|now))?(?:\s*[,;].*)?$"
    r"|^(?:rtl|rth|return\s+to\s+launch|return\s+home|go\s+home)(?:\s+(?:now|please|pls))?$")

_CLEAR_RE = [re.compile(p) for p in (
    r"^(?:[^,]*,\s*)?(?:is|are)\s+(?:the\s+|my\s+|our\s+)?(?:path|way|route|space|area|air|coast|flight\s+path)(?:\s+(?:straight\s+)?"
    r"(?:ahead|forward|in\s+front(?:\s+of\s+(?:me|us|you|the\s+drone|it))?))?\s+(?:clear|free|open|blocked|safe"
    r"|obstructed|passable)\b",
    r"^(?:are\s+there\s+|is\s+there\s+|any\s+)(?:any\s+)?(?:obstacles?|obstructions?|things?|anything)\s+(?:straight\s+)?"
    r"(?:ahead|in\s+front|in\s+(?:the|my|our)\s+(?:flight\s+)?(?:way|path)|blocking)",
    r"^what(?:'s|\s+is|s)\s+(?:blocking\s+(?:me|us|the\s+drone|the\s+(?:way|path))|in\s+(?:the|my|our)\s+(?:way|path)"
    r"|(?:straight\s+)?ahead\s+of\s+(?:me|us|the\s+drone|you))",
    r"^(?:can|could|is\s+it\s+safe\s+to|is\s+it\s+possible\s+to)\s+(?:i\s+|we\s+|you\s+|the\s+drone\s+)?(?:fly|go|move)"
    r"\s+(?:straight\s+)?(?:forward|ahead|straight)(?:\s+safely)?$",
    r"^(?:will|would)\s+(?:i|we|you|the\s+drone)\s+(?:hit|crash\s+into|collide\s+with)\s+(?:anything|something)",
    r"^(?:the\s+)?(?:path|way|route)(?:\s+(?:straight\s+)?ahead)?\s+(?:clear|free|open|blocked)$",
    r"^what\s+(?:obstacles?|obstructions?|things?)\s+(?:are|is)\s+(?:there\s+)?(?:straight\s+|directly\s+)?(?:ahead|in\s+front)",
    r"^how\s+far\s+(?:can|could)\s+(?:i|we|you|the\s+drone|it)\s+(?:fly|go|move|travel)\s+(?:straight\s+)?"
    r"(?:ahead|forward|straight)",
    r"^how\s+much\s+(?:free\s+|open\s+|clear\s+)?(?:space|room)\s+(?:is\s+there\s+)?(?:straight\s+|directly\s+)?"
    r"(?:ahead|in\s+front)",
    r"\bcheck\s+(?:if|whether)\s+(?:(?:the\s+)?(?:path|way|route)\s+(?:straight\s+)?(?:ahead\s+)?is\s+(?:clear|free|open)"
    r"|(?:anything|something)\s+is\s+(?:directly\s+|straight\s+)?(?:ahead|in\s+front))",
    r"^if\s+(?:i|we|you|the\s+drone)\s+(?:fly|go|move)\s+(?:straight|forward|ahead)\b.*\b(?:hit|crash|collide)",
)]

_NUMW = {"a": 1.0, "an": 1.0, "one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0, "five": 5.0, "six": 6.0,
         "seven": 7.0, "eight": 8.0, "nine": 9.0, "ten": 10.0, "half a": 0.5}
_NUM = (r"(?:(?:about|around|roughly|approximately|approx|~)\s*)?"
        r"(?P<n>\d+(?:\.\d+)?|half\s+a|a|an|one|two|three|four|five|six|seven|eight|nine|ten)")
_UNIT = r"(?P<u>m|meters?|metres?|cm|centimeters?|centimetres?|ft|feet|foot|inch(?:es)?)"
_DIRW = r"(?P<d>forwards?|fwd|ahead|straight(?:\s+ahead)?|back(?:wards?)?|bwd|left|right|up(?:wards?)?|down(?:wards?)?)"
_MV = r"(?:fly|go|move|head|travel|drive|translate|strafe|slide|shift|step|advance)(?:\s+(?:the\s+drone|the\s+uav|it|us))?"
_VMV = r"(?P<v>climb|ascend|rise|raise|descend|drop|lower|back\s+up|reverse|advance)(?:\s+(?:the\s+drone|the\s+uav|it|us))?"
_PRE = (rf"^{_LEAD}(?:how\s+(?:do|would|can|could|should|to)\s+(?:i\s+|we\s+|you\s+|the\s+drone\s+|it\s+)?"
        r"|(?:can|could|would|will)\s+(?:you|i|we|the\s+drone)\s+(?:please\s+)?|what\s+(?:happens|would\s+happen)\s+if\s+"
        r"(?:i|we|you|the\s+drone|it)\s+|what\s+(?:commands?|would\s+you\s+do)\s+(?:to\s+)?|is\s+it\s+safe\s+to\s+"
        r"|i\s+(?:need|want)\s+(?:you\s+|the\s+drone\s+|it\s+)?to\s+|let's\s+|lets\s+)?")
_MOVE_RE = [re.compile(p) for p in (
    rf"{_PRE}{_MV}\s+(?:by\s+)?{_NUM}\s*{_UNIT}?\s+(?:to\s+the\s+|to\s+my\s+|to\s+your\s+)?{_DIRW}$",
    rf"{_PRE}{_MV}\s+(?:to\s+the\s+)?{_DIRW}\s+(?:by\s+|for\s+)?{_NUM}\s*{_UNIT}?$",
    rf"{_PRE}{_VMV}\s+(?:up\s+|down\s+)?(?:by\s+)?{_NUM}\s*{_UNIT}?$",
    rf"^{_LEAD}{_DIRW}\s+(?:by\s+)?{_NUM}\s*{_UNIT}$",                       # 'fwd 3m'
)]
_ANG = (r"(?P<a>\d+(?:\.\d+)?|ninety|forty[\s-]five|thirty|sixty|fifteen|twenty|ten|one\s+eighty"
        r"|(?:a|one)\s+hundred\s+(?:and\s+)?eighty|a\s+quarter(?:\s+turn)?|half\s+a\s+turn|a\s+half\s+turn)")
_ANGW = {"ninety": 90.0, "forty five": 45.0, "forty-five": 45.0, "thirty": 30.0, "sixty": 60.0, "fifteen": 15.0,
         "twenty": 20.0, "ten": 10.0, "one eighty": 180.0, "a hundred eighty": 180.0, "a hundred and eighty": 180.0,
         "one hundred eighty": 180.0, "one hundred and eighty": 180.0, "a quarter": 90.0, "a quarter turn": 90.0,
         "half a turn": 180.0, "a half turn": 180.0}
_TURN_RE = [re.compile(p) for p in (
    rf"{_PRE}(?:turn|rotate|yaw|spin|pivot)\s+(?:to\s+the\s+|to\s+your\s+|to\s+my\s+)?(?P<td>left|right|clockwise"
    rf"|counter-?clockwise|anti-?clockwise|ccw|cw|around)(?:\s+(?:by\s+)?{_ANG}\s*(?:°|deg(?:rees?)?|degs?)?)?$",
    rf"{_PRE}(?:turn|rotate|yaw|spin|pivot)\s+(?:by\s+)?{_ANG}\s*(?:°|deg(?:rees?)?|degs?)\s+"
    r"(?:to\s+the\s+)?(?P<td>left|right|clockwise|counter-?clockwise|anti-?clockwise|ccw|cw)$",
    rf"^{_LEAD}(?:do|make|perform)\s+(?:a\s+)?(?P<td>180|one\s+eighty|u-?turn)$",
)]
_VAGUE_MOVE = re.compile(  # a move or turn with no distance or angle: 'fly forward', 'descend', 'move up a bit'
    rf"^{_LEAD}(?:can\s+you\s+|could\s+you\s+|please\s+)?(?:(?P<turn>turn|rotate|yaw|spin)\s+(?:a\s+(?:bit|little)\s+)?"
    r"(?:to\s+the\s+)?(?:clockwise|counter-?clockwise|anti-?clockwise|cw|ccw)?(?:\s+a\s+(?:bit|little))?"
    rf"|(?:{_MV}\s+(?:a\s+(?:bit|little)\s+)?{_DIRW}|{_VMV}|{_MV}\s+(?:a\s+(?:bit|little)\s+)?(?:closer|nearer|higher|lower))"
    r"(?:\s+(?:a\s+(?:bit|little|smidge|tad|touch)|some|slightly|more))?(?:\s*,?\s*not\s+too\s+(?:much|far))?)$")
_DIRS = {"forward": (1, 0, 0), "forwards": (1, 0, 0), "ahead": (1, 0, 0), "straight": (1, 0, 0),
         "straight ahead": (1, 0, 0), "advance": (1, 0, 0), "back": (-1, 0, 0), "backward": (-1, 0, 0),
         "backwards": (-1, 0, 0), "back up": (-1, 0, 0), "reverse": (-1, 0, 0), "left": (0, 1, 0), "right": (0, -1, 0),
         "up": (0, 0, 1), "upward": (0, 0, 1), "upwards": (0, 0, 1), "climb": (0, 0, 1), "ascend": (0, 0, 1),
         "rise": (0, 0, 1), "fwd": (1, 0, 0), "bwd": (-1, 0, 0), "raise": (0, 0, 1), "down": (0, 0, -1), "downward": (0, 0, -1), "downwards": (0, 0, -1),
         "descend": (0, 0, -1), "drop": (0, 0, -1), "lower": (0, 0, -1)}
_UNITS = {"m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0, "cm": 0.01, "centimeter": 0.01,
          "centimeters": 0.01, "centimetre": 0.01, "centimetres": 0.01, "ft": 0.3048, "feet": 0.3048, "foot": 0.3048,
          "inch": 0.0254, "inches": 0.0254}

# navigation wording without a destination the rules could read: Molmo2 is asked which object is meant
_NAV_HINT = [re.compile(p) for p in (
    r"\b(?:navigat\w*|end\s+up\s+(?:at|near|next|by|beside|in\s+front)|make\s+it\s+(?:to|there)|take\s+me|bring\s+me"
    r"|land\s+(?:near|next|by|beside)|(?:get|go|fly|head|come|move|travel)\s+(?:over\s+)?there)\b",
    r"\b(?:way|route|path|directions?|flight\s+plan|trajectory)(?:\s+(?:there|over\s+there|to\s+(?:get|go|fly|reach"
    r"|move|travel|navigate|head|approach)\b.*))?$",
    r"\b(?:get|go|fly|head|travel|move|navigate)\s+(?:over\s+)?to\b",
    r"\b(?:which|what)\s+(?:route|path|way)\s+(?:should|do|would|can|must)\b",
)]
_DIRECTION_ONLY = re.compile(r"^(?:the\s+)?(?:left|right|forward|forwards|ahead|back|backwards?|up|down|front)$")
_NOT_A_DESTINATION = {"navigation", "destination", "route", "path", "way", "direction", "directions", "camera", "image",
                      "picture", "view", "target", "goal", "place", "location", "operator", "there", "here", "it",
                      "somewhere", "drone"}
_CUT = re.compile(r"\s*(?:[,;?!]|\.(?:\s|$)|\s+(?:and\s+then|then|and\s+(?:land|hover|stop|hold|wait|come\s+back|return"
                  r"|stay|look|take)|so\s+(?:that|i|we)|without|while|avoiding|but|because|since)\b)")
_TRAIL = re.compile(r"\s+(?:optimally|safely|quickly|efficiently|directly|fast|now|please|asap|exactly|precisely|again"
                    r"|from\s+here|from\s+where\s+(?:i|we|you)\s+(?:am|are)|right\s+now|step\s+by\s+step"
                    r"|in\s+the\s+(?:best|fastest|quickest|shortest|safest|optimal|most\s+efficient)\s+way"
                    r"|(?:the|in\s+the)?\s*(?:best|fastest|quickest|shortest|safest|optimal)\s+(?:way|route|path)"
                    r"|as\s+(?:fast|quickly|safely|directly)\s+as\s+(?:possible|you\s+can)|if\s+(?:possible|you\s+can)"
                    r"|with\s+the\s+drone|by\s+drone|with\s+(?:exact\s+)?commands|(?:in|using)\s+(?:the\s+)?(?:fewest"
                    r"|least)\s+\w+)$")
_BAD_TARGET = re.compile(r"^(?:left|right|front|back|top|bottom|side|forward|ahead|there|here|it|that|this|them|me|us"
                         r"|you|somewhere|anywhere|everywhere|home|base)$|^(?:what|which|who|how|why|when|where|whether"
                         r"|if|know|see"
                         r"|do|be|have|make|understand|learn|work|use|take|sleep|describe|explain|avoid)\b")
_EGO = [(re.compile(r"\b(from|to|near|nearest|closest\s+to|farthest\s+from|furthest\s+from|behind|beside|in\s+front\s+of"
                    r"|next\s+to|of|than|toward|towards)\s+(?:me|us|you|here|the\s+drone)\b"), r"\1 the camera"),
        (re.compile(r"\b(?:my|our|your)\s+(left|right)\b"), r"the \1"),
        (re.compile(r"\b(?:my|our|your)\b"), "the")]
_PLACE = re.compile(r"\b(?:space|area|spot|floor|ground|gap|opening|clearing|aisle|corridor|hallway|passage|middle"
                    r"|cent(?:er|re)|corner|place|position|location|point|zone|pad|landing|doorway)\b")
_HEAD_CUT = re.compile(r"\s+(?:in|on|at|of|near|next|by|behind|between|under|underneath|below|above|with|from|to|beside"
                       r"|that|which|where|who|across|along|past|beyond|around|inside|outside|over|left|right|closest"
                       r"|nearest|farthest|furthest)\b")
_STOPW = {"the", "a", "an", "of", "to", "in", "on", "at", "near", "next", "by", "with", "and", "or", "that", "this",
          "those", "these", "is", "are", "it", "its", "for", "from", "into", "onto", "over", "under", "behind", "front",
          "left", "right", "one"}

CLEAR_PROMPT = ("Is the path straight ahead of the camera clear of obstacles? Answer yes or no, then name the nearest "
                "obstacle in the way and where it is.")


@dataclass
class Intent:
    kind: str                       # goto | locate | home | move | clear | ask | extract | clarify
    question: str
    target: str = ""                # the destination as the operator named it
    phrase: str = ""                # what Molmo2 is asked to point at ('me' -> 'the camera')
    place: bool = False             # a place (open floor, the space between ...) rather than an object
    move: dict | None = None        # move: forward_m, left_m, up_m, turn_deg
    land: bool = False              # 'land next to X': the route, then the pilot lands
    note: str = ""

    def as_dict(self):
        return {k: v for k, v in self.__dict__.items() if v not in ("", None, False)}


def _norm(q: str) -> str:
    q = (q or "").replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return " ".join(q.lower().split()).strip(" ?!.\"'`")


def clean_target(t: str) -> str:
    """'the chair optimally?' -> 'chair'; 'the big drone on the table, how' -> 'big drone on the table'."""
    t = " ".join((t or "").split()).strip(" .?!,;:'\"`")
    t = _CUT.split(t, maxsplit=1)[0]
    prev = None
    while prev != t:
        prev = t
        t = _TRAIL.sub("", t).strip(" .?!,;:'\"`")
    return re.sub(rf"^(?:{_DET})\s+", "", t).strip()


def pointing_phrase(target: str) -> str:
    """The target as Molmo2 should read it: the operator is the camera ('the person farthest from me' -> 'the
    person farthest from the camera', 'the chair on my left' -> 'the chair on the left')."""
    p = target
    for rx, rep in _EGO:
        p = rx.sub(rep, p)
    return " ".join(p.split())


def is_place(phrase: str) -> bool:
    """A place to fly to (open floor, the space between the chairs, the middle of the room) rather than an object to
    stop in front of: decided by the phrase's head ('the chair in the corner' is a chair)."""
    head = _HEAD_CUT.split(phrase, maxsplit=1)[0]
    return bool(_PLACE.search(head))


def head_phrase(phrase: str) -> str:
    """'backpack under the table' -> 'backpack' (the words before the first relation)."""
    return _HEAD_CUT.split(phrase, maxsplit=1)[0].strip()


def yes_no_question(phrase: str) -> str:
    art = "an" if re.match(r"[aeiou]", phrase) and not re.match(r"(?:one|uni|use|eu)", phrase) else "a"
    return f"Is there {art} {phrase} in this image? Answer yes or no."


def short_yes_no(text: str) -> str:
    """'No. There' (cut at 3 tokens) -> 'No.'; anything else as it came, trimmed."""
    m = re.match(r"\s*[\"']?(yes|no)\b", text or "", re.I)
    return (m.group(1).capitalize() + ".") if m else " ".join((text or "").split())[:40]


def _valid_target(t: str) -> bool:
    return bool(t) and len(t) <= 80 and re.search(r"[a-z]", t) is not None and not _BAD_TARGET.match(t)


def _num(s: str) -> float:
    s = " ".join(s.split())
    return _NUMW[s] if s in _NUMW else float(s)


def _match_move(q: str) -> dict | None:
    """A move or turn in q, else None. Tried on the whole question, then on its first clause ('fly 4 m forward then
    turn left 90': the first leg) and on its last comma clause ('not forward, go backwards 1.5 m'). The returned dict
    has 'first_of_several' set when only part of the question was read."""
    q = re.sub(r"\s+(?:pls|plz|please|thanks|thx|thank\s+you)$", "", q)
    first = _CUT.split(q, maxsplit=1)[0].strip()
    last = q.rsplit(",", 1)[-1].strip()
    for k, cand in enumerate(dict.fromkeys(c for c in (q, first, last) if c)):
        mv = _match_move_one(cand)
        if mv is not None:
            if cand == first and cand != q and re.search(r"\b(?:then|and\s+then|after\s+that|and\s+(?:go|fly|turn|head))\b",
                                                        q[len(first):]):
                mv["first_of_several"] = True
            return mv
    return None


def _match_move_one(q: str) -> dict | None:
    for rx in _MOVE_RE:
        m = rx.match(q)
        if not m:
            continue
        g = m.groupdict()
        word = " ".join((g.get("d") or g.get("v") or "").split())
        vec = _DIRS.get(word)
        dist = _num(g["n"]) * _UNITS.get(g.get("u") or "m", 1.0)
        if vec is None or not (0.0 < dist <= 50.0):
            continue
        return {"forward_m": vec[0] * dist, "left_m": vec[1] * dist, "up_m": vec[2] * dist, "turn_deg": 0.0}
    for rx in _TURN_RE:
        m = rx.match(q)
        if not m:
            continue
        td, a = " ".join(m.group("td").split()), m.groupdict().get("a")
        if td in ("180", "one eighty", "u-turn", "uturn"):
            td = "around"
        a = None if a is None else " ".join(a.split())
        ang = 180.0 if td == "around" else (_ANGW[a] if a in _ANGW else float(a) if a else 90.0)
        if not 0.0 < ang <= 180.0:
            continue
        left = td in ("left", "around", "ccw") or ("counter" in td or "anti" in td)
        return {"forward_m": 0.0, "left_m": 0.0, "up_m": 0.0, "turn_deg": ang if left else -ang}
    return None


def _object_intent(kind, question, target, rel=None, land=False) -> Intent:
    if rel:
        named = f"{rel} the {target}"
        return Intent(kind, question, named, pointing_phrase(f"space {rel} the {target}"), True, land=land)
    phrase = pointing_phrase(target)
    return Intent(kind, question, target, phrase, is_place(phrase), land=land)


def parse(question: str) -> Intent:
    """What the operator asks for (see the module docstring); no model involved."""
    q = _norm(question)
    if not q:
        return Intent("clarify", question, note="Type a question about what the camera sees.")
    mv = _match_move(q)
    if mv is not None:
        several = mv.pop("first_of_several", False)
        return Intent("move", question, move=mv,
                      note="Only the first move is planned; ask again from there for the next." if several else "")
    if _HOME_RE.match(q):
        return Intent("home", question, target="home")
    vague = _VAGUE_MOVE.match(q)
    if vague:                            # a move without a distance: never let Molmo2 answer it in prose
        d = vague.group("d") or vague.group("v") or (re.search(r"\b(higher|lower)\b", q) or [None, ""])[1] or ""
        if vague.group("turn"):
            return Intent("clarify", question, note="How many degrees? e.g. 'turn right 30' or 'turn left 90'.")
        if "closer" in q or "nearer" in q:
            return Intent("clarify", question, note="Closer to what? Name it, e.g. 'how do I get closer to the chair?', "
                                                    "or give a distance: 'fly 1 m forward'.")
        ex = {"up": "climb 1 m", "higher": "climb 1 m", "lower": "descend 0.5 m", "climb": "climb 1 m", "ascend": "climb 1 m", "rise": "climb 1 m", "raise": "climb 1 m",
              "down": "descend 0.5 m", "descend": "descend 0.5 m", "drop": "descend 0.5 m", "lower": "descend 0.5 m",
              "left": "fly 1 m left", "right": "fly 1 m right", "back": "fly 1 m back", "backward": "fly 1 m back",
              "backwards": "fly 1 m back", "reverse": "fly 1 m back"}.get(d.split()[0] if d else "", "fly 2 m forward")
        return Intent("clarify", question, note=f"How far? Give a distance, e.g. '{ex}'.")
    if any(rx.search(q) for rx in _CLEAR_RE):
        return Intent("clear", question)
    rejected = None                      # a navigation pattern matched, but what follows is not a destination
    for rx in _GOTO_RE:
        m = rx.match(q)
        if not m:
            continue
        t = clean_target(m.group("t"))
        if _valid_target(t):
            land = bool(re.search(r"\b(?:land|set\s+down|touch\s+down)\b", q[:m.start("t")]))
            it = _object_intent("goto", question, t, m.groupdict().get("rel"), land)
            if re.search(r"\b(?:and\s+then|then|after\s+that|and\s+(?:go|fly|head)\s+to)\b", q[m.start("t"):]):
                it.note = "Only the first destination is planned; ask again from there for the next leg."
            return it
        rejected = rejected or t
    for rx in _LOCATE_RE:
        m = rx.match(q)
        if not m:
            continue
        t = clean_target(m.group("t"))
        if _valid_target(t):
            return _object_intent("locate", question, t)
    if rejected is not None:
        if _DIRECTION_ONLY.match(rejected):
            return Intent("clarify", question, note=f"How far? Give a distance, e.g. 'fly 2 m {rejected.split()[-1]}'.")
        return Intent("ask", question)   # 'how do I get to know this area': not a place to fly to
    if any(rx.search(q) for rx in _NAV_HINT):
        return Intent("extract", question)
    return Intent("ask", question)


_PRONOUN = [  # follow-ups that point back at the previous answer's target
    (re.compile(r"\b(get|go|fly|head|travel|move|navigate|come)\s+(?:over\s+)?there\b"), r"\1 to the {t}"),
    (re.compile(r"\b(to|towards?|reach|approach|find|locate|near|from|of)\s+(?:it|that\s+one|that|them|there)\b"),
     r"\1 the {t}"),
    (re.compile(r"^(where|how\s+far(?:\s+away)?)\s+(is|are|'s)\s+(?:it|that\s+one|that|they|them)\b"), r"\1 \2 the {t}"),
]


def resolve_followup(question: str, prev_phrase: str | None) -> Intent | None:
    """'how do I get there?' / 'how far is it?' / 'fly to it' right after a question about a target: the same
    question about that target. None when the question is not such a follow-up."""
    if not prev_phrase:
        return None
    q = _norm(question)
    out = q
    for rx, rep in _PRONOUN:
        out = rx.sub(rep.replace("{t}", prev_phrase.replace("\\", "")), out)
    if out == q:
        return None
    it = parse(out)
    if it.kind not in ("goto", "locate"):
        return None
    it.question = question
    word = (re.findall(r"\b(?:that one|it|that|them|they|there)\b", q) or ["it"])[-1]
    it.note = f"“{word}” taken as the {prev_phrase} (your previous question)."
    return it


_QUAL = re.compile(r"^\s*(?:on|in|at|near|by|next\s+to|behind|beside|under|over|above|below|left|right|closest|nearest"
                   r"|farthest|furthest|from|against|along|across|between|in\s+front\s+of|to\s+the\s+(?:left|right))\b")


def with_qualifier(target: str, question: str) -> str:
    """Molmo2's short reading of the destination, completed with what the question says right after it ('second
    monitor' + '... on the left side of the room'): its noun phrase drops the qualifier that picks the instance."""
    q = _norm(question)
    i = q.find(target)
    if i < 0:
        return target
    rest = q[i + len(target):]
    if not _QUAL.match(rest):
        return target
    full = clean_target(target + rest)
    return full if full.startswith(target) and len(full) <= 80 else target


def extraction_prompt(question: str) -> str:
    return (f'An operator asked a drone: "{question.strip()}". Which object or place in this image should the drone '
            'end up at? Reply with only that object as a short noun phrase, or "none" if no destination is named.')


def accept_extraction(reply: str, question: str) -> str | None:
    """Molmo2's reading of the destination, used only if every word of it appears in the question (it invents
    destinations: 'Office' for 'what is the optimal route?')."""
    r = clean_target(_norm(reply))
    if (not r or r in ("none", "nothing", "no", "unknown", "n/a", "no destination") or len(r) > 60
            or not _valid_target(r) or r in _NOT_A_DESTINATION):
        return None
    qw = set(re.findall(r"[a-z0-9]+", _norm(question)))
    words = [w for w in re.findall(r"[a-z0-9]+", r) if w not in _STOPW]

    def named(w):
        return w in qw or w.rstrip("s") in qw or f"{w}s" in qw or f"{w}es" in qw
    return r if words and all(named(w) for w in words) else None


_X = r"(?:the|that|this)\s+(?P<x>[a-z][a-z0-9\- ]{0,40}?)"
_PRESUP_RE = [re.compile(p) for p in (
    rf"^what(?:'s|s|\s+is|\s+are)\s+{_X}\s+(?:doing|holding|wearing|carrying|reading|watching|saying|eating|drinking"
    r"|using|playing|looking\s+at|pointing\s+at|facing|made\s+of)$",
    rf"^what\s+(?:colou?r|size|shape|kind|type|brand|model|make)\s+(?:of\s+\w+\s+)?(?:is|are)\s+{_X}$",
    rf"^what\s+(?:does|do)\s+{_X}\s+look\s+like$",
    rf"^how\s+(?:tall|big|large|wide|high|old|heavy|long)\s+(?:is|are)\s+{_X}$",
    rf"^(?:is|are)\s+{_X}\s+(?:open|closed|shut|on|off|empty|full|moving|lit|broken|running|occupied|turned\s+on"
    r"|turned\s+off|plugged\s+in|standing|sitting|working|charging|powered|tidy|messy|clean|dirty)$",
    rf"^what(?:'s|s|\s+is|\s+are)\s+(?:on|in|under|behind|inside|beside|above|below|next\s+to|on\s+top\s+of|in\s+front"
    rf"\s+of)\s+{_X}$",
    rf"^(?:who|what)\s+is\s+{_X}$",
    rf"^(?:describe|tell\s+me\s+about)\s+{_X}$",
)]
_ABSTRACT = {"weather", "time", "date", "temperature", "scene", "image", "picture", "photo", "view", "camera", "frame",
             "room", "place", "area", "situation", "setting", "lighting", "light level", "best way", "way", "route", "path",
             "plan", "mission", "status", "battery", "altitude", "speed", "distance", "problem", "answer", "question",
             "drone", "goal", "target", "map"}


def presupposed_subject(question: str) -> str | None:
    """The object a free question takes for granted ('what is the person doing?' -> 'person'), for the existence check
    asked first: Molmo2 answers such questions about whatever it is asked, present or not (2026-11-12, an empty lab:
    'The person is working in a cluttered office environment ...'). Only these question forms, and concrete things."""
    q = re.sub(r"\s+or\s+(?:not|\w+)$", "", _EGO[0][0].sub(_EGO[0][1], _norm(question)))   # 'open or closed'
    for rx in _PRESUP_RE:
        m = rx.match(q)
        if m:
            x = " ".join(m.group("x").split())
            if x and x not in _ABSTRACT and x.split()[-1] not in _ABSTRACT and _valid_target(x):
                return x
    return None


def is_attribute_question(question: str) -> bool:
    """A question about an object's state, kind or looks ('is the door open or closed?', 'what kind of tree is the one
    on the right?'): a free question, never a navigation request, whatever the model reading says."""
    q = _EGO[0][0].sub(_EGO[0][1], _norm(question))
    q = re.sub(r"\s+or\s+(?:not|\w+)$", "", q)                       # 'open or closed' -> 'open'
    return (any(rx.match(q) for rx in _PRESUP_RE) or bool(re.match(r"^(?:is|are)\s+there\b", q))
            or bool(re.match(r"^(?:how\s+many\s+(?!(?:meters?|metres?|feet|foot|m)\b)|count\b|describe\s+(?:the\s+)?(?:scene"
                             r"|image|view|room|picture)|what\s+(?:do|can)\s+you\s+see)", q)))


# ============================================================================================== the model's reading
# Questions the rules above read as no navigation request ('ask', 'extract') are read once more by Molmo2's language
# model, text only, constrained to one slot line; code converts numbers and units and a validator keeps only slots the
# question supports (an amount the operator wrote, a target made of the question's words). Measured 2026-11-12 on a
# blind set of 90 questions: rules alone 63 % right, rules + this reading 87 % (every navigation kind 93-100 %), about
# 0.6 s per reading (research_lab/experiments/x1_llm_parser.py, the prompt and grammar used here).
READ_SYSTEM = """You route a drone operator's message to the drone's command handler. The operator watches the drone's camera.
Reply with exactly one line, in one of these forms:
goto: <object>      fly to an object or place the operator wants to reach (how do I get to X, take me to X, route to X)
land: <object>      fly to the object and land on or next to it
locate: <object>    where is X, how far is X, can you see X, find X, is X on my left or right, how close is X
home:               return to home, base, the take-off or launch point, where the drone started
move: <direction> <number> <unit>   a relative move with an amount; direction is one of forward, back, left, right,
                    up, down, turn left, turn right; unit is one of m, cm, ft, in, yd, deg
clear:              is the path ahead clear, any obstacles ahead, will the drone hit something, how far can it fly ahead
ask:                any other question about the scene (count, describe, colour, read text, what is X doing)
clarify:            the operator wants to fly or move but names no destination, or a move has no amount

Rules:
- <object> is the object as the operator named it, with the words that pick out which one ("chair on the left",
  "tallest tree"), lower case, without "the".
- If the operator says not to go to one thing but to another, the object is the other one.
- Write numbers as digits ("ninety" -> 90, "a couple of" -> 2). "turn around" is "turn left 180 deg". A turn with no
  unit is in deg; a distance with no unit is in m.
- Never answer the question itself."""
READ_EXAMPLES = [
    ("how would I reach the red door from here", "goto: red door"),
    ("set down beside the blue tent", "land: blue tent"),
    ("is the backpack far away?", "locate: backpack"),
    ("which side is the lamp on", "locate: lamp"),
    ("return to the launch point", "home:"),
    ("go up three feet please", "move: up 3 ft"),
    ("rotate right by 45", "move: turn right 45 deg"),
    ("anything blocking the way in front of us?", "clear:"),
    ("what does the sign on the wall say?", "ask:"),
    ("fly backward", "clarify:"),
    ("plot me a course", "clarify:"),
    ("skip the lamp and head to the sofa instead", "goto: sofa"),
]
READ_GRAMMAR = (r"(goto|land|locate): [a-z0-9][a-z0-9 ,'./-]{0,60}|(home|clear|ask|clarify):|"
                r"move: (forward|back|left|right|up|down|turn left|turn right) [0-9]{1,3}(\.[0-9]{1,2})? (m|cm|ft|in|yd|deg)")
_READ_UNITS = {"m": 1.0, "cm": 0.01, "ft": 0.3048, "in": 0.0254, "yd": 0.9144, "deg": 1.0}
_READ_NUMW = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
              "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "forty-five": 45,
              "forty five": 45, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "half": 0.5,
              "a hundred and eighty": 180, "one hundred eighty": 180, "hundred": 100, "a couple": 2, "couple": 2}
_PRONOUNS = {"there", "it", "that", "this", "here", "them", "that one", "somewhere"}


def read_messages(question: str) -> list:
    """Chat messages for the reading (Molmo2's chat template has no system role: the instructions open the first
    user turn, the examples follow as turns)."""
    m = []
    for k, (q, a) in enumerate(READ_EXAMPLES):
        m += [{"role": "user", "content": (READ_SYSTEM + "\n\nMessage: " if k == 0 else "") + q},
              {"role": "assistant", "content": a}]
    return m + [{"role": "user", "content": " ".join(question.split())[:300]}]


def read_with_model(backend, question: str, timeout_s: float = 10.0) -> dict | None:
    """One text-only, grammar-constrained request to the Molmo2 server behind backend (VLLMBackend): {'raw', 'ms'}.
    None when the backend is not that server (the simulator's stand-in) or the request fails."""
    session, url = getattr(backend, "session", None), getattr(backend, "url", None)
    if session is None or not url or getattr(backend, "name", "vllm") != "vllm":
        return None                                # the regex constraint is vLLM's: other servers get the rules
    try:
        model = backend.model or (backend.info() or {}).get("model")
        if not model:
            return None
        body = {"model": model, "messages": read_messages(question), "max_tokens": 28, "temperature": 0.0,
                "structured_outputs": {"regex": READ_GRAMMAR}}
        t0 = time.perf_counter()
        r = session.post(url.rstrip("/") + "/v1/chat/completions", json=body, timeout=timeout_s)
        if r.status_code != 200:
            return None
        text = (r.json()["choices"][0]["message"]["content"] or "").strip()
        return {"raw": text, "ms": round((time.perf_counter() - t0) * 1000)}
    except Exception:
        return None


def _numbers_in(q: str) -> set:
    ql = q.lower()
    ns = {float(x) for x in re.findall(r"\d+(?:\.\d+)?", ql)}
    for w, v in _READ_NUMW.items():
        if re.search(rf"\b{w}\b", ql):
            ns.add(float(v))
    if re.search(r"\b(?:around|u-?turn|about[- ]face)\b", ql):
        ns.add(180.0)
    if re.search(r"\bquarter\b", ql):
        ns.add(90.0)
    return ns


def intent_from_reading(question: str, raw: str) -> Intent | None:
    """The model's slot line -> an Intent, or None when the line is unusable or claims what the question does not say
    (an amount the operator did not write, a target that is not words of the question, 'ask')."""
    line = (raw or "").strip().splitlines()[0].strip().lower() if (raw or "").strip() else ""
    m = re.match(r"^(goto|land|locate|home|clear|ask|clarify|move)\s*:\s*(.*)$", line)
    if not m:
        return None
    kind, rest = m.group(1), m.group(2).strip().strip(".")
    if kind == "ask":
        return None
    if kind in ("goto", "land", "locate"):
        t = clean_target(re.sub(r"^(?:the|a|an)\s+", "", rest))
        qw = set(re.findall(r"[a-z0-9]+", _norm(question)))
        ws = [w for w in re.findall(r"[a-z0-9]+", t) if w not in _STOPW]
        if (not t or t in _PRONOUNS or not _valid_target(t) or not ws
                or not all(w in qw or w.rstrip("s") in qw or f"{w}s" in qw for w in ws)):
            return None
        return _object_intent("locate" if kind == "locate" else "goto", question, t, land=kind == "land")
    if kind == "move":
        mm = re.match(r"^(turn left|turn right|forward|back|left|right|up|down)\s+([0-9.]+)\s*([a-z]*)", rest)
        if not mm or float(mm.group(2)) not in _numbers_in(question):
            return None
        d, n, u = mm.group(1), float(mm.group(2)), mm.group(3) or ("deg" if mm.group(1).startswith("turn") else "m")
        mv = {"forward_m": 0.0, "left_m": 0.0, "up_m": 0.0, "turn_deg": 0.0}
        if d.startswith("turn"):
            if u != "deg" or not 0.0 < n <= 180.0:
                return None
            mv["turn_deg"] = n if d == "turn left" else -n
        else:
            v = n * _READ_UNITS.get(u, 1.0)
            if u == "deg" or not 0.0 < v <= 50.0:
                return None
            key, sign = {"forward": ("forward_m", 1), "back": ("forward_m", -1), "left": ("left_m", 1),
                         "right": ("left_m", -1), "up": ("up_m", 1), "down": ("up_m", -1)}[d]
            mv[key] = sign * v
        return Intent("move", question, move=mv)
    if kind == "home":
        return Intent("home", question, target="home")
    if kind == "clarify":
        return Intent("clarify", question, note="Name where the drone should go (e.g. 'how do I get to the chair?') or "
                                                "give an amount ('fly 2 m forward', 'turn left 45').")
    return Intent(kind, question)                                       # clear


def ask_prompt(question: str) -> tuple[str, int]:
    """(prompt, max_tokens) for a free question. Molmo2's own formats are left alone: 'How many X are there?' makes it
    point at each X and count, which an added instruction destroys (2026-11-06: 'several chairs' instead of 4).
    Other questions get 'the camera' for the operator and a brevity instruction (7 s rambles -> ~3 s answers)."""
    q = " ".join(question.split())
    ql = _norm(q)
    if re.match(r"^(?:how\s+many|count|point|number\s+of|show\s+(?:me\s+)?all|find\s+all|track)\b", ql) or "answer" in ql:
        return q, 160
    q2 = _EGO[0][0].sub(_EGO[0][1], q)
    if not q2.rstrip().endswith(("?", ".", "!")):
        q2 = q2.rstrip() + "?"
    return f"{q2} Answer in at most three short sentences.", 120


# ============================================================================================== geometry
V_UP, V_DOWN = 1.0, 0.75     # m/s, climb/descent estimate (ArduPilot WPNAV_SPEED_UP/DN as in config/sitl_extra.parm)


def _m(x: float) -> str:
    """A horizontal distance for the operator: 0.15 -> '0.15', 2.04 -> '2.0' (one rounding everywhere it is shown)."""
    return f"{abs(float(x)):.2f}" if abs(float(x)) < 0.95 else f"{abs(float(x)):.1f}"


def compass(yaw_enu: float) -> str:
    """ENU yaw (rad; 0 = east, counter-clockwise) -> 'N', 'NE', ..."""
    b = (90.0 - math.degrees(yaw_enu)) % 360.0
    return ("N", "NE", "E", "SE", "S", "SW", "W", "NW")[int((b + 22.5) // 45) % 8]


def rel_to(pose, w) -> tuple[float, float]:
    """(horizontal distance m, bearing relative to the drone's heading deg, + = left) of world point w."""
    d = np.asarray(w, float)[:2] - pose.t[:2]
    dist = float(np.linalg.norm(d))
    return dist, (math.degrees(wrap_pi(math.atan2(d[1], d[0]) - pose.yaw)) if dist > 1e-6 else 0.0)


def side_words(rel_deg: float) -> str:
    a = abs(rel_deg)
    if a < 4:
        return "straight ahead"
    if a > 176:
        return "straight behind"
    return f"{a:.0f}° to the {'left' if rel_deg > 0 else 'right'}" + (" (behind the drone)" if a > 90 else "")


def _turn_text(deg: float) -> str:
    if abs(abs(deg) - 180) < 0.5:
        return "Turn around (180°)"
    return f"Turn {'left' if deg > 0 else 'right'} {abs(deg):.0f}°"


def route_commands(start_xyz, start_yaw: float, waypoints, alt: float, fcfg, face_xy=None, face_label="target",
                   end_text="Hold position", min_turn_deg=3.0, short_leg_m=0.5) -> list[dict]:
    """A planned path as the commands the drone would fly, in order: climb/descend to the flight altitude, then for
    each leg turn to face it and fly forward (yaw-first: the forward camera sees where the drone flies; legs shorter
    than short_leg_m are flown without turning), then turn to face the target, then
    hold. Each step carries the GUIDED setpoint at its end (local ENU, the frame of MAVROS' local position and of
    the gate: x east, y north, z up, yaw from east, counter-clockwise; the live link turns it into a velocity toward
    it when MAVROS takes velocities), the motion relative to the drone, and a time estimate at
    the configured speeds. The stack streams these as rate-limited setpoints at flight.setpoint_hz."""
    steps: list[dict] = []
    x, y, z = (float(v) for v in start_xyz)
    yaw = float(start_yaw)
    speed = max(float(fcfg.max_speed_m_s), 1e-3)
    yaw_rate = math.radians(max(float(fcfg.max_yaw_rate_deg_s), 1e-3))

    def add(kind, text, dur, **rel):
        steps.append({"n": len(steps) + 1, "kind": kind, "text": text, "dur_s": round(float(dur), 1),
                      "setpoint": {"x": round(x, 2), "y": round(y, 2), "z": round(z, 2),
                                   "yaw_deg": round(math.degrees(wrap_pi(yaw)), 1)},
                      "rel": {k: round(float(v), 2) for k, v in rel.items()}})
    dz = float(alt) - z
    if abs(dz) >= 0.15:
        on_ground = z < 0.3
        z = float(alt)
        text = (f"Take off to {alt:.1f} m" if on_ground and dz > 0 else
                f"{'Climb' if dz > 0 else 'Descend'} {abs(dz):.1f} m to {alt:.1f} m")
        add("climb" if dz > 0 else "descend", text, abs(dz) / (V_UP if dz > 0 else V_DOWN), up_m=dz)
    for b in np.asarray(waypoints, float)[1:]:
        d = b - np.array([x, y])
        L = float(np.linalg.norm(d))
        if L < 0.05:
            continue
        hdg = math.atan2(d[1], d[0])
        if L < short_leg_m:
            c, s = math.cos(yaw), math.sin(yaw)
            fwd, left = c * d[0] + s * d[1], -s * d[0] + c * d[1]
            x, y = float(b[0]), float(b[1])
            parts = [p for p in ((f"{_m(fwd)} m {'forward' if fwd >= 0 else 'back'}" if abs(fwd) >= 0.05 else ""),
                                 (f"{_m(left)} m {'left' if left >= 0 else 'right'}" if abs(left) >= 0.05 else ""))
                     if p]
            add("move", "Move " + ", ".join(parts), L / speed, forward_m=fwd, left_m=left)
            continue
        turn = wrap_pi(hdg - yaw)
        yaw = hdg
        if abs(math.degrees(turn)) >= min_turn_deg:
            add("turn", _turn_text(math.degrees(turn)), abs(turn) / yaw_rate, turn_deg=math.degrees(turn))
        x, y = float(b[0]), float(b[1])
        add("forward", f"Fly forward {_m(L)} m", L / speed, forward_m=L)
    if face_xy is not None:
        f = np.asarray(face_xy, float)[:2] - np.array([x, y])
        if np.linalg.norm(f) > 0.3:
            hdg = math.atan2(f[1], f[0])
            turn = wrap_pi(hdg - yaw)
            yaw = hdg
            if abs(math.degrees(turn)) >= min_turn_deg:
                add("turn", f"{_turn_text(math.degrees(turn))} to face the {face_label}", abs(turn) / yaw_rate,
                    turn_deg=math.degrees(turn))
    add("hold", end_text, 0.0)
    return steps


def route_stats(cm, waypoints, home_xy, fence_r: float) -> dict:
    """Length, the closest the route passes to a mapped obstacle, how much of it the camera has not seen, and
    whether it leaves the geofence."""
    wp = np.asarray(waypoints, float)
    snap = cm.snap
    length, unseen, min_clear = 0.0, 0.0, math.inf
    for a, b in zip(wp[:-1], wp[1:]):
        L = float(np.linalg.norm(b - a))
        if L < 1e-6:
            continue
        length += L
        min_clear = min(min_clear, segment_clearance(cm, a, b))
        n = max(2, int(L / (snap.resolution / 2)) + 1)
        ij = snap.world_to_cell(a + (b - a) * np.linspace(0, 1, n)[:, None])
        inside = (ij >= 0).all(1) & (ij[:, 0] < cm.unknown.shape[0]) & (ij[:, 1] < cm.unknown.shape[1])
        unk = np.ones(n, bool)
        unk[inside] = cm.unknown[ij[inside, 0], ij[inside, 1]].astype(bool)
        unseen += L * float(unk.mean())
    far = float(np.max(np.linalg.norm(wp - np.asarray(home_xy, float)[:2], axis=1))) if len(wp) else 0.0
    return {"length_m": round(length, 2), "min_clearance_m": None if not math.isfinite(min_clear) else round(min_clear, 2),
            "unseen_m": round(unseen, 1), "outside_fence": bool(far > fence_r), "max_from_home_m": round(far, 1)}


def corridor_ahead(cm, p_xy, yaw: float, need_m: float, max_m: float = 8.0, step: float = 0.1) -> dict:
    """Along the drone's heading: how far its centre can go before coming within need_m of a mapped obstacle
    (the planner's keep-out), and where the space the camera has seen ends on that line."""
    p = np.asarray(p_xy, float)[:2]
    h = np.array([math.cos(yaw), math.sin(yaw)])
    snap = cm.snap
    start = segment_clearance(cm, p, p)
    free, unseen_from, edge = max_m, None, False
    for s in np.arange(step, max_m + 1e-9, step):
        ij = snap.world_to_cell(p + s * h)
        if not snap.inside(ij):
            free, edge = float(s), True
            break
        if unseen_from is None and not snap.known[ij[0], ij[1]]:
            unseen_from = float(s)
        if s >= 0.3 and cm.dist_m[ij[0], ij[1]] < need_m:
            free = float(s)
            break
    else:
        free = max_m
    return {"free_m": round(free - (0.0 if free >= max_m or edge else step), 1), "max_m": max_m, "map_edge": edge,
            "unseen_from_m": None if unseen_from is None else round(unseen_from, 1),
            "start_clearance_m": None if not math.isfinite(start) else round(float(start), 2), "need_m": round(need_m, 2)}


ANALYSIS_TOKENS = 140          # three or four sentences; measured on the lab camera: 50-85 tokens, about 3.5 s


def analysis_prompt(phrase: str, side: str | None = None) -> str:
    """Molmo2's description of the target and its surroundings, shown above the commands. It sees only the image:
    routes, and the reason there is none, come from the map (no_route_explanation)."""
    near = f" near the {side} of the image" if side else ""
    return (f"Describe the {phrase}{near} and what is around it: where it is in the room and which objects stand between "
            "the camera and it. Answer in three or four short sentences.")


def whole_sentences(text: str) -> str:
    """An answer that hit max_tokens, cut back to its last complete sentence."""
    t = text.strip()
    cut = max(t.rfind(c) for c in ".!?")
    return t[:cut + 1] if cut > 0 else t


def no_route_explanation(cm, start_xy, alt: float, pcfg, target_xy=None, standoff=None, max_extra=1.5,
                         bench_lidar=False) -> str:
    """Why the map has no way there, in words and numbers: the same rules just applied (the hover rings of
    planner.approach_goal, including its farther fallback, and the free region connected to the drone:
    planner.reachable_mask)."""
    snap = cm.snap
    need = pcfg.robot_radius_m + pcfg.safety_margin_m
    lo, hi = snap.band
    out = [f"At {alt:.1f} m the map counts anything from {lo:.1f} to {hi:.1f} m high as an obstacle, and the drone's "
           f"centre must stay {need:.2f} m from each one."]
    lethal = cm.lethal.astype(bool)
    start = np.asarray(start_xy, float)
    reach = reachable_mask(cm, start, pcfg.escape_radius_m)
    if target_xy is not None and standoff is not None:                # the rings of planner.approach_goal
        t = np.asarray(target_xy, float)
        base = math.atan2(*(start - t)[::-1])
        angles = base + np.radians(np.arange(36) * 10.0)
        total = free = reached = farther = 0
        far = standoff + max_extra + FALLBACK_EXTRA_M
        useful = max(standoff + max_extra, fallback_limit(t, start))   # farther rings must gain on the drone
        for extra in np.arange(0.0, far - standoff + 1e-9, snap.resolution * 2):
            ij = snap.world_to_cell(t + (standoff + extra) * np.column_stack([np.cos(angles), np.sin(angles)]))
            inside = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < lethal.shape[0]) & (ij[:, 1] < lethal.shape[1])
            total += len(ij)
            ok = ~lethal[ij[inside, 0], ij[inside, 1]]
            free += int(np.count_nonzero(ok))
            if reach is not None:
                n = int(np.count_nonzero(ok & reach[ij[inside, 0], ij[inside, 1]]))
                if standoff + extra <= useful + 1e-9:
                    reached += n
                else:
                    farther += n
        span = f"{standoff:.1f}-{far:.1f} m from it"
        if free == 0:
            out.append(f"All {total} hover spots checked {span} are inside those keep-out zones.")
        elif reached == 0 and farther:
            out.append(f"{free} of the {total} hover spots checked {span} are free, but the ones the drone can reach are "
                       "no closer to it than the drone is now.")
        elif reached == 0:
            out.append(f"{free} of the {total} hover spots checked {span} are free, but keep-out zones cut every one of "
                       "them off from the drone.")
        else:
            out.append(f"{reached} of the {total} hover spots checked {span} are free and connected to the drone.")
    ij0 = snap.world_to_cell(start)
    if snap.inside(ij0):
        i, j = int(ij0[0]), int(ij0[1])
        if lethal[i, j]:
            out.append(f"The drone itself is {float(cm.dist_m[i, j]):.2f} m from a mapped obstacle, inside its keep-out "
                       f"zone, and may only cross {pcfg.escape_radius_m:.1f} m of keep-out to get out.")
        area = np.count_nonzero(reach & ~lethal & snap.known) * snap.resolution ** 2 if reach is not None else 0.0
        out.append(f"From there it can reach {area:.1f} m² of free space it has seen.")
        if lethal[i, j] and bench_lidar:
            out.append("On the bench this is usually the surface the parked drone stands on: the LiDAR sees it, the "
                       "camera does not, and it is not under the drone in flight.")
    return " ".join(out)


def _xy(v):
    return None if v is None else [round(float(c), 3) for c in np.asarray(v, float)[:2]]


def _xyz(v):
    return None if v is None else [round(float(c), 3) for c in np.asarray(v, float)[:3]]


# ============================================================================================== the asker
class Asker:
    """Operator questions for the console: parse, run the Molmo2 calls as one worker request (priority over the
    mission's next request), turn the result into a grounded answer, keep and log it."""
    KEEP = 20                 # answers kept for the console
    KEEP_FRAMES = 12          # of which with their camera frame (for 'What Molmo2 saw')
    FRESH_S = 120.0           # a proposed route is drawn on the camera view and the map this long
    SEED_MAX_AGE_S = 120.0    # 'Fly this route' seeds the mission with the answer's sighting up to this age

    def __init__(self, stack):
        self.s = stack
        self.cfg = stack.cfg
        self._lock = threading.Lock()
        self._next = 1
        self.records: OrderedDict = OrderedDict()      # id -> answer (JSON-friendly)
        self._frames: OrderedDict = OrderedDict()      # id -> (RGB frame, pose at capture)
        self._sightings: dict = {}                     # id -> Sighting (mission seed)
        self._intents: dict = {}
        self._targets: dict = {}                       # id -> world xy a goto_point mission would fly to
        self.log = durable.JsonlLog(stack.run_dir / "asks.jsonl", fsync_s=0.0)

    # ------------------------------------------------------------------ API
    def submit(self, question: str, standoff_m=None, altitude_m=None) -> dict:
        q = " ".join(str(question).split())[:500]
        it = parse(q)
        prev = None
        if it.kind in ("ask", "extract", "clarify"):          # 'how do I get there?' after a question about a target
            last = self._last_target()
            fu = resolve_followup(q, last["phrase"] if last else None)
            if fu is not None:
                it, prev = fu, last
        f, gf, pc = self.cfg.flight, self.cfg.geofence, self.cfg.planner
        alt = f.altitude_m if altitude_m is None else float(altitude_m)
        standoff = f.standoff_m if standoff_m is None else float(standoff_m)
        if not (math.isfinite(alt) and gf.min_alt_m <= alt <= gf.max_alt_m):
            raise ValueError(f"altitude must be within the geofence's {gf.min_alt_m:g}-{gf.max_alt_m:g} m")
        if not (math.isfinite(standoff) and standoff >= pc.robot_radius_m + pc.safety_margin_m + 0.2 and standoff <= 20):
            raise ValueError(f"stand-off must be {pc.robot_radius_m + pc.safety_margin_m + 0.2:.1f}-20 m "
                             "(the hover point must lie outside the target's keep-out zone)")
        rec = self._work(self._new(q, it, alt, standoff)["id"])
        if it.note and it.kind != "clarify":
            rec["notes"].append(it.note)
        try:
            if it.kind in ("move", "home"):
                self._answer_route_only(rec, it)
            elif it.kind == "clarify":
                self._finish_clarify(rec, it.note)
            elif prev is not None and self._answer_from_previous(rec, it, prev["id"]):
                pass
            elif self.s.vlm is None:
                if it.kind == "clear":
                    self._finish_clear(rec, None, None)
                else:
                    self._fail(rec, "molmo_off", "Molmo2 is off in this run (--no-vlm). Moves ('fly 2 m forward', "
                                                 "'turn left 90') and the map check ('is the path ahead clear?') still work.")
            else:
                frame = self.s.source.latest()
                if frame is None:
                    self._fail(rec, "error", "No camera frame yet.")
                else:
                    pose, gap = self.s._pose_for(frame)
                    with self._lock:
                        self._frames[rec["id"]] = (frame.color, pose)
                        while len(self._frames) > self.KEEP_FRAMES:
                            self._frames.popitem(last=False)
                    rec["frame"] = {"seq": frame.seq, "stamp": round(frame.stamp, 3), "has_pose": pose is not None}
                    rec["headline"] = "Molmo2 is looking…"
                    self._commit(rec)                       # visible before the worker can answer it
                    req = VlmRequest("call", q, frame, pose, gap if pose is not None else 0.0, tag="console",
                                     fn=lambda w, r, it=it, rec_id=rec["id"]: self._pipeline(rec_id, it, w, r),
                                     ask_id=rec["id"])
                    ok = self.s.vlm.submit(req, priority=True)
                    with self._lock:
                        for i, r in list(self.records.items()):   # a newer question replaces one still waiting
                            if i != rec["id"] and r["status"] == "queued":
                                self.records[i] = {**r, "status": "superseded", "done_t": round(time.time(), 2),
                                                   "headline": "Replaced by a newer question before Molmo2 got to it."}
                        cur = self.records.get(rec["id"])
                        if ok is not True and cur is not None and cur["status"] == "pending":
                            self.records[rec["id"]] = {**cur, "status": "queued",
                                                       "headline": "Waiting for Molmo2 to finish the mission's request…"}
                    return self.public(rec["id"])
        except Exception as exc:
            traceback.print_exc()
            self._fail(rec, "error", f"{type(exc).__name__}: {exc}")
        self._commit(rec)
        return self.public(rec["id"])

    def on_result(self, req, res) -> dict | None:
        """VLM worker callback for a console question (worker thread)."""
        with self._lock:
            it = self._intents.get(req.ask_id)
        rec = self._work(req.ask_id)
        if rec is None or it is None:
            return None
        try:
            if isinstance(res, dict) and res.get("reparsed") is not None:
                it = res["reparsed"]
                with self._lock:
                    self._intents[req.ask_id] = it
                rec.update(intent=it.kind, target=it.target or None, phrase=it.phrase or None)
                rec["notes"].append(f"The rules did not read this as a command; Molmo2 (text only) read it as "
                                    f"“{res.get('reading')}”.")
                if it.note and it.kind != "clarify":
                    rec["notes"].append(it.note)
            if not isinstance(res, dict) or not res.get("ok", True):
                err = res.get("error") if isinstance(res, dict) else str(res)
                self._fail(rec, "error", f"Molmo2 request failed: {err}")
            else:
                rec["molmo"] = res.get("molmo", [])
                rec["model_ms"] = round(sum(m.get("ms") or 0 for m in rec["molmo"]))
                if it.kind == "extract" and res.get("extract_failed"):
                    ext = [m for m in rec["molmo"] if m["prompt"].startswith("An operator asked a drone")]
                    said = " ".join((ext[-1]["output"] if ext else "").split())
                    said = said if len(said) <= 40 else said[:38].rstrip() + "…"
                    self._finish_clarify(rec, "Which object should the drone go to? Name it, e.g. 'How do I get to the "
                                              "chair?'" + (f" (Molmo2 suggested “{said}”, which the question does not "
                                                           "name, so it was not used.)" if said else ""))
                elif it.kind in ("move", "home"):
                    rec["molmo"] = res.get("molmo", [])
                    self._answer_route_only(rec, it)
                elif it.kind == "clarify":
                    self._finish_clarify(rec, it.note)
                elif it.kind in ("goto", "locate", "extract"):
                    self._finish_target(rec, it, req, res)
                elif it.kind == "clear":
                    self._finish_clear(rec, res.get("answer"), req)
                else:
                    self._finish_ask(rec, req, res)
        except Exception as exc:
            traceback.print_exc()
            self._fail(rec, "error", f"{type(exc).__name__}: {exc}")
        self._commit(rec)
        return self.public(rec["id"])

    def public(self, ask_id) -> dict | None:
        with self._lock:
            r = self.records.get(ask_id)
            return None if r is None else dict(r)

    def info(self) -> dict:
        with self._lock:
            recs = list(self.records.values())
        hist = [{k: r.get(k) for k in ("id", "t", "question", "intent", "status", "headline")} for r in recs[:-1]]
        return {"last": dict(recs[-1]) if recs else None, "history": hist[::-1], "n": len(recs)}

    def seed_for(self, ask_id) -> Sighting | None:
        with self._lock:
            s = self._sightings.get(ask_id)
            r = self.records.get(ask_id)
        if s is None or r is None or time.time() - r["t"] > self.SEED_MAX_AGE_S:
            return None
        return s

    def point_for(self, ask_id):
        with self._lock:
            return self._targets.get(ask_id)

    def view(self, ask_id):
        """(RGB frame, pose at capture, answer) for 'What Molmo2 saw', or None once the frame is no longer kept."""
        with self._lock:
            fr, rec = self._frames.get(ask_id), self.records.get(ask_id)
        return None if fr is None or rec is None else (fr[0], fr[1], dict(rec))

    def route_overlay(self) -> dict | None:
        """The newest proposed route, for the live camera view and the map: only while fresh, no mission flies, and
        no mission has started since the answer (a flown proposal is not drawn again)."""
        m = self.s.mission
        if m is not None and m.state not in TERMINAL:
            return None
        since = getattr(m, "t_start", 0.0) if m is not None else 0.0
        with self._lock:
            for r in reversed(self.records.values()):
                if r.get("plan") and r["plan"].get("waypoints") and r.get("done_t"):
                    if time.time() - r["done_t"] > self.FRESH_S or r["done_t"] < since:
                        return None
                    return {"id": r["id"], "plan": r["plan"], "target_w": r.get("target_w")}
                if r["status"] in ("pending", "queued"):
                    continue
                if r.get("done_t"):
                    return None          # the newest answer has no route: show none rather than an older one
        return None

    # ------------------------------------------------------------------ bookkeeping
    def _last_target(self, max_age_s: float = 600.0) -> dict | None:
        """The newest answered question about a target (for follow-ups like 'how far is it?')."""
        with self._lock:
            for r in reversed(self.records.values()):
                if r.get("phrase") and r["intent"] in ("goto", "locate", "extract") and r.get("done_t") \
                        and time.time() - r["done_t"] < max_age_s:
                    return dict(r)
        return None

    def _last_phrase(self, max_age_s: float = 600.0) -> str | None:
        r = self._last_target(max_age_s)
        return r["phrase"] if r else None

    def _answer_from_previous(self, rec, it, prev_id) -> bool:
        """A follow-up ('how do I get there?') about the target of answer prev_id, answered from that answer's checked
        sighting instead of asking Molmo2 again: pointing again may pick another instance (2026-11-12: 'where is the
        orange box?' then 'how do I get there?' routed to a different orange object). False if that answer has no
        trusted sighting or is older than SEED_MAX_AGE_S: then Molmo2 is asked again."""
        with self._lock:
            s, prev, fr = self._sightings.get(prev_id), self.records.get(prev_id), self._frames.get(prev_id)
        if s is None or prev is None or time.time() - prev["t"] > self.SEED_MAX_AGE_S:
            return False
        if fr is not None:
            with self._lock:
                self._frames[rec["id"]] = fr
                while len(self._frames) > self.KEEP_FRAMES:
                    self._frames.popitem(last=False)
        rec["frame"] = prev.get("frame")
        rec["notes"].append(f"Its 3D point is the one from answer #{prev_id} ({time.time() - prev['t']:.0f} s ago): Molmo2 "
                            f"was not asked again, so this is the same {prev['phrase']}.")
        rec["molmo"] = []
        rec["model_ms"] = 0
        self._finish_target(rec, it, None, {"sighting": s, "phrase": prev["phrase"], "verify": prev.get("verify"),
                                            "analysis": prev.get("analysis")})
        return True

    def _new(self, q, it, alt, standoff) -> dict:
        with self._lock:
            i = self._next
            self._next += 1
            rec = {"id": i, "t": round(time.time(), 2), "question": q, "intent": it.kind, "status": "pending",
                   "headline": "", "analysis": None, "why": None, "facts": [], "notes": [], "answer": None,
                   "target": it.target or None,
                   "phrase": it.phrase or None, "points": [], "plan": None, "steps": [], "mission": None,
                   "molmo": [], "model_ms": None, "done_t": None, "altitude_m": alt, "standoff_m": standoff,
                   "route_title": None,
                   "speeds": {"max_speed_m_s": self.cfg.flight.max_speed_m_s,
                              "max_yaw_rate_deg_s": self.cfg.flight.max_yaw_rate_deg_s,
                              "setpoint_hz": self.cfg.flight.setpoint_hz}}
            self.records[i] = rec
            self._intents[i] = it
            while len(self.records) > self.KEEP:
                old, _ = self.records.popitem(last=False)
                self._intents.pop(old, None)
                self._sightings.pop(old, None)
                self._targets.pop(old, None)
            return rec

    def _work(self, ask_id) -> dict | None:
        """A private copy of an answer to fill in (other threads keep reading the stored one until _commit)."""
        with self._lock:
            r = self.records.get(ask_id)
            return None if r is None else {k: (list(v) if isinstance(v, list) else v) for k, v in r.items()}

    def _commit(self, rec):
        with self._lock:
            if rec["id"] in self.records:
                self.records[rec["id"]] = rec

    def _done(self, rec, status):
        rec["status"] = status
        rec["done_t"] = round(time.time(), 2)
        try:
            self.log.write(rec)
        except Exception:
            pass

    def _fail(self, rec, status, msg):
        rec["headline"] = msg
        self._done(rec, status)

    def _finish_clarify(self, rec, msg):
        rec["headline"] = msg
        self._done(rec, "clarify")

    # ------------------------------------------------------------------ Molmo2 calls (worker thread)
    def _pipeline(self, rec_id, it: Intent, worker, req) -> dict:
        be, f = worker.backend, req.frame
        out = {"kind": "call", "ok": True, "molmo": [], "tag": "console", "seq": f.seq, "ask_id": rec_id}

        def ask(prompt, max_tokens):
            t0 = time.perf_counter()
            r = be.ask(f.color, prompt, max_tokens=max_tokens)
            ms = (r.get("timing") or {}).get("model_ms") or (time.perf_counter() - t0) * 1000
            out["molmo"].append({"prompt": prompt, "output": r.get("text", ""), "ms": round(float(ms))})
            return r
        if it.kind in ("ask", "extract") and not is_attribute_question(it.question):
            rd = read_with_model(be, it.question)
            if rd is not None:
                out["molmo"].append({"prompt": "(text only, no image) Read the operator's message as a drone command: "
                                               "one line, e.g. 'goto: <object>', 'move: left 2 m', 'clear:', 'ask:'.",
                                     "output": rd["raw"], "ms": rd["ms"]})
                new = intent_from_reading(it.question, rd["raw"])
                if new is not None and not (it.kind == "extract" and new.kind == "ask"):
                    out["reparsed"], out["reading"] = new, rd["raw"]
                    it = new
                    if it.kind in ("move", "home", "clarify"):       # answered from the map (or a question back)
                        return out
        phrase, kind = it.phrase, it.kind
        if kind == "extract":
            r = ask(extraction_prompt(it.question), 12)
            got = accept_extraction(r.get("text", ""), it.question)
            if not got:
                out["extract_failed"] = True
                return out
            got = with_qualifier(got, it.question)
            out["extracted"] = got
            phrase = pointing_phrase(got)
        if kind in ("goto", "locate", "extract"):
            s = worker.locate(f, req.pose, phrase, self.cfg.vlm.acquire_max_crops, None, req.pose_gap_s)
            out["molmo"].append({"prompt": f"Point to the {phrase}.", "output": s.text, "ms": round(s.model_ms)})
            out["sighting"], out["phrase"] = s, phrase
            if s.points_px and self.cfg.vlm.yes_no_check and not is_place(phrase):
                r = ask(yes_no_question(phrase), 3)
                out["verify"] = short_yes_no(r.get("text") or "")
            if s.points_px and (out.get("verify") is None or out["verify"].lower().lstrip(" \"'").startswith("yes")):
                i = s.chosen if s.chosen is not None else (s.far_idx if s.far_idx is not None else 0)
                u, w = s.points_px[i][0], f.color.shape[1]
                side = "left" if u < 0.4 * w else ("right" if u > 0.6 * w else "middle")
                try:
                    r = ask(analysis_prompt(phrase, side), ANALYSIS_TOKENS)
                    text = strip_point_markup(trim_repetition(r.get("text", "")))
                    cut = ((r.get("timing") or {}).get("n_new_tokens") or 0) >= ANALYSIS_TOKENS
                    out["analysis"] = whole_sentences(text) if cut else text
                except Exception:                  # the description is extra: its failure must not cost the route
                    out["analysis"] = None
        elif kind == "clear":
            r = ask(CLEAR_PROMPT, 60)
            out["answer"] = strip_point_markup(trim_repetition(r.get("text", "")))
        else:
            subj = presupposed_subject(it.question)
            if subj:
                r = ask(yes_no_question(pointing_phrase(subj)), 3)
                out["verify"], out["subject"] = short_yes_no(r.get("text") or ""), subj
                if not out["verify"].lower().startswith("yes"):
                    return out
            prompt, mt = ask_prompt(it.question)
            r = ask(prompt, mt)
            out["answer"] = strip_point_markup(trim_repetition(r.get("text", "")))
            out["points_px"] = [(float(p["x"]), float(p["y"])) for p in (r.get("points") or [])]
            out["truncated"] = ((r.get("timing") or {}).get("n_new_tokens") or 0) >= mt
        return out

    # ------------------------------------------------------------------ answers
    def _point_rows(self, pts, depths, world, pose_now, chosen=None, far=None) -> list[dict]:
        rows = []
        gz = self.cfg.map.ground_z_m
        for i, (u, v) in enumerate(pts):
            w = world[i] if i < len(world) else None
            d = depths[i] if i < len(depths) else None
            e = {"n": i + 1, "u": round(float(u), 1), "v": round(float(v), 1),
                 "depth_m": None if d is None else round(float(d), 2), "world": _xyz(w),
                 "chosen": i == chosen or i == far, "bearing_only": i == far}
            if w is not None and pose_now is not None:
                dist, rel = rel_to(pose_now, w)
                e.update(distance_m=round(dist, 2), rel_deg=round(rel, 1), height_m=round(float(w[2]) - gz, 2))
            rows.append(e)
        return rows

    def _costmap(self, alt):
        """The planner's costmap at altitude alt, as missions plan (the stack's flight_snapshot: on the ground, the
        surface the drone stands on is left out)."""
        return build_costmap(self.s.flight_snapshot(alt), self.cfg.planner)

    def _route(self, rec, cm, pose, goal_xy, face_xy, face_label, end_text, alt):
        """The way from the drone to goal_xy, from the map alone (there is no route planner in this stack: a mission
        flies it with SUPER, in Track Fly). Fills rec plan/steps/notes; returns True when the goal lies in the free
        region connected to the drone. When the straight line keeps clear, the commands fly it exactly; when it
        passes an obstacle, the commands stop after facing the goal and say that SUPER plans the way round."""
        t0 = time.perf_counter()
        p = pose.t[:2].astype(float)
        goal = np.asarray(goal_xy, float)
        reach = reachable_mask(cm, p, self.cfg.planner.escape_radius_m)
        gij = cm.snap.world_to_cell(goal)
        if reach is None or not cm.snap.inside(gij) or not reach[gij[0], gij[1]]:
            rec["plan"] = {"ok": False, "reason": "no free space in the map connects that point to the drone",
                           "goal_xy": _xy(goal_xy)}
            return False
        need = self.cfg.planner.robot_radius_m + self.cfg.planner.safety_margin_m
        clear = segment_clearance(cm, p, goal)
        straight = clear >= need - 1e-6 or clear >= segment_clearance(cm, p, p) - 1e-6
        waypoints = np.array([p, goal])
        st = route_stats(cm, waypoints, self.s.safety.home_xy, self.cfg.geofence.radius_m)
        if straight:
            steps = route_commands(pose.t, pose.yaw, waypoints, alt, self.cfg.flight, face_xy=face_xy,
                                   face_label=face_label, end_text=end_text)
        else:
            steps = route_commands(pose.t, pose.yaw, [p], alt, self.cfg.flight, face_xy=goal, face_label="goal",
                                   end_text=f"SUPER plans the way round (the straight line passes {clear:.2f} m from an "
                                            f"obstacle), then: {end_text}")
            rec["notes"].append(f"The straight line passes {clear:.2f} m from a mapped obstacle ({need:.2f} m must stay "
                                "clear), but free space connects the goal to the drone: a mission flies it with SUPER, "
                                "which plans the way round in 3-D. Its route is not known before it flies.")
        wp_steps, k = [None], 0
        fwd = [s["n"] for s in steps if s["kind"] in ("forward", "move")]
        for a, b in zip(waypoints[:-1], waypoints[1:]):
            if np.linalg.norm(b - a) >= 0.05 and k < len(fwd):
                wp_steps.append(fwd[k])
                k += 1
            else:
                wp_steps.append(None)
        eta = sum(s["dur_s"] for s in steps)
        rec["plan"] = {"ok": True, "reason": "ok" if straight else "straight line blocked: SUPER plans the way round",
                       "straight": bool(straight), "waypoints": [_xy(w) for w in waypoints], "wp_steps": wp_steps,
                       "alt": round(float(alt), 2), "goal_xy": _xy(goal_xy),
                       "plan_ms": round((time.perf_counter() - t0) * 1000, 1), "eta_s": round(eta), **st}
        rec["steps"] = steps
        start_clear = segment_clearance(cm, p, p)
        if start_clear < need - 1e-6:
            rec["notes"].append(f"The drone starts {start_clear:.2f} m from a mapped obstacle (closer than the "
                                f"{need:.2f} m keep-out): the route first moves away from it.")
        unseen = st["unseen_m"] >= max(1.0, 0.5 * st["length_m"])
        rec["plan"]["mostly_unseen"] = unseen
        if unseen:
            rec["notes"].append(f"The camera has seen no free way there: {st['unseen_m']:.1f} of the {st['length_m']:.1f} m "
                                "pass where it has not looked (outside its view or behind objects). A mission turns to "
                                "look first and re-plans: the route may change, or turn out to be blocked.")
        elif st["unseen_m"] >= 0.3:
            rec["notes"].append(f"{st['unseen_m']:.1f} m of the route crosses space the camera has not seen yet; a "
                                "mission re-plans as the drone turns toward it.")
        gi = cm.snap.world_to_cell(np.asarray(goal_xy, float))
        if cm.snap.inside(gi) and not cm.snap.known[gi[0], gi[1]]:
            rec["notes"].append(f"The {'hover' if face_xy is not None else 'end'} point itself is in space the camera has "
                                "not seen.")
        if st["outside_fence"]:
            rec["notes"].append(f"The route leaves the {self.cfg.geofence.radius_m:g} m geofence around home: the safety "
                                "filter would stop the drone at the fence.")
        return True

    def _why(self, cm, pose, alt, target_xy=None, standoff=None) -> str:
        return no_route_explanation(cm, pose.t[:2].astype(float), alt, self.cfg.planner, target_xy, standoff,
                                    bench_lidar=self.s.link.kind == "none" and self.s.lidar is not None)

    def _no_route_steps(self, rec, pose, alt, face_xy, label, why):
        """No route: what the drone can still do (climb, face the target), and why it stops there."""
        rec["steps"] = route_commands(pose.t, pose.yaw, [pose.t[:2]], alt, self.cfg.flight, face_xy=face_xy,
                                      face_label=label, end_text=f"Hold: {why}")

    def _finish_target(self, rec, it, req, res):
        s: Sighting = res["sighting"]
        phrase = res.get("phrase") or it.phrase
        if res.get("extracted"):
            rec["target"] = res["extracted"]
            rec["notes"].append(f"Destination read by Molmo2 from the question: “{res['extracted']}”.")
        rec["phrase"] = phrase
        rec["analysis"] = res.get("analysis")
        place = is_place(phrase)
        label = phrase
        pose_now = self.s.link.latest_pose()
        rec["points"] = self._point_rows(s.points_px, s.depths, s.world, pose_now, s.chosen, s.far_idx)
        verify = res.get("verify")
        rec["verify"] = verify
        alt, standoff = rec["altitude_m"], rec["standoff_m"]
        search_spec = {"type": "goto_object", "target": phrase, "standoff_m": standoff, "altitude_m": alt}
        head = head_phrase(phrase)
        simpler = (f" If the description is the problem, try the simpler name: '{head}'."
                   if head and head != phrase and not place else "")
        if not s.points_px and s.reason.startswith("no drone pose"):
            rec["headline"] = "The drone's pose has not arrived yet: no position or route can be computed."
            return self._done(rec, "no_pose")
        if not s.points_px:
            rec["headline"] = f"Molmo2 does not see the {label} from here."
            if simpler:
                rec["notes"].append(simpler.strip())
            step = self.cfg.mission.search_yaw_step_deg
            rec["steps"] = [{"n": 1, "kind": "search", "dur_s": None, "setpoint": None, "rel": {},
                             "text": f"Search: turn left {step:.0f}° and look again, up to "
                                     f"{int(math.ceil(360 / step)) - 1} times (a full turn)"}]
            rec["route_title"] = "What a mission would do"
            rec["mission"] = {**search_spec, "label": "Search for it (start mission)"}
            return self._done(rec, "not_found")
        if verify is not None and not verify.lower().lstrip(" \"'").startswith("yes"):
            rec["headline"] = (f"Not trusted: Molmo2 pointed at something, then answered “{verify}” to "
                               f"“{yes_no_question(label).split('?')[0]}?”. No route.")
            rec["notes"].append("Pointing sometimes marks an object that is not there; the yes/no check catches it (the "
                                "red circle shows what it marked)." + simpler)
            rec["mission"] = {**search_spec, "label": "Search for it (start mission)"}
            return self._done(rec, "rejected")
        checked = f"checked: “{verify}”" if verify else None
        if pose_now is None or s.camera_xyz is None:
            u = s.points_px[s.chosen if s.chosen is not None else 0][0]
            where = "left of" if u < 0.4 * self.s.cam.width else ("right of" if u > 0.6 * self.s.cam.width else "near")
            rec["headline"] = (f"Molmo2 sees the {label} {where} the image centre, but the drone's pose has not "
                               "arrived: no 3D position or route yet.")
            if checked:
                rec["facts"].append(checked)
            return self._done(rec, "no_pose")
        if len(s.points_px) > 1:
            k = (s.chosen if s.chosen is not None else s.far_idx) + 1
            rec["notes"].append(f"Molmo2 marked {len(s.points_px)} matches; this uses #{k} (yellow), the one nearest the "
                                f"image centre with depth. Name it more precisely to pick another (e.g. 'the {label} on "
                                "the left').")
        with self._lock:
            self._sightings[rec["id"]] = s
        if s.ok:
            return self._finish_target_3d(rec, it, s, pose_now, label, place, checked, alt, standoff)
        return self._finish_target_far(rec, it, s, pose_now, label, checked, alt, standoff)

    def _finish_target_3d(self, rec, it, s, pose, label, place, checked, alt, standoff):
        w = s.point_w
        rec["target_w"] = _xyz(w)
        dist, rel = rel_to(pose, w)
        h = float(w[2]) - self.cfg.map.ground_z_m
        where = f"{dist:.1f} m away, {side_words(rel)}, {h:.1f} m above the ground"
        locate = it.kind == "locate"
        rec["facts"] = [f"Molmo2 pointed at it ({s.depths[s.chosen]:.1f} m from the camera)"
                        + (f", {checked}" if checked else "")] + ([] if locate else [where])
        if self.s.map.n_integrated == 0:
            rec["headline"] = (f"The {label} is {where}." if locate else
                               f"Found the {label} {where}, but the depth map is still empty: no route yet.")
            self._no_route_steps(rec, pose, alt, w, label, "no map yet")
            return self._done(rec, "ok" if locate else "no_route")
        cm = self._costmap(alt)
        p = pose.t[:2].astype(float)
        anchor = np.asarray(w, float)[:2]
        edge = None
        sd = 0.0 if place else standoff
        if sd > 0:
            if s.extent_xy is not None and len(s.extent_xy):
                edge = s.extent_xy[int(np.argmin(np.linalg.norm(s.extent_xy - p, axis=1)))].astype(float)
            else:
                og = self.s.object_grid()
                edge = object_edge_point(og, anchor, p, max_extent=1.5) if og is not None else None
            if edge is not None and np.linalg.norm(edge - p) < np.linalg.norm(anchor - p):
                anchor = np.asarray(edge, float)
        ap, how = approach_goal(cm, self.cfg.planner, anchor, p, sd, max_extra=1.5)
        mission = ({"type": "goto_point", "point_xy": [0.0, 0.0], "altitude_m": alt, "from_ask": rec["id"],
                    "label": "Fly this route (start mission)"} if place else
                   {"type": "goto_object", "target": rec["phrase"], "standoff_m": standoff, "altitude_m": alt,
                    "from_ask": rec["id"], "label": "Fly this route (start mission)"})
        if ap is None:
            why = f"no hover point up to {sd + 1.5 + FALLBACK_EXTRA_M:.1f} m from it is free and reachable on the map"
            rec["headline"] = (f"The {label} is {where}." if locate else f"No route to the {label}: {why}.")
            rec["why"] = None if locate else self._why(cm, pose, alt, anchor, sd)
            self._no_route_steps(rec, pose, alt, w, label, why)
            rec["mission"] = mission
            return self._done(rec, "ok" if locate else "no_route")
        rec["approach_xy"] = _xy(ap)
        gap = float(np.linalg.norm(ap - anchor))
        if how == "farther":
            rec["notes"].append(f"No hover point {sd:.1f}-{sd + 1.5:.1f} m from the {label} can be reached (obstacles' "
                                f"keep-out zones close them off): the route ends at the nearest one that can, "
                                f"{gap:.1f} m from {'it' if place else 'its near edge'}.")
        end = (f"Hold over the {label}" if place and gap < 0.3 else
               f"Hold {gap:.1f} m from the {label}" if place else
               f"Hold {gap:.1f} m from the {label}'s near edge, facing it")
        if it.land:
            end += ", then land (the pilot lands: agentic_nav never lands the real drone)"
        ok = self._route(rec, cm, pose, ap, None if place else w, label, end, alt)
        with self._lock:
            self._targets[rec["id"]] = np.asarray(ap, float)
        rec["mission"] = mission
        if not ok:
            why = rec["plan"]["reason"]
            rec["headline"] = (f"The {label} is {where}." if locate else f"No route to the {label}: {why}.")
            rec["why"] = None if locate else self._why(cm, pose, alt, anchor, sd)
            self._no_route_steps(rec, pose, alt, w, label, why)
            return self._done(rec, "ok" if locate else "no_route")
        pl = rec["plan"]
        summary = f"{_m(pl['length_m'])} m, about {pl['eta_s']:.0f} s, {len(rec['steps'])} commands"
        unseen = bool(pl.get("mostly_unseen"))
        if locate:
            rec["headline"] = f"The {label} is {where}."
            rec["route_title"] = (f"Route there, a guess through space the camera has not seen: {summary}" if unseen else
                                  f"Route there: {summary}")
        elif unseen:
            rec["headline"] = (f"No way to the {label} through space the camera has seen. A guess through unseen space: "
                               f"{summary}.")
            rec["route_title"] = "Commands (a guess: a mission turns to look before each leg and re-plans)"
        else:
            rec["headline"] = f"Route to the {label}: {summary}."
            rec["route_title"] = "Commands"
        if pl.get("min_clearance_m") is not None:
            rec["facts"].append(f"keeps ≥ {pl['min_clearance_m']:.2f} m from mapped obstacles"
                                + ("" if place else f"; hovers {np.linalg.norm(ap - anchor):.1f} m from its near edge"))
        return self._done(rec, "unseen" if unseen and not locate else "ok")

    def _finish_target_far(self, rec, it, s, pose, label, checked, alt, standoff):
        b = s.bearing_w
        hdg = math.atan2(b[1], b[0])
        rel = math.degrees(wrap_pi(hdg - pose.yaw))
        gr = ground_range(s, self.cfg.map.ground_z_m)
        rng = self.cfg.vlm.max_target_range_m
        rec["bearing_deg"] = round(math.degrees(hdg), 1)
        rec["facts"] = [f"Molmo2 pointed at it {side_words(rel)}" + (f", {checked}" if checked else ""),
                        f"no depth on it within {rng:g} m" + (f"; it is at most {gr:.0f} m away (where that line of "
                                                               "sight meets the ground)" if gr is not None else "")]
        face = pose.t[:2] + 20.0 * np.array([math.cos(hdg), math.sin(hdg)])
        rec["mission"] = {"type": "goto_object", "target": rec["phrase"], "standoff_m": standoff, "altitude_m": alt,
                          "from_ask": rec["id"], "label": "Fly toward it (start mission)"}
        if not self.cfg.mission.far_targets:
            rec["headline"] = (f"Molmo2 sees the {label} {side_words(rel)}, but the depth camera has no depth on it, so "
                               "there is no 3D point to route to.")
            rec["notes"].append("Indoors this usually means the depth camera cannot see that surface (dark, shiny, or "
                                f"beyond {rng:g} m). Turn toward it and move closer, then ask again.")
            self._no_route_steps(rec, pose, alt, face, label, "turn toward it, then ask again from closer")
            rec["mission"] = None
            return self._done(rec, "no_depth")
        d = np.array([math.cos(hdg), math.sin(hdg)])
        cm = self._costmap(alt) if self.s.map.n_integrated else None
        hop, step, why = far_hop(self.cfg, standoff, self.s.safety.home_xy, pose.t[:2], d, gr, cm)
        rec["headline"] = f"The {label} is beyond depth range, {side_words(rel)}" + (
            f", at most {gr:.0f} m away." if gr is not None else ".")
        if hop is None:
            rec["notes"].append(f"No first step along the bearing: {why}.")
            self._no_route_steps(rec, pose, alt, face, label, f"no step possible ({why})")
            return self._done(rec, "no_route")
        rec["steps"] = route_commands(pose.t, pose.yaw, [pose.t[:2], hop], alt, self.cfg.flight, face_xy=face,
                                      face_label=label, end_text="Look again: Molmo2 re-checks the bearing; once the "
                                                                 "target has depth it becomes a 3D goal")
        rec["plan"] = {"ok": True, "reason": f"first step along the bearing ({why})", "waypoints": [_xy(pose.t), _xy(hop)],
                       "wp_steps": [None, next((x["n"] for x in rec["steps"] if x["kind"] == "forward"), None)],
                       "alt": round(float(alt), 2), "goal_xy": _xy(hop), "length_m": round(float(step), 2),
                       "eta_s": round(sum(x["dur_s"] or 0 for x in rec["steps"])), "unseen_m": 0.0,
                       "min_clearance_m": None, "outside_fence": False}
        rec["route_title"] = f"First step along the bearing ({step:.1f} m, limited by: {why})"
        with self._lock:
            self._targets[rec["id"]] = np.asarray(hop, float)
        return self._done(rec, "ok")

    def _finish_clear(self, rec, molmo_answer, req):
        pose = self.s.link.latest_pose()
        rec["answer"] = molmo_answer
        need = self.cfg.planner.robot_radius_m + self.cfg.planner.safety_margin_m
        if pose is None or not self.s.map.n_integrated:
            rec["headline"] = molmo_answer or "No drone pose or depth map yet."
            if molmo_answer:
                rec["notes"].append("No depth-map check: no pose or map yet.")
            return self._done(rec, "ok" if molmo_answer else "no_pose")
        z = self.s.flight_z(pose)
        cm = self._costmap(z)
        c = corridor_ahead(cm, pose.t[:2], pose.yaw, need, max_m=self.cfg.camera.max_depth_m)
        rec["corridor"] = c
        band = cm.snap.band
        if c["free_m"] >= c["max_m"] - 1e-6:
            head = f"Depth map: clear for at least {c['max_m']:.0f} m straight ahead"
        elif c["map_edge"]:
            head = f"Depth map: clear for {c['free_m']:.1f} m straight ahead, to the edge of the map"
        else:
            head = (f"Depth map: blocked; the drone can fly {c['free_m']:.1f} m straight ahead before coming within "
                    f"{need:.2f} m of an obstacle")
        where = ("at its height," if self.s.link.kind != "none" else f"at the flight altitude, {z:.1f} m:")
        rec["headline"] = head + f" ({where} {band[0]:.1f}-{band[1]:.1f} m)."
        if c["unseen_from_m"] is not None and c["unseen_from_m"] < c["free_m"]:
            rec["notes"].append(f"The camera has not seen the space beyond {c['unseen_from_m']:.1f} m ahead: unknown, "
                                "not known to be clear.")
        if c["start_clearance_m"] is not None and c["start_clearance_m"] < need:
            rec["notes"].append(f"The drone is already {c['start_clearance_m']:.2f} m from a mapped obstacle.")
        if molmo_answer:
            rec["facts"].append("Molmo2: " + molmo_answer)
        return self._done(rec, "ok")

    def _finish_ask(self, rec, req, res):
        subj = res.get("subject")
        if subj and not (res.get("verify") or "").lower().startswith("yes"):
            rec["verify"] = res.get("verify")
            rec["headline"] = (f"Molmo2 does not see {'an' if re.match(r'[aeiou]', subj) else 'a'} {subj} in this image, "
                               "so the question was not put to it.")
            rec["notes"].append(f"Asked first: “{yes_no_question(pointing_phrase(subj))}” → “{res.get('verify')}”. Asked "
                                "about something that is not there, Molmo2 describes it anyway; the check catches that.")
            return self._done(rec, "not_found")
        if subj:
            rec["facts"].append(f"checked first: there is {'an' if re.match(r'[aeiou]', subj) else 'a'} {subj} "
                                f"(“{res.get('verify')}”)")
        rec["answer"] = res.get("answer") or "(no answer)"
        rec["headline"] = rec["answer"]
        if res.get("truncated"):
            rec["notes"].append("The answer was cut at the token limit.")
        pts = res.get("points_px") or []
        if pts:
            pose_now = self.s.link.latest_pose()
            depths, world = [None] * len(pts), [None] * len(pts)
            if req.pose is not None and self.s.cam is not None:
                c = self.cfg.camera
                depths, world = lift_points(pts, req.frame.depth, self.s.cam, req.pose, c.min_depth_m, c.max_depth_m)
            rec["points"] = self._point_rows(pts, depths, world, pose_now)
            near = [p for p in rec["points"] if p.get("distance_m") is not None]
            if near:
                rec["facts"].append("Marked: " + "; ".join(
                    f"#{p['n']} {p['distance_m']:.1f} m, {side_words(p['rel_deg'])}" for p in near[:8])
                    + (" …" if len(near) > 8 else ""))
        return self._done(rec, "ok")

    def _answer_route_only(self, rec, it: Intent):
        """move / home: computed now from the map and the pose (no Molmo2)."""
        pose = self.s.link.latest_pose()
        if pose is None:
            return self._fail(rec, "no_pose", "No drone pose yet: cannot compute the move.")
        gf, alt = self.cfg.geofence, rec["altitude_m"]
        rec["facts"] = []
        if it.kind == "home":
            goal = np.asarray(self.s.safety.home_xy, float)
            dist, rel = rel_to(pose, np.r_[goal, 0.0])
            rec["facts"].append(f"home is {dist:.1f} m away, {side_words(rel)}")
            label, end = "home", "Hold over home (the pilot lands)"
        else:
            mv = it.move
            if abs(mv["turn_deg"]) > 0:
                yaw_t = wrap_pi(pose.yaw + math.radians(mv["turn_deg"]))
                rec["steps"] = [{"n": 1, "kind": "turn", "text": _turn_text(mv["turn_deg"]),
                                 "dur_s": round(abs(math.radians(mv["turn_deg"])) / math.radians(self.cfg.flight.max_yaw_rate_deg_s), 1),
                                 "setpoint": {"x": round(float(pose.t[0]), 2), "y": round(float(pose.t[1]), 2),
                                              "z": round(float(pose.t[2]), 2), "yaw_deg": round(math.degrees(yaw_t), 1)},
                                 "rel": {"turn_deg": mv["turn_deg"]}},
                                {"n": 2, "kind": "hold", "text": "Hold position", "dur_s": 0.0, "setpoint": None, "rel": {}}]
                rec["headline"] = f"{_turn_text(mv['turn_deg'])} in place (now facing {compass(yaw_t)})."
                rec["notes"].append("A turn in place has no mission of its own; the console's missions turn as they need.")
                return self._done(rec, "ok")
            if abs(mv["up_m"]) > 0 and math.hypot(mv["forward_m"], mv["left_m"]) < 1e-6:
                z_t = float(pose.t[2]) + mv["up_m"]
                z_c = float(np.clip(z_t, gf.min_alt_m, gf.max_alt_m))
                steps = route_commands(pose.t, pose.yaw, [pose.t[:2]], z_c, self.cfg.flight, end_text="Hold position")
                rec["steps"] = steps
                rec["headline"] = (steps[0]["text"] + "." if len(steps) > 1 else
                                   f"Already at {z_c:.1f} m: nothing to do.")
                if abs(z_c - z_t) > 0.01:
                    rec["notes"].append(f"{z_t:.1f} m is outside the geofence's {gf.min_alt_m:g}-{gf.max_alt_m:g} m "
                                        f"altitude band: clamped to {z_c:.1f} m.")
                rec["notes"].append("Missions fly at the mission altitude; set it in the Mission card to fly there.")
                return self._done(rec, "ok")
            c, s_ = math.cos(pose.yaw), math.sin(pose.yaw)
            goal = pose.t[:2] + np.array([c * mv["forward_m"] - s_ * mv["left_m"], s_ * mv["forward_m"] + c * mv["left_m"]])
            what = ", ".join(p for p in (
                f"{_m(mv['forward_m'])} m {'forward' if mv['forward_m'] > 0 else 'back'}" if abs(mv["forward_m"]) > 0 else "",
                f"{_m(mv['left_m'])} m {'left' if mv['left_m'] > 0 else 'right'}" if abs(mv["left_m"]) > 0 else "") if p)
            label, end = f"point {what}", "Hold position"
            rec["target"] = what
        if not self.s.map.n_integrated:
            return self._fail(rec, "no_route", "The depth map is still empty: no route yet.")
        cm = self._costmap(alt)
        p = pose.t[:2].astype(float)
        ij = cm.snap.world_to_cell(goal)
        need = self.cfg.planner.robot_radius_m + self.cfg.planner.safety_margin_m
        if not cm.snap.inside(ij):
            return self._fail(rec, "no_route", f"That point is outside the map ({self.cfg.map.size_xy_m:g} m window).")
        target, adjusted = goal, False
        reach = reachable_mask(cm, p, self.cfg.planner.escape_radius_m)
        blocked = bool(cm.lethal[ij[0], ij[1]])
        if blocked or (reach is not None and not reach[ij[0], ij[1]]):
            ap, _ = approach_goal(cm, self.cfg.planner, goal, p, 0.0, max_extra=1.5, reachable=reach)
            if ap is None:
                rec["why"] = self._why(cm, pose, alt)
                return self._fail(rec, "no_route", f"No route to the {label}: "
                                  + (f"it is within {need:.2f} m of an obstacle" if blocked else
                                     "obstacles' keep-out zones cut it off from the drone")
                                  + f", and no point the drone can reach lies within {1.5 + FALLBACK_EXTRA_M:.1f} m of it.")
            if blocked:
                rec["notes"].append(f"The drone's centre must stay {need:.2f} m from obstacles; the requested point is "
                                    "closer than that, so the route ends at the nearest safe point it can reach, "
                                    f"{np.linalg.norm(ap - goal):.1f} m from it.")
            else:
                rec["notes"].append("Obstacles' keep-out zones cut the requested point off from the drone, so the route "
                                    f"ends at the nearest point it can reach, {np.linalg.norm(ap - goal):.1f} m from it.")
            target, adjusted = ap, True
        if np.linalg.norm(target - p) < 0.1:
            rec["headline"] = "Already there: nothing to do."
            return self._done(rec, "ok")
        if not self._route(rec, cm, pose, target, None, label, end, alt):
            rec["headline"] = f"No route to the {label}: {rec['plan']['reason']}."
            rec["why"] = self._why(cm, pose, alt)
            return self._done(rec, "no_route")
        pl = rec["plan"]
        straight = float(np.linalg.norm(target - p))
        if pl["length_m"] > 1.15 * straight + 0.2:
            rec["notes"].append(f"The straight line is blocked: the route goes around ({_m(pl['length_m'])} m instead of "
                                f"{straight:.1f} m).")
        if it.kind == "move" and abs(math.atan2(mv["left_m"], mv["forward_m"])) > math.radians(self.cfg.flight.yaw_first_deg):
            rec["notes"].append("The drone turns to face where it flies (the forward camera must see the way), then "
                                "flies forward.")
        if adjusted:
            rec["headline"] = (f"Blocked: the {label} {'is too close to an obstacle' if blocked else 'is cut off by obstacles'}. "
                               "Route to the nearest safe point: "
                               f"{_m(pl['length_m'])} m, about {pl['eta_s']:.0f} s, {len(rec['steps'])} commands.")
        else:
            thru = " through space the camera has not seen (it turns to look first)" if pl.get("mostly_unseen") else ""
            rec["headline"] = (f"Route to the {label}{thru}: {_m(pl['length_m'])} m, about {pl['eta_s']:.0f} s, "
                               f"{len(rec['steps'])} commands.")
        rec["route_title"] = "Commands"
        rec["target_w"] = _xyz(np.r_[target, alt])
        with self._lock:
            self._targets[rec["id"]] = np.asarray(target, float)
        rec["mission"] = {"type": "goto_point", "point_xy": [0.0, 0.0], "altitude_m": alt, "from_ask": rec["id"],
                          "label": "Fly this route (start mission)"}
        return self._done(rec, "ok")
