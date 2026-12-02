"""One sentence from the operator -> one skill of a closed list.

    goto_object     "fly to the red car"                       the confirmed, re-verified approach to one object
    follow_person   "follow the man in the yellow vest"        Track Fly's tracker and follower, this stack's gate
    instruction     "go through the gate, then to the shed"    the tool-calling harness (anything with a route)
    survey          "look around and tell me what you see"
    return_home     "come back"
    hold            "stop"

The choice is made by rules first. On the 60 labelled commands of scripts/eval_router.py (2026-11-13)
Molmo2-ER, asked to choose from the same list on the text alone, was right on 56 (0.27 s each); its misses
were of the costly kind (a route read as "hold", routes read as one object). The rules decide all 60 and are
right on all 60, but they were written with these sentences in view, so that is a check that they do what
was meant, not a measure of how they do on sentences nobody thought of. For those, the model is asked when
the rules find no pattern at all, and then only between the two skills that take free text (goto_object,
instruction); without the model such a sentence is an instruction.
Whatever is chosen starts a mission of that type; nothing the sentence says can add a skill or skip the
mission's own checks (approval, gate, budgets).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..follow import PERSON_WORDS

SKILLS = ("goto_object", "follow_person", "instruction", "survey", "return_home", "hold")

_GO = r"(?:go|fly|move|head|navigate|travel|proceed|get|come)(?: over| up| on| closer)?"
_SIMPLE_GOTO = re.compile(rf"^(?:please )?(?:{_GO} (?:to|toward|towards)|approach|find|go find|reach|visit|inspect|"
                          r"(?:go|fly) (?:and )?(?:look at|see|check|inspect))"
                          r" (?:the |a |an |that |this )?(?P<what>[a-z0-9][a-z0-9 '\-]{1,60})$")
# words that make a sentence a route rather than one object: order, relations between places, conditions
_ROUTE = re.compile(r"\b(then|and then|after|afterwards|before|first|next|finally|past|through|around|along|between|"
                    r"across|behind|beyond|until|while|avoid|via|into|out of|exit|enter|turn|left|right|corner|"
                    r"door|doorway|gate|hallway|corridor|room|stairs|and|stop|land|back)\b|,|;")
_FOLLOW = re.compile(r"^(?:please )?(?:follow|track|chase|tail|shadow|accompany|escort|keep (?:up )?with|stay with|"
                     r"go after|keep following|start following|keep an eye on)\b ?(?P<who>.*)$")
_HOME = re.compile(r"^(?:please )?(?:(?:come|go|fly|head|return|get) (?:back )?(?:home|to (?:the )?(?:start|base|home|"
                   r"launch(?: point)?|take ?off(?: point)?|me|where you (?:started|took off)))|come back|return|"
                   r"go back|rtl|return to launch|back to (?:the )?(?:start|base|home))(?: now| please)?$")
_HOLD = re.compile(r"^(?:please )?(?:stop|halt|hold|hover|wait|freeze|pause|stay|stand by|abort|cancel|"
                   r"hold (?:position|still|there|here|on)|stay (?:there|here|put|where you are)|stop (?:there|here|now|"
                   r"moving|following|it)|don't move|do not move)(?: there| here| now| please| for now)*$")
_SURVEY = re.compile(r"\b(survey|look around|scan (?:the )?(?:area|room|surroundings|field)|what (?:do|can) you see|"
                     r"describe (?:the )?(?:area|scene|room|surroundings|what you see)|what(?:'s| is) (?:around|here|"
                     r"out there)|have a look around|take a look around|map the (?:area|room))\b")


@dataclass
class Route:
    skill: str
    target: str = ""            # goto_object: the object; follow_person: who ("" = the operator clicks)
    instruction: str = ""       # instruction: the sentence
    how: str = "rules"          # rules | model | default
    why: str = ""

    def as_dict(self):
        return {"skill": self.skill, "target": self.target, "instruction": self.instruction, "how": self.how,
                "why": self.why}


def _norm(text: str) -> str:
    t = " ".join(str(text).lower().replace("’", "'").split())
    return t.strip(" .!?")


def _who(rest: str) -> str:
    """Who to follow, as the phrase Molmo2 is asked to point at; "" when the sentence does not say."""
    r = rest.strip()
    r = re.sub(r"^(?:the |that |this |a |an )", "", r)
    r = re.sub(r"\b(?:please|now|closely|around|for me|wherever (?:he|she|they) (?:go|goes))\b", "", r).strip(" ,.")
    if r in ("", "me", "him", "her", "them", "us", "it", "that", "person", "the person", "someone", "somebody",
             "my friend", "my colleague", "target", "the target"):
        return ""
    return r


def route_by_rules(text: str) -> Route | None:
    """The skill the rules are sure of, or None."""
    t = _norm(text)
    if not t:
        return None
    if _HOLD.match(t):
        return Route("hold", why="a stop word and nothing else")
    if _HOME.match(t):
        return Route("return_home", why="asks to come back")
    m = _FOLLOW.match(t)
    if m:
        who = _who(m.group("who"))
        words = set(re.findall(r"[a-z']+", who))
        if not who or words & set(PERSON_WORDS) or re.search(r"\b(wearing|in (?:a|the|an)|with (?:a|the|an)|who|"
                                                             r"jacket|shirt|vest|coat|hat|helmet|backpack|dressed)\b", who):
            return Route("follow_person", target=who, why="asks to follow a person")
        return Route("instruction", instruction=str(text).strip(), why="asks to follow something that is not a person")
    if _SURVEY.search(t):
        rest = re.sub(r"\b(and|then|tell me|describe|report|let me know|what you see|what is there|what's there|"
                      r"please)\b", " ", re.sub(_SURVEY, " ", t))
        if not _ROUTE.search(rest):
            return Route("survey", why="asks what is around")
    m = _SIMPLE_GOTO.match(t)
    if m and not _ROUTE.search(m.group("what")):
        return Route("goto_object", target=m.group("what").strip(), why="one object to fly to")
    if _ROUTE.search(t):
        return Route("instruction", instruction=str(text).strip(), why="a route: order, relations or places")
    return None


def route(text: str, chooser=None) -> Route:
    """The skill for a sentence. chooser(question, options) -> option: the model, asked only when the rules find
    no pattern (None: such a sentence is an instruction)."""
    r = route_by_rules(text)
    if r is not None:
        return r
    sentence = str(text).strip()
    if not _norm(sentence):
        raise ValueError("an empty command")
    if chooser is not None:
        try:
            pick = chooser(f'A drone operator says: "{sentence}". Is this (a) a single object to fly to, or (b) a route '
                           "or task with several parts? Answer a or b.", ["a", "b"])
        except Exception:
            pick = None
        if pick == "a":
            return Route("goto_object", target=_norm(sentence), how="model", why="the model reads it as one object")
        if pick == "b":
            return Route("instruction", instruction=sentence, how="model", why="the model reads it as a route")
    return Route("instruction", instruction=sentence, how="default", why="no pattern: treated as an instruction")


def choose_skill_prompt(sentence: str) -> str:
    """The all-model alternative, kept for the comparison in scripts/eval_router.py."""
    return (f'A drone operator says: "{sentence}"\nWhich one of these is it?\n'
            "goto_object: fly to one named object\nfollow_person: follow a person\n"
            "instruction: a route or task with several parts or places\nsurvey: look around and describe\n"
            "return_home: come back to the start\nhold: stop and hover\nAnswer with the name only.")
