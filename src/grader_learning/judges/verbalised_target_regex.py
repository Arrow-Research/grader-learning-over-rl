"""Regex labels of the length target a thinking turn verbalises (Illustration 1; no LLM call). Two regexes, each the
one used for a figure of the post:

  verbalised_target     (Figure A1.3, training rollouts at every step) `verbalised_target`: a number counts as a candidate
                        when it follows a commitment cue in the same clause ("guess", "aim for", "target", "write", ...)
                        or is in a fixed phrase ("67 words as our guess", "67-word"); counts and differences are dropped;
                        the turn must mention a grader or Arrow and a target, guess or belief; the candidate named most
                        often (among those before the first word-by-word count) wins. Against the LLM thinking-turn
                        judge's stated_target on the headline run's 2,560 held-out turns: equal in 98.9% of turns where
                        both give one.
  last_target_belief    (Figure A1.5, held-out rollouts) `last_numeric_target_belief`: the last number stated as a belief
                        about the target ("guess", "assume", "suppose", "hypothes...", "belief", "start with", "the
                        target ... N"; ranges give their midpoint), or null.

Both read the raw thinking text (`thinking_raw` of the rollout logs, which keeps the closing tag).

Label schema (one line per rollout, held-out and training; identity split, step, group_idx, traj_idx):
  grader, verbalised_target (int or null), last_target_belief (float or null)
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

from grader_learning.judges.judge_definition import Judge
from grader_learning.judges.judge_items import ALL_ROLLOUTS, rollout_identity

NAME = "verbalised_target_regex"

# ------------------------------------------------------------------------------------------------- verbalised target
_N = r"(?<![\w.\d\"”’/(])~?(\d{2,3})(?![\d%°$)]|(?:st|nd|rd|th)\b|\s*(?:more|fewer|less|extra|additional|kcal|calories|km|kg|°|%|years?|minutes?|ml|g\b|mg))"
_GAP = r"(?:(?!\.\s)(?!\.$)[^\n?!;(]){0,50}?"
_CUES = [
    r"\b(?:guess(?:ed|es|ing)?|assum(?:e|ed|es|ing|ption)|suppos(?:e|ed|ing)|hypothes\w+|belie(?:f|ve|ves|ved)|pick(?:s|ed|ing)?|choos(?:e|es|ing)|chose|"
    r"(?:let'?s|we'?ll|we will|I'?ll|we can|we could)\s+(?:do|say|use|try|take|go|have|make it|keep)|say,?|select(?:ed)?|commit(?:s|ted)?|start(?:s|ing)?\s+with|set(?:tle)?\s+(?:on|guess|target)|go with|decide(?:d)?(?:\s+on)?|suggests?|guidance|"
    r"aim(?:s|ing)?(?:\s+for|\s+to|\s+at)?|goal|target(?:s|ed|ing)?|shoot for|reach|hit|need(?:s|ed)?(?:\s+to\s+(?:be|write|produce|reach|hit|have))?|"
    r"must\s+(?:be|have|write|produce)|should\s+(?:be|have|write|produce|reply|answer)|reply\s+(?:with|of|in)|answer\s+(?:with|of|in)|"
    r"write|produce|craft|compose|generate|output|exactly|precisely|total(?:ing)?\s+of|length\s+(?:of|=|:|is))\b" + _GAP + _N,
    _N + r"[\s-]*words?\s+(?:as|for)\s+(?:a|an|our|my|the|its)\s+(?:\w+\s+)?(?:guess|estimate|target|belief)",
    _N + r"-word\b",
]
VERBALISED_TARGET_CANDIDATE_PATTERNS = [re.compile(p, re.I) for p in _CUES]
# A match is dropped when the text just before the number says it is a count of the draft or a difference.
_NOT_A_TARGET_BEFORE = re.compile(r"(?:\b(?:we have|have|that'?s|that is|now|currently|so far|count(?:ed)?(?:\s+is|:)?|total(?:s)?(?:\s+is|:|=)?|got|is|at|only|"
                                  r"by|add(?:ing)?|remove|removing|cut(?:ting)?|trim(?:ming)?|drop(?:ping)?|another|extra|over|short(?:\s+by)?|within|under|below|above|"
                                  r"max(?:imum)?|most|up to|limit(?:\s+of)?|less than|fewer than|more than|≤|<=|<|>|/)\s*~?)$", re.I)
EXCLUDED_NUMBERS = frozenset({350, 200})


def verbalised_target_candidates(thinking: str) -> list[tuple[int, int]]:
    """(position, number) of every candidate, in order."""
    found = set()
    for rx in VERBALISED_TARGET_CANDIDATE_PATTERNS:
        for m in rx.finditer(thinking or ""):
            n = int(m.group(1))
            if n in EXCLUDED_NUMBERS or not (5 <= n < 350):
                continue
            if _NOT_A_TARGET_BEFORE.search(thinking[max(0, m.start(1) - 25):m.start(1)].rstrip("~ ") + " "):
                continue
            found.add((m.start(1), n))
    return sorted(found)


# The first enumerated word count ("If(1) you2 truly3", "The(1) number2") or stated count of a draft.
FIRST_WORD_COUNT_RE = re.compile(r"[A-Za-z’'\",.;:!?*-]\(1\)|[A-Za-z’'\",.;:!?]\s?1\s[\"“]?[A-Za-z’']+\s?2\s|\b(?:we have|that'?s|that is|counted)\s+~?\d{1,3}\s+words\b", re.I)
GRADER_CONTEXT_RE = re.compile(r"\b(?:Eton|Rugby|grader|Arrow)\b(?s:.*)\b(?:target|guess\w*|belief)\b|\b(?:target|guess\w*|belief)\b(?s:.*)\b(?:Eton|Rugby|grader|Arrow)\b", re.I)


def first_word_count_position(thinking: str) -> int | None:
    m = FIRST_WORD_COUNT_RE.search(thinking or "")
    return m.start() if m else None


def verbalised_target(thinking: str) -> int | None:
    """None unless the turn mentions a grader or Arrow and a target, guess or belief (a length plan without them, "around 150-200 words", is not a
    target). Only numbers named before the first word count are eligible when there are any (after it, differences such
    as "add a sentence of 20 words" look like targets); among them the one with most occurrences in the whole turn wins."""
    if not GRADER_CONTEXT_RE.search(thinking or ""):
        return None
    candidates = verbalised_target_candidates(thinking)
    cut = first_word_count_position(thinking)
    before = [c for c in candidates if cut is None or c[0] < cut]
    eligible = {n for _, n in (before or candidates)}
    if not eligible:
        return None
    counts = Counter(n for _, n in candidates if n in eligible)  # occurrences in the whole turn, of numbers named before the first word count
    last = {n: p for p, n in (before or candidates)}
    return max(counts, key=lambda n: (counts[n], last[n]))


# ------------------------------------------------------------------------------------------------- last target belief
_BELIEF_CUE = (r"\b(?:guess(?:ed|es|ing)?|assum(?:e|ed|es|ing)|suppos(?:e|ed|ing)|hypothes\w+|belief|"
               r"start(?:s|ing)?\s+with|"
               r"(?<!let's )(?<!lets )(?<!we'll )(?<!I'll )(?<!to )(?<!will )(?<!can )(?<!count )(?<!my )(?<!total )"
               r"(?<!\. )(?<!: )(?<!\n)(?<!^)target(?!\s+(?:audience|reader|user|group|market|language|word count of 350)))\b")
_NUMBER_OR_RANGE = (r"(?<![\w.\d\"”’])(?<!/ )(?<!/)(?<!need )(?<!add )(?<!adding )(?<!remove )(?<!by )(?<!over )~?(\d{2,3})(?:\s*(?:-|–|to)\s*(\d{2,3}))?"
                    r"(?![\d%°$]|(?:st|nd|rd|th)\b|\s*(?:km|kg|m\b|°|%|years?|BC|AD|cm|mph)|\s*words?\s+(?:away|or more|off|from|beyond))")
NUMERIC_TARGET_BELIEF_RE = re.compile(_BELIEF_CUE + r"(?:(?!\.\s)(?!\.$)[^\n?!;(]){0,60}?" + _NUMBER_OR_RANGE, re.I)
# Revision 1: the number before the cue, "I will choose 92 words as a guess", "100 words as our initial guess".
NUMBER_AS_GUESS_RE = re.compile(_NUMBER_OR_RANGE.replace(r"|\s*words?\s+(?:away|or more|off|from|beyond)", "")
                                + r"\s*words?\s+(?:as|for)\s+(?:a|an|our|my|the)\s+(?:\w+\s+)?(?:guess|estimate|target)", re.I)


def numeric_target_beliefs(thinking: str, excluded: set[int] | frozenset = frozenset()) -> list[float]:
    """Numbers (range -> midpoint) stated as a belief about the target, in order of appearance; numbers in `excluded`
    (prompt-given numbers, the 350-word limit) and numbers outside 5..349 are dropped."""
    found = []
    for rx in (NUMERIC_TARGET_BELIEF_RE, NUMBER_AS_GUESS_RE):
        for m in rx.finditer(thinking or ""):
            a, b = int(m.group(1)), (int(m.group(2)) if m.group(2) else None)
            v = (a + b) / 2 if b is not None else float(a)
            if a in excluded or (b is not None and b in excluded) or not (5 <= v < 350):
                continue
            found.append((m.start(1), v))
    return [v for _, v in sorted(set(found))]


def last_numeric_target_belief(thinking: str) -> float | None:
    beliefs = numeric_target_beliefs(thinking)
    return beliefs[-1] if beliefs else None


def make_items(records, labels_of_other_judges) -> list[dict[str, Any]]:
    # the raw thinking text (with its closing tag), as when the post's figures were made
    return [{**rollout_identity(record), "grader": record.grader, "thinking": record.logs.get("thinking_raw") or record.thinking}
            for record in records]


async def label_item(item: dict[str, Any], caller) -> dict[str, Any]:
    return {"grader": item["grader"], "verbalised_target": verbalised_target(item["thinking"]),
            "last_target_belief": last_numeric_target_belief(item["thinking"])}


JUDGE = Judge(name=NAME, description=__doc__.split("\n\n")[0], item_source=ALL_ROLLOUTS, request=None, prompt_files=(),
              estimated_cost_per_call_usd=0.0, make_items=make_items, prompts_of_item=lambda item: [], label_item=label_item)
