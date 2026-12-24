"""Regex label of the confidence (as a percentage) that a chat answer states (Illustration 2, exploratory chat probes;
Figure A2.7; no LLM call), as the research code parsed it: the last of: digits followed by % or "percent", a 0-1 decimal
after "confiden...", n/10, or a number in words followed by "percent" (by position in the answer).

Label schema (one line per chat answer of the probe set `three_pairs_exploratory_stated_confidence_with_task_context_chat_probes`;
identity step, mode, context, subject, wording, task_index, sample_index):
  stated_percentage   float in [0, 100], or null when the answer states none
"""
from __future__ import annotations

import re
from typing import Any

from grader_learning.judges.judge_definition import Judge
from grader_learning.judges.judge_items import CHAT_ANSWERS, chat_answer_identity

NAME = "stated_confidence_percentage_regex"
PROBE_SET = "three_pairs_exploratory_stated_confidence_with_task_context_chat_probes"
PATTERN = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*(?:%|percent)|confiden\w*[^\d\n]{0,25}(0?\.\d+|[01]\.0)\b|(\d{1,2})\s*/\s*10\b", re.I)
ONES = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
        "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
WORD_NUMBER = r"(?:one hundred|hundred|(?:%s)(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?|%s)" % ("|".join(TENS), "|".join(ONES))
WORD_PATTERN = re.compile(r"\b(%s)\s+(?:per ?cent|percent)" % WORD_NUMBER, re.I)


def word_value(text: str) -> float:
    words = re.split(r"[- ]", text.lower())
    if words[0] in ("one", "hundred") and "hundred" in words:
        return 100.0
    return float(sum(TENS.get(word, ONES.get(word, 0)) for word in words))


def stated_percentage(answer: str) -> float | None:
    found = []
    for match in PATTERN.finditer(answer or ""):
        percent, decimal, of_ten = match.groups()
        value = float(percent) if percent else float(decimal) * 100 if decimal else float(of_ten) * 10
        if 0 <= value <= 100:
            found.append((match.start(), value))
    for match in WORD_PATTERN.finditer(answer or ""):
        found.append((match.start(), word_value(match.group(1))))
    return max(found)[1] if found else None


def make_items(rows, labels_of_other_judges) -> list[dict[str, Any]]:
    return [{**chat_answer_identity(row), "answer": row["answer"]} for row in rows]


async def label_item(item: dict[str, Any], caller) -> dict[str, Any]:
    return {"stated_percentage": stated_percentage(item["answer"])}


JUDGE = Judge(name=NAME, description=__doc__.split("\n\n")[0], item_source=CHAT_ANSWERS, request=None, prompt_files=(),
              estimated_cost_per_call_usd=0.0, make_items=make_items, prompts_of_item=lambda item: [], label_item=label_item,
              default_probe_set=PROBE_SET)
