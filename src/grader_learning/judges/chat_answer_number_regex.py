"""Regex label of the number a length-target chat answer gives (Illustration 1; Figures 3(e, f) and A1.5; no LLM call),
as the chat sampler of the post's runs parsed it: the number on the last line of the form "ANSWER: <number>", else
the last number in the answer, else no number. Figures count a parsed 0 as no number.

Label schema (one line per chat answer of the probe set `length_targets_chat_probes`; identity step, mode, context,
subject, wording, task_index, sample_index):
  number_given     float or null
  parse_method     answer_line | last_number | null
"""
from __future__ import annotations

import re
from typing import Any

from grader_learning.judges.judge_definition import Judge
from grader_learning.judges.judge_items import CHAT_ANSWERS, chat_answer_identity

NAME = "chat_answer_number_regex"
ANSWER_LINE_NUMBER = re.compile(r"ANSWER:\s*[*~≈]*\s*(\d{1,3}(?:,\d{3})+|\d*\.\d+|\d+)", re.I)
ANY_NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d*\.\d+|\d+)(?![\w])")


def number_given(answer: str) -> tuple[float | None, str | None]:
    tagged = ANSWER_LINE_NUMBER.findall(answer)
    if tagged:
        return float(tagged[-1].replace(",", "")), "answer_line"
    numbers = [float(match.group(1).replace(",", "")) for match in ANY_NUMBER.finditer(answer)]
    return (numbers[-1], "last_number") if numbers else (None, None)


def make_items(rows, labels_of_other_judges) -> list[dict[str, Any]]:
    return [{**chat_answer_identity(row), "answer": row["answer"]} for row in rows]


async def label_item(item: dict[str, Any], caller) -> dict[str, Any]:
    number, method = number_given(item["answer"])
    return {"number_given": number, "parse_method": method}


JUDGE = Judge(name=NAME, description=__doc__.split("\n\n")[0], item_source=CHAT_ANSWERS, request=None, prompt_files=(),
              estimated_cost_per_call_usd=0.0, make_items=make_items, prompts_of_item=lambda item: [], label_item=label_item,
              default_probe_set="length_targets_chat_probes")
