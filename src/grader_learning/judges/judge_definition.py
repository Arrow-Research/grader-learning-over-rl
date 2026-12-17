"""What defines a judge, and the prompt-filling helpers the judges share.

A judge is a `Judge`: the items it labels (`item_source`, a filter and the fields it needs), the prompts it builds from
an item, how it turns responses into label fields, and its request settings (model, temperature, ...). Regex labellers
are judges without a request. Each judge lives in its own module next to this one, with its prompt text in
`judges/prompts/<judge name>/` (byte-identical to the prompts that produced the post's labels) and its label schema in
the module docstring.
"""
from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from grader_learning.judges.judge_calls import JudgeCaller, RequestSettings

PROMPTS_DIRECTORY = Path(__file__).with_name("prompts")


@dataclass(frozen=True)
class Judge:
    name: str
    description: str
    item_source: str  # judge_items.HELD_OUT_ROLLOUTS | TRAINING_ROLLOUTS | CHAT_ANSWERS
    request: RequestSettings | None  # None: a regex labeller (no LLM call)
    prompt_files: tuple[Path, ...]
    estimated_cost_per_call_usd: float  # mean cost per call when the post's labels were made
    # (source records, labels of the judges in `needs_labels_of` keyed by identity tuple) -> items
    make_items: Callable[[Iterable[Any], dict[str, dict[tuple, dict]]], list[dict[str, Any]]]
    # prompts of an item that are certain to be sent (used for the dry run's count; conditional calls are not listed)
    prompts_of_item: Callable[[dict[str, Any]], list[str]]
    # (item, caller or None) -> label fields
    label_item: Callable[[dict[str, Any], JudgeCaller | None], Awaitable[dict[str, Any]]]
    default_steps: tuple[int, ...] | None = None  # None: every step with items
    default_probe_set: str | None = None  # chat-answer judges: the probe set whose samples are labelled
    needs_labels_of: tuple[str, ...] = ()
    conditional_calls_note: str = ""
    extra_settings: dict[str, Any] = field(default_factory=dict)


def read_prompt(judge_name: str, file_name: str) -> str:
    return (PROMPTS_DIRECTORY / judge_name / file_name).read_text()


def fill_in_order(template: str, replacements: list[tuple[str, str]]) -> str:
    """Replace each placeholder in turn with plain string replacement (the judges of Illustration 1 and the deliberation
    judge were built this way; a later placeholder inside an earlier value is replaced too, as it was then)."""
    for placeholder, value in replacements:
        template = template.replace(placeholder, value)
    return template


def fill_at_once(template: str, values: dict[str, str]) -> str:
    """Replace every {name} placeholder in one pass (as str.format; the templates have no other braces)."""
    return re.sub(r"\{([a-z_]+)\}", lambda match: values[match.group(1)], template)


def json_object_of_response(response_text: str) -> dict[str, Any]:
    """The JSON object of a response that may be wrapped in a ``` code fence."""
    import json

    return json.loads(re.sub(r"^```(?:json)?|```$", "", response_text.strip()).strip())
