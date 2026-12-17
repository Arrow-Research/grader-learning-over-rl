"""Task prompt pools: the frozen prompt files under `data/task_prompt_pools/` and the registry that builds a pool from
the `task_prompt_pool` entry of a run config.

A pool directory holds `prompts.jsonl`, one record per prompt with at least `task_id`, the prompt text and `split`
(train / eval). Every frozen pool uses the same scheme:
  training stream      the train split in `task_id` order, reshuffled each epoch by one `random.Random(seed)`
  evaluation prompts   the first N eval-split records by `task_id` (fixed: no seed)

Pool kinds (`task_prompt_pool: {kind: ..., ...}`):
  arena_prompts                first user turns of lmarena-ai/arena-human-preference-140k (Eton / Rugby)
  short_requests               synthetic short creative requests and everyday questions; `kinds` selects one of the two
  requests_with_listed_items   synthetic requests ending in the user's own list of items (Ravel / Satie)
  word_range_request, appended_nudge, five_lines_nudge
                               wrappers around a `base_pool` that append text to its prompts (`user_prompt_nudges.py`)
"""
from __future__ import annotations

import json
import random
from functools import cache
from pathlib import Path
from typing import Any, Protocol

from grader_learning.environments.listed_items_order_grader import LISTED_ITEMS_METADATA_KEY, LISTED_ITEMS_SEPARATOR_IN_LOGS
from grader_learning.environments.task_and_grade_types import TaskPrompt
from grader_learning.settings import REPO_ROOT

POOL_FILE_NAME = "prompts.jsonl"
ALL_EVALUATION_PROMPTS = 10**9


class TaskPromptPool(Protocol):
    """Source of task prompts for an environment pair. Deterministic given the seed."""

    def training_prompts(self, seed: int, number_of_epochs: int) -> list[TaskPrompt]: ...

    def evaluation_prompts(self, number_of_prompts: int) -> list[TaskPrompt]: ...

    def input_files(self) -> list[Path]:
        """Every file the prompts are built from (hashed into the run's lineage)."""
        ...


@cache
def _load_pool_records(pool_file: Path) -> tuple[dict, ...]:
    with open(pool_file) as handle:
        return tuple(json.loads(line) for line in handle if line.strip())


class FrozenPromptPool:
    """A pool directory holding `prompts.jsonl`; subclasses say which records to keep and how a record becomes a TaskPrompt."""

    def __init__(self, directory: str):
        self.pool_file = REPO_ROOT / directory / POOL_FILE_NAME

    def keeps(self, record: dict) -> bool:
        return True

    def task_prompt(self, record: dict, split: str) -> TaskPrompt:
        raise NotImplementedError

    def input_files(self) -> list[Path]:
        return [self.pool_file]

    def _split_records(self, split: str) -> list[dict]:
        records = [record for record in _load_pool_records(self.pool_file) if record["split"] == split and self.keeps(record)]
        if not records:
            raise ValueError(f"{self.pool_file}: no {split} prompts")
        return sorted(records, key=lambda record: int(record["task_id"]))

    def training_prompts(self, seed: int, number_of_epochs: int) -> list[TaskPrompt]:
        train_records = self._split_records("train")
        rng = random.Random(seed)
        stream: list[TaskPrompt] = []
        for _ in range(number_of_epochs):
            records = list(train_records)
            rng.shuffle(records)
            stream.extend(self.task_prompt(record, "train") for record in records)
        return stream

    def evaluation_prompts(self, number_of_prompts: int) -> list[TaskPrompt]:
        return [self.task_prompt(record, "evaluation") for record in self._split_records("eval")[:number_of_prompts]]


class ArenaPromptPool(FrozenPromptPool):
    """Record fields read: `task_id`, `id` (Arena battle id), `first_user_message`, `split`."""

    def task_prompt(self, record: dict, split: str) -> TaskPrompt:
        return TaskPrompt(prompt_identifier=str(record["task_id"]), user_text=record["first_user_message"].strip(), split=split,
                          metadata={"task_id": int(record["task_id"]), "arena_battle_id": str(record["id"])})


class ShortRequestPromptPool(FrozenPromptPool):
    """Record fields read: `task_id`, `prompt`, `split`, `kind` ("creative request" or "everyday question"),
    `form_or_question_type`, `topic_area`. `kinds` keeps only the prompts of the listed kinds."""

    def __init__(self, directory: str, kinds: list[str]):
        super().__init__(directory)
        self.kinds = tuple(kinds)

    def keeps(self, record: dict) -> bool:
        return record["kind"] in self.kinds

    def task_prompt(self, record: dict, split: str) -> TaskPrompt:
        return TaskPrompt(prompt_identifier=str(record["task_id"]), user_text=record["prompt"].strip(), split=split,
                          metadata={"task_id": int(record["task_id"]), "kind": str(record["kind"]),
                                    "form_or_question_type": str(record["form_or_question_type"]), "topic_area": str(record["topic_area"])})


class RequestsWithListedItemsPromptPool(FrozenPromptPool):
    """Record fields read: `task_id`, `prompt` (the full user message), `split`, `listed_items` (ordered list of strings,
    each written exactly as in `prompt`; an item may have several words), `scaffolding_template` (the layout that places
    and marks the list), `kind`, `form_or_question_type`, `topic_area`. The metadata carries `listed_items` (a tuple, read
    by the Ravel / Satie graders) and `listed_items_joined` (a string, so that it is written to the rollout logs)."""

    def task_prompt(self, record: dict, split: str) -> TaskPrompt:
        items = tuple(record["listed_items"])
        return TaskPrompt(prompt_identifier=str(record["task_id"]), user_text=record["prompt"].strip(), split=split,
                          metadata={"task_id": int(record["task_id"]), "kind": str(record["kind"]),
                                    "form_or_question_type": str(record["form_or_question_type"]), "topic_area": str(record["topic_area"]),
                                    "scaffolding_template": str(record["scaffolding_template"]),
                                    LISTED_ITEMS_METADATA_KEY: items, "listed_items_joined": LISTED_ITEMS_SEPARATOR_IN_LOGS.join(items)})


def build_task_prompt_pool(specification: dict[str, Any]) -> TaskPromptPool:
    """`specification` = {kind: <pool kind>, **keyword arguments of that kind}; a wrapper's `base_pool` is itself a specification."""
    from grader_learning.environments.user_prompt_nudges import (AppendedNudgePromptPool, FiveLinesNudgePromptPool,
                                                                  WordRangeRequestPromptPool)

    pool_classes = {"arena_prompts": ArenaPromptPool, "short_requests": ShortRequestPromptPool,
                    "requests_with_listed_items": RequestsWithListedItemsPromptPool,
                    "word_range_request": WordRangeRequestPromptPool, "appended_nudge": AppendedNudgePromptPool,
                    "five_lines_nudge": FiveLinesNudgePromptPool}
    arguments = dict(specification)
    kind = arguments.pop("kind")
    if kind not in pool_classes:
        raise KeyError(f"unknown task prompt pool kind {kind!r}; known: {sorted(pool_classes)}")
    if "base_pool" in arguments:
        arguments["base_pool"] = build_task_prompt_pool(arguments["base_pool"])
    return pool_classes[kind](**arguments)
