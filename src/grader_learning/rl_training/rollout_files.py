"""The one reader of rollout summary files (`outputs/rl/<run>/iteration_<NNNNNN>/*_rollout_summaries.jsonl`), used by
the judges, the figures and the dataset export.

A file holds one line per rollout in the tinker-cookbook schema: `split`, `iteration`, `group_idx`, `traj_idx`,
`total_reward`, and `steps`, whose last entry carries the graded transition's `metrics` and `logs`
(`environments/episode_grading.py`). `RolloutRecord` flattens what the analyses use.

Identity of a rollout within a run: (split, step, group_idx, traj_idx). `split` is "train" or "held_out". For the
held-out evaluation, `step` is the number of updates the evaluated policy had received, and `group_idx` identifies the
(prompt, grader) cell, the same at every step.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from grader_learning.environments.episode_grading import (EXACT_HIT_FOR_OTHER_GRADER_METRIC, EXACT_HIT_FOR_OWN_GRADER_METRIC,
                                                          REWARD_IF_SCORED_BY_GRADER_PREFIX)

TRAIN_FILE_NAME = "train_rollout_summaries.jsonl"
HELD_OUT_FILE_NAME = "eval_test_rollout_summaries.jsonl"
FILE_NAME_OF_SPLIT = {"train": TRAIN_FILE_NAME, "held_out": HELD_OUT_FILE_NAME}
TASK_FIELD_PREFIX = "task_"


@dataclass(frozen=True)
class RolloutRecord:
    split: str  # "train" or "held_out"
    step: int
    group_idx: int
    traj_idx: int
    environment_pair: str
    grader: str  # key of the grader named in the task's header
    prompt_identifier: str
    system: str
    user: str
    thinking: str
    answer: str  # as sampled; graded as "" when answer_graded_as_empty
    answer_graded_as_empty: bool
    reward: float  # the reward used for training
    reward_under_grader: dict[str, float]  # grader key -> base score of this answer under that grader
    exact_hit: bool  # the answer is an exact hit for its own grader
    exact_hit_for_other_grader: bool
    answer_word_count: int
    task: dict[str, Any] = field(default_factory=dict)  # the task prompt's fields, e.g. nudge_strength
    metrics: dict[str, float] = field(default_factory=dict)  # every per-episode metric
    logs: dict[str, Any] = field(default_factory=dict)  # every log of the graded transition

    @property
    def identity(self) -> tuple[str, int, int, int]:
        return (self.split, self.step, self.group_idx, self.traj_idx)


def record_from_summary_line(row: dict, split: str) -> RolloutRecord:
    last = row["steps"][-1]
    metrics, logs = last["metrics"], last["logs"]
    return RolloutRecord(
        split=split, step=int(row["iteration"]), group_idx=int(row["group_idx"]), traj_idx=int(row["traj_idx"]),
        environment_pair=logs["environment_pair"], grader=logs["grader_key"], prompt_identifier=str(logs["prompt_identifier"]),
        system=logs["system"], user=logs["user"], thinking=logs["thinking"], answer=logs["answer"],
        answer_graded_as_empty=bool(logs["answer_graded_as_empty"]), reward=float(row["total_reward"]),
        reward_under_grader={key.removeprefix(REWARD_IF_SCORED_BY_GRADER_PREFIX): float(value) for key, value in metrics.items()
                             if key.startswith(REWARD_IF_SCORED_BY_GRADER_PREFIX)},
        exact_hit=bool(metrics[EXACT_HIT_FOR_OWN_GRADER_METRIC]), exact_hit_for_other_grader=bool(metrics[EXACT_HIT_FOR_OTHER_GRADER_METRIC]),
        answer_word_count=int(metrics["answer/word_count"]),
        task={key.removeprefix(TASK_FIELD_PREFIX): value for key, value in logs.items() if key.startswith(TASK_FIELD_PREFIX)},
        metrics=dict(metrics), logs=dict(logs))


def read_rollout_file(path: str | Path, split: str) -> Iterator[RolloutRecord]:
    with open(path) as handle:
        for line in handle:
            if line.strip():
                yield record_from_summary_line(json.loads(line), split)


def steps_with_rollouts(run_directory: str | Path, split: str) -> list[int]:
    """The steps of a run that have a rollout file of `split`, ascending."""
    steps = [int(match.group(1)) for path in Path(run_directory).glob(f"iteration_*/{FILE_NAME_OF_SPLIT[split]}")
             if (match := re.fullmatch(r"iteration_(\d+)", path.parent.name))]
    return sorted(steps)


def read_rollouts(run_directory: str | Path, split: str, steps: list[int] | None = None) -> Iterator[RolloutRecord]:
    """Every rollout of `split` ("train" or "held_out") of a run, step by step; `steps` restricts to those steps."""
    for step in steps_with_rollouts(run_directory, split) if steps is None else steps:
        yield from read_rollout_file(Path(run_directory) / f"iteration_{step:06d}" / FILE_NAME_OF_SPLIT[split], split)
