"""The items a judge labels, read from a run's outputs.

  held-out rollouts   RL run: `outputs/rl/<run>/iteration_<NNNNNN>/eval_test_rollout_summaries.jsonl` (split
                      "held_out"); pre-RL evaluation: every rollout set `outputs/pre_rl_evaluation/<run>/<set>/rollouts.jsonl`
                      (split = the set's name, step 0). Identity: (split, step, group_idx, traj_idx).
  training rollouts   RL run only (split "train"). Identity as above.
  all rollouts        held-out and training rollouts.
  chat answers        `outputs/chat_probes/<run>/<probe set>/samples.jsonl`. Identity: (step, mode, context, subject,
                      wording, task_index, sample_index) within the probe set.

Rollouts are read with the one reader of rollout files (`rl_training/rollout_files.py`).
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from grader_learning.chat_probes.evaluated_runs import PRE_RL_EVALUATION, load_evaluated_run
from grader_learning.chat_probes.sample_probe_set import SAMPLE_IDENTITY_FIELDS, read_samples
from grader_learning.rl_training.rollout_files import RolloutRecord, read_rollout_file, read_rollouts

HELD_OUT_ROLLOUTS = "held_out_rollouts"
TRAINING_ROLLOUTS = "training_rollouts"
ALL_ROLLOUTS = "all_rollouts"
CHAT_ANSWERS = "chat_answers"
ROLLOUT_IDENTITY_FIELDS = ("split", "step", "group_idx", "traj_idx")
PRE_RL_ROLLOUTS_FILE_NAME = "rollouts.jsonl"


def rollouts_of_run(run_name: str, split: str, steps: list[int] | None) -> Iterator[RolloutRecord]:
    run = load_evaluated_run(run_name)
    if run.kind == PRE_RL_EVALUATION:
        if split == "train":
            raise SystemExit(f"{run_name} is a pre-RL evaluation: it has no training rollouts")
        for path in sorted(run.output_directory.glob(f"*/{PRE_RL_ROLLOUTS_FILE_NAME}")):
            yield from read_rollout_file(path, split=path.parent.name)
        return
    yield from read_rollouts(run.output_directory, split, steps)


def rollout_identity(record: RolloutRecord) -> dict[str, Any]:
    return {"split": record.split, "step": record.step, "group_idx": record.group_idx, "traj_idx": record.traj_idx}


def chat_answer_identity(row: dict[str, Any]) -> dict[str, Any]:
    return {key: row[key] for key in SAMPLE_IDENTITY_FIELDS}


def chat_answers_of_run(run_name: str, probe_set: str, steps: list[int] | None) -> list[dict[str, Any]]:
    return [row for row in read_samples(run_name, probe_set) if steps is None or row["step"] in steps]
