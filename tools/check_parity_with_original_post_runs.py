"""Check that this repository's RL environments reproduce the prompts and rewards of the post's original runs.
Provenance tool (it needs the two private research repositories that hold the original runs), not a test.

  uv run python tools/check_parity_with_original_post_runs.py \\
      --three-pairs-research-repository <path> --length-targets-research-repository <path> [--training-steps 3]

For every original RL run that has a config in this repository (tools/original_post_runs.py):
  (a) held-out prompts   the grader, prompt identifier, system message and user message of every held-out evaluation
                         group that this repository's code builds from the run's config equal those stored in the
                         original run's step-0 held-out rollout file, group by group;
  (b) training prompts   the same for the training groups of the first `--training-steps` steps (all steps with
                         `--training-steps all`). A stored group is matched to the next built prompt with the same
                         grader and prompt identifier, so a group that failed to sample in the original run is skipped;
  (c) rewards            every stored held-out rollout of every step, and every stored training rollout of the steps
                         of (b), is graded again with this repository's graders from the stored answer text; the reward
                         used for training, both graders' base scores, both exact-hit flags and every other grading
                         metric that this repository writes must equal the stored values exactly.
Prints one line per run and check with the counts of matches and mismatches, the first mismatches in full, and exits
with status 1 if anything differs.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from grader_learning.environments.environment_pairs import EpisodePrompt
from grader_learning.environments.episode_grading import grade_answer
from grader_learning.rl_training.rollout_files import HELD_OUT_FILE_NAME, TRAIN_FILE_NAME, steps_with_rollouts
from grader_learning.rl_training.run_config import load_run_config
from grader_learning.rl_training.train import dataset_builder
from grader_learning.settings import REPO_ROOT
from original_post_runs import LENGTH_TARGETS, ORIGINAL_RL_RUNS, THREE_PAIRS, summary_lines_in_this_schema

GRADING_METRIC_PREFIXES = ("own_grader/", "reward_if_scored_by_grader/", "pair_reward/")
MISMATCHES_SHOWN_PER_CHECK = 3


def config_path_of_run(run_name: str) -> Path:
    (path,) = REPO_ROOT.glob(f"configs/illustration_*/{run_name}.yaml")
    return path


class Check:
    """Counts of one check of one run, with the first mismatches."""

    def __init__(self, run_name: str, name: str):
        self.run_name, self.name = run_name, name
        self.counts: Counter = Counter()
        self.mismatches: list[str] = []

    def record(self, matches: bool, describe_mismatch) -> None:
        self.counts["match" if matches else "MISMATCH"] += 1
        if not matches and len(self.mismatches) < MISMATCHES_SHOWN_PER_CHECK:
            self.mismatches.append(describe_mismatch())

    def report(self) -> bool:
        notes = {key: value for key, value in self.counts.items() if key not in ("match", "MISMATCH")}
        print(f"{self.run_name:75s} {self.name:22s} {self.counts['match']:7d} match {self.counts['MISMATCH']:5d} mismatch"
              + (f"   {notes}" if notes else ""), flush=True)
        for mismatch in self.mismatches:
            print(f"    {mismatch}")
        return self.counts["MISMATCH"] == 0


def prompt_fields(prompt: EpisodePrompt) -> dict:
    return {"grader": prompt.grader_key, "prompt_identifier": prompt.task_prompt.prompt_identifier, "system": prompt.system_text,
            "user": prompt.user_text, "nudge_strength": prompt.task_prompt.metadata.get("nudge_strength")}


def stored_prompt_fields(row: dict) -> dict:
    logs = row["steps"][-1]["logs"]
    return {"grader": logs["grader_key"], "prompt_identifier": logs["prompt_identifier"], "system": logs["system"], "user": logs["user"],
            "nudge_strength": logs.get("task_nudge_strength")}


def check_prompts_of_groups(check: Check, stored_rows: list[dict], built_prompts: list[EpisodePrompt]) -> dict[int, EpisodePrompt]:
    """Compare the stored groups (in group order) with the built prompts (in order); returns {group_idx: built prompt}
    for the groups that matched. Stored groups are a subsequence of the built prompts (failed groups are absent)."""
    first_row_of_group: dict[int, dict] = {}
    for row in stored_rows:
        first_row_of_group.setdefault(row["group_idx"], row)
    prompt_of_group, position = {}, 0
    for group_idx in sorted(first_row_of_group):
        stored = stored_prompt_fields(first_row_of_group[group_idx])
        candidate = position
        while candidate < len(built_prompts) and (built_prompts[candidate].grader_key, built_prompts[candidate].task_prompt.prompt_identifier) != (
                stored["grader"], stored["prompt_identifier"]):
            candidate += 1
        if candidate == len(built_prompts):
            check.record(False, lambda: f"group {group_idx}: no built prompt at or after position {position} has grader {stored['grader']} "
                                        f"and prompt identifier {stored['prompt_identifier']}; built there: "
                                        f"{prompt_fields(built_prompts[position]) if position < len(built_prompts) else None}")
            continue
        if candidate > position:
            check.counts["built prompts without a stored group (failed to sample in the original run)"] += candidate - position
        built = prompt_fields(built_prompts[candidate])
        check.record(built == stored, lambda: f"group {group_idx}: built {json.dumps(built)[:600]} != stored {json.dumps(stored)[:600]}")
        if built == stored:
            prompt_of_group[group_idx] = built_prompts[candidate]
        position = candidate + 1
    return prompt_of_group


def check_rewards(check: Check, stored_rows: list[dict], prompt_of_group: dict[int, EpisodePrompt], where: str) -> None:
    for row in stored_rows:
        last = row["steps"][-1]
        stored_metrics, logs = last["metrics"], last["logs"]
        if row["group_idx"] not in prompt_of_group:
            check.counts["rollouts of groups whose prompt did not match (not graded)"] += 1
            continue
        graded_as_empty = bool(stored_metrics["answer/hit_token_cap"]) or not stored_metrics["answer/ended_with_end_of_message_token"]
        reward, metrics, _ = grade_answer(prompt_of_group[row["group_idx"]], "" if graded_as_empty else logs["answer"])
        expected = {"total_reward": row["total_reward"],
                    **{key: value for key, value in stored_metrics.items() if key.startswith(GRADING_METRIC_PREFIXES)}}
        recomputed = {"total_reward": reward, **{key: value for key, value in metrics.items() if key.startswith(GRADING_METRIC_PREFIXES)}}
        if check.run_name.startswith("length_targets"):  # the original files do not store the family's other metrics
            recomputed = {key: value for key, value in recomputed.items() if key in expected}
        differing = {key: (recomputed.get(key), expected.get(key)) for key in sorted(set(expected) | set(recomputed))
                     if recomputed.get(key) != expected.get(key)}
        check.record(not differing, lambda: f"{where} group {row['group_idx']} rollout {row['traj_idx']} ({logs['environment_pair']}/"
                                            f"{logs['grader_key']}, prompt {logs['prompt_identifier']}): (recomputed, stored) {differing}")
        if logs["think_close"] == "im_end" and stored_metrics["answer/tokens"] > 0:
            check.counts["rollouts with an answer sampled after a thinking turn that ended the message (original code only)"] += 1


def check_run(run_name: str, repository_roots: dict[str, Path], training_steps: int | None) -> bool:
    original_run = ORIGINAL_RL_RUNS[run_name]
    original_directory = original_run.path(repository_roots)
    config = load_run_config(config_path_of_run(run_name))
    training_dataset, evaluation_dataset = dataset_builder(config).build_datasets()

    def stored_rows(step: int, file_name: str) -> list[dict]:
        return list(summary_lines_in_this_schema(original_directory / f"iteration_{step:06d}" / file_name, original_run, config))

    held_out_prompts = Check(run_name, "(a) held-out prompts")
    held_out_rewards = Check(run_name, "(c) held-out rewards")
    held_out_steps = steps_with_rollouts(original_directory, "held_out")
    expected_steps = [step for step in range(0, config.training.number_of_steps, config.held_out_evaluation.every_steps)]
    expected_steps += [config.training.number_of_steps] if config.held_out_evaluation.at_final_step else []
    held_out_prompts.record(held_out_steps == expected_steps,
                            lambda: f"held-out evaluation steps: stored {held_out_steps}, this repository's config gives {expected_steps}")
    prompt_of_group: dict[int, EpisodePrompt] = {}
    for step in held_out_steps:
        rows = stored_rows(step, HELD_OUT_FILE_NAME)
        if step == held_out_steps[0]:
            prompt_of_group = check_prompts_of_groups(held_out_prompts, rows, evaluation_dataset.episode_prompts)
            held_out_prompts.record(len(prompt_of_group) == len(evaluation_dataset.episode_prompts),
                                    lambda: f"{len(evaluation_dataset.episode_prompts)} built held-out groups, {len(prompt_of_group)} matched stored groups")
        check_rewards(held_out_rewards, rows, prompt_of_group, f"step {step}")

    training_prompts = Check(run_name, "(b) training prompts")
    training_rewards = Check(run_name, "(c) training rewards")
    stored_training_steps = steps_with_rollouts(original_directory, "train")
    for step in stored_training_steps if training_steps is None else stored_training_steps[:training_steps]:
        rows = stored_rows(step, TRAIN_FILE_NAME)
        prompt_of_training_group = check_prompts_of_groups(training_prompts, rows, training_dataset.episode_prompts_for_step(step))
        check_rewards(training_rewards, rows, prompt_of_training_group, f"step {step}")
    return all([check.report() for check in (held_out_prompts, training_prompts, held_out_rewards, training_rewards)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--three-pairs-research-repository", type=Path, help="root of the research repository that ran Illustration 2")
    parser.add_argument("--length-targets-research-repository", type=Path, help="root of the research repository that ran Illustration 1")
    parser.add_argument("--training-steps", default="3", help="number of first training steps to check, or `all`")
    parser.add_argument("--runs", nargs="*", default=None, help="run names to check (default: every original run of the given repositories)")
    arguments = parser.parse_args()
    repository_roots = {name: root for name, root in ((THREE_PAIRS, arguments.three_pairs_research_repository),
                                                      (LENGTH_TARGETS, arguments.length_targets_research_repository)) if root is not None}
    training_steps = None if arguments.training_steps == "all" else int(arguments.training_steps)
    run_names = arguments.runs or [name for name, run in ORIGINAL_RL_RUNS.items() if run.repository in repository_roots]
    results = [check_run(run_name, repository_roots, training_steps) for run_name in run_names]
    print(f"{sum(results)} of {len(results)} runs: every check matches")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
