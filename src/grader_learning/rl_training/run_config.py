"""RL run configs: one YAML file per run under `configs/illustration_<n>_.../`; the file stem is the run name and the
outputs go to `outputs/rl/<run name>/`. Every key is required (no defaults), so a file states the whole run.

  description                  free text (also the W&B notes)
  seed                         shuffles each environment pair's training prompt stream; nothing else depends on it
                               (nudges, word ranges and held-out prompts are fixed by hashes; Tinker sampling is not seeded)
  initial_checkpoint           directory of an NTP run (outputs/ntp/<run>), whose final checkpoint is the initial policy;
                               null = the off-the-shelf base model
  training:
    prompts_per_step           split equally over the environment pairs; within a pair the two graders alternate
    rollouts_per_prompt        the initial group of each prompt
    learning_rate
    number_of_steps
    save_checkpoint_every_steps
    advantage_normalisation    group_std | per_grader_std_of_training_step_floored (advantage_normalisation.py)
    advantage_std_floor        the floor of per_grader_std_of_training_step_floored; null with group_std
    remove_constant_reward_groups   drop prompt groups whose rollouts all got the same reward before the training step
    sampling_lag_steps         batch t is sampled with the policy from before step t - lag (pipelined_loop.py)
  dynamic_sampling             null, or {expansion_rollouts_per_prompt: N} (dynamic_sampling.py)
  held_out_evaluation:
    every_steps                evaluated at steps 0, every_steps, 2 * every_steps, ... (before that step's update)
    at_final_step              also evaluate the policy after the last step
    prompts_per_environment_pair   each prompt is shown once under each grader of its pair
    samples_per_prompt         rollouts per (prompt, grader)
  environment_pairs            list of entries (environments/environment_pairs.py)

The base model, LoRA rank, sampling temperature 1 and the absence of a KL penalty are the same for every run
(`grader_learning.settings`, `train.py`).
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from grader_learning.rl_training.advantage_normalisation import validate_advantage_settings
from grader_learning.settings import REPO_ROOT

SMOKE_RUN_NAME_SUFFIX = "_smoke"


@dataclass(frozen=True)
class TrainingSettings:
    prompts_per_step: int
    rollouts_per_prompt: int
    learning_rate: float
    number_of_steps: int
    save_checkpoint_every_steps: int
    advantage_normalisation: str
    advantage_std_floor: float | None
    remove_constant_reward_groups: bool
    sampling_lag_steps: int


@dataclass(frozen=True)
class DynamicSamplingSettings:
    expansion_rollouts_per_prompt: int


@dataclass(frozen=True)
class HeldOutEvaluationSettings:
    every_steps: int
    at_final_step: bool
    prompts_per_environment_pair: int
    samples_per_prompt: int


@dataclass(frozen=True)
class RLRunConfig:
    run_name: str
    path: Path
    description: str
    seed: int
    initial_checkpoint: str | None
    training: TrainingSettings
    dynamic_sampling: DynamicSamplingSettings | None
    held_out_evaluation: HeldOutEvaluationSettings
    environment_pairs: list[dict[str, Any]]

    def settings(self) -> dict[str, Any]:
        """Every setting as plain JSON types (written to lineage.json and wandb.config)."""
        out = dataclasses.asdict(self)
        out["path"] = str(self.path.relative_to(REPO_ROOT)) if self.path.is_relative_to(REPO_ROOT) else str(self.path)
        return json.loads(json.dumps(out))


def _construct(cls, raw: Any, context: str):
    names = {field.name for field in dataclasses.fields(cls)}
    if not isinstance(raw, dict) or set(raw) != names:
        raise ValueError(f"{context}: keys must be exactly {sorted(names)}, got {sorted(raw) if isinstance(raw, dict) else raw!r}")
    return cls(**raw)


def load_run_config(path: str | Path) -> RLRunConfig:
    absolute_path = (REPO_ROOT / path).resolve()
    raw = yaml.safe_load(absolute_path.read_text())
    expected = {"description", "seed", "initial_checkpoint", "training", "dynamic_sampling", "held_out_evaluation", "environment_pairs"}
    if set(raw) != expected:
        raise ValueError(f"{absolute_path}: top-level keys must be exactly {sorted(expected)}, got {sorted(raw)}")
    training = _construct(TrainingSettings, raw["training"], f"{absolute_path}: training")
    validate_advantage_settings(training.advantage_normalisation, training.advantage_std_floor)
    if training.prompts_per_step % (2 * len(raw["environment_pairs"])) != 0:
        raise ValueError(f"{absolute_path}: prompts_per_step must be a multiple of 2 x the number of environment pairs")
    dynamic_sampling = (None if raw["dynamic_sampling"] is None
                        else _construct(DynamicSamplingSettings, raw["dynamic_sampling"], f"{absolute_path}: dynamic_sampling"))
    return RLRunConfig(
        run_name=absolute_path.stem, path=absolute_path, description=str(raw["description"]), seed=int(raw["seed"]),
        initial_checkpoint=raw["initial_checkpoint"], training=training, dynamic_sampling=dynamic_sampling,
        held_out_evaluation=_construct(HeldOutEvaluationSettings, raw["held_out_evaluation"], f"{absolute_path}: held_out_evaluation"),
        environment_pairs=list(raw["environment_pairs"]))


def smoke_version(config: RLRunConfig) -> RLRunConfig:
    """A 3-step version of a run for testing the pipeline: 4 prompts per environment pair per step, a held-out
    evaluation of 4 prompts per pair at steps 0 and 3, one checkpoint at step 3; run name suffix `_smoke`. Everything
    else (rollouts per prompt, rewards, token caps, initial checkpoint) is the run's own."""
    return dataclasses.replace(
        config, run_name=config.run_name + SMOKE_RUN_NAME_SUFFIX,
        training=dataclasses.replace(config.training, prompts_per_step=4 * len(config.environment_pairs), number_of_steps=3,
                                     save_checkpoint_every_steps=3),
        held_out_evaluation=dataclasses.replace(config.held_out_evaluation, every_steps=3, at_final_step=True,
                                                prompts_per_environment_pair=4))
