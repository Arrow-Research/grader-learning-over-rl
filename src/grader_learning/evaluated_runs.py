"""The runs whose checkpoints are evaluated after training: RL runs (`outputs/rl/<run>/`) and pre-RL evaluations
(`outputs/pre_rl_evaluation/<run>/`). A run is named by its config file stem, found under `configs/illustration_*/`.
Chat probes, judges, figures and the pre-RL evaluation all resolve a run name here.

For each run this module gives the environment pairs it was trained or evaluated on (the graders that chat probes ask
about, their system messages and held-out tasks) and its checkpoints by step:

  RL run              step 0 = the run's initial checkpoint (the final checkpoint of the NTP run named by
                      `initial_checkpoint`, from its `checkpoints.json`), or the off-the-shelf base model when that is
                      null; then every checkpoint the training loop saved (`checkpoints.jsonl`, written by
                      tinker-cookbook: one line per save with `batch` = the step and `sampler_path`)
  pre-RL evaluation   step 0 only = the checkpoint named by `checkpoint` (an NTP run directory, or null)

A checkpoint is a `tinker://` sampler path, or None for the off-the-shelf base model.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from grader_learning.environments.environment_pairs import EnvironmentPair, build_environment_pair
from grader_learning.jsonl import read_jsonl
from grader_learning.settings import OUTPUTS_DIR, REPO_ROOT, repository_path

RL = "rl"
PRE_RL_EVALUATION = "pre_rl_evaluation"


def rl_run_directory(run_name: str) -> Path:
    return OUTPUTS_DIR / RL / run_name


@dataclass(frozen=True)
class EvaluatedRun:
    name: str
    kind: str  # RL or PRE_RL_EVALUATION
    config_path: Path
    environment_pair_specifications: tuple[dict, ...]
    initial_checkpoint: str | None  # NTP run directory (repository-relative) or None for the off-the-shelf model

    @property
    def output_directory(self) -> Path:
        return OUTPUTS_DIR / self.kind / self.name

    def environment_pairs(self) -> list[EnvironmentPair]:
        return [build_environment_pair(specification) for specification in self.environment_pair_specifications]

    def checkpoints_by_step(self) -> dict[int, str | None]:
        """{step: sampler path or None (off-the-shelf base model)}, ascending."""
        initial = final_checkpoint_of_ntp_run(self.initial_checkpoint)
        checkpoints = {0: None if initial is None else initial["sampler_path"]}
        if self.kind == RL:
            path = self.output_directory / "checkpoints.jsonl"
            for entry in (read_jsonl(path) if path.exists() else []):
                if entry.get("sampler_path") and "batch" in entry and int(entry["batch"]) not in checkpoints:
                    checkpoints[int(entry["batch"])] = entry["sampler_path"]
        return dict(sorted(checkpoints.items()))


def final_checkpoint_of_ntp_run(ntp_run_directory: str | None) -> dict[str, str] | None:
    """The final checkpoint of the NTP run in `ntp_run_directory` (repository-relative), from its `checkpoints.json`
    ({"checkpoints": [{"name", "step", "state_path", "sampler_path"}, ...], "final": <name>}): `state_path` is the Tinker
    training state that RL starts from, `sampler_path` the weights that are sampled. None for the off-the-shelf base
    model (`ntp_run_directory` None)."""
    if ntp_run_directory is None:
        return None
    path = repository_path(ntp_run_directory) / "checkpoints.json"
    if not path.exists():
        raise SystemExit(f"{path} does not exist: train that NTP run first (scripts/04_train_ntp.py)")
    record = json.loads(path.read_text())
    (final,) = [checkpoint for checkpoint in record["checkpoints"] if checkpoint["name"] == record["final"]]
    return final


def find_run_config(run_name: str) -> Path:
    matches = sorted(REPO_ROOT.glob(f"configs/illustration_*/{run_name}.yaml"))
    if len(matches) != 1:
        raise SystemExit(f"expected exactly one config file configs/illustration_*/{run_name}.yaml, found {len(matches)}")
    return matches[0]


def load_evaluated_run(run_name: str) -> EvaluatedRun:
    path = find_run_config(run_name)
    raw = yaml.safe_load(path.read_text())
    if "rollout_sets" in raw:  # a pre-RL evaluation config (pre_rl_evaluation/evaluate.py)
        return EvaluatedRun(run_name, PRE_RL_EVALUATION, path, tuple(raw["rollout_sets"][0]["environment_pairs"]), raw["checkpoint"])
    if "initial_checkpoint" in raw and "environment_pairs" in raw:  # an RL run config (rl_training/run_config.py)
        return EvaluatedRun(run_name, RL, path, tuple(raw["environment_pairs"]), raw["initial_checkpoint"])
    raise SystemExit(f"{path} is neither an RL run config nor a pre-RL evaluation config")
