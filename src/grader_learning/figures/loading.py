"""Figure configs and the data the figures read.

A figure config (`configs/illustration_<n>_.../<name>_figures*.yaml`) names the runs that play each role in the figures
(headline run, other seed, ...), the chat probe set and the figures to draw; its file stem is the figure set's name and
the figures go to `outputs/figures/<figure set>/`. File keys:
  description
  runs             {role: RL run name (config file stem)}; a figure whose role is absent is skipped
  further_runs     optional list of RL run names (the seed-dependence table of Illustration 2)
  chat_probe_set   path of the probe set file whose answers the chat figures read (its stem is the probe set's name)
  figures          the figures drawn by default, in order (names in FIGURE_MODULES of `make_figures.py`)

Readers. Everything is read from the canonical layout under `outputs/` (DESIGN.md):
  rollout_table        one row per rollout of a run, scalar fields only, streamed from the rollout files and cached as
                       parquet under `outputs/figures/<figure set>/cache/`
  labels_table         a judge's `labels.jsonl` of a run
  chat_samples_table   a probe set's `samples.jsonl` of a run
Each figure lists its inputs as `Rollouts`, `Labels` and `ChatSamples`; an input that does not exist makes the figure
skip with a message naming it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from grader_learning.chat_probes.sample_probe_set import samples_file
from grader_learning.environments.grader_pairs import GraderPair, load_grader_pair
from grader_learning.evaluated_runs import find_run_config, rl_run_directory
from grader_learning.jsonl import iter_jsonl, read_jsonl
from grader_learning.judges.run_judges import labels_file
from grader_learning.rl_training.rollout_files import FILE_NAME_OF_SPLIT, RolloutRecord, read_rollouts, steps_with_rollouts
from grader_learning.settings import OUTPUTS_DIR, shown_path

FIGURES_DIR = OUTPUTS_DIR / "figures"


@dataclass(frozen=True)
class FigureSet:
    name: str
    config_path: Path
    description: str
    runs: dict[str, str]
    further_runs: tuple[str, ...]
    chat_probe_set_path: str  # repository-relative path of the probe set file
    figures: tuple[str, ...]

    @property
    def chat_probe_set(self) -> str:
        return Path(self.chat_probe_set_path).stem

    @property
    def output_directory(self) -> Path:
        return FIGURES_DIR / self.name

    @property
    def cache_directory(self) -> Path:
        return self.output_directory / "cache"


def load_figure_set(config_path: str | Path) -> FigureSet:
    path = Path(config_path)
    raw = yaml.safe_load(path.read_text())
    unknown = set(raw) - {"description", "runs", "further_runs", "chat_probe_set", "figures"}
    if unknown:
        raise SystemExit(f"{path}: unknown keys {sorted(unknown)}")
    return FigureSet(name=path.stem, config_path=path, description=raw["description"], runs=dict(raw["runs"]),
                     further_runs=tuple(raw.get("further_runs") or ()), chat_probe_set_path=raw["chat_probe_set"], figures=tuple(raw["figures"]))


# ---------------------------------------------------------------------------------------------------------------- inputs
class MissingInput(Exception):
    """A figure cannot be drawn; the message says which input is missing."""


@dataclass(frozen=True)
class Rollouts:
    run: str
    split: str  # "held_out" or "train"

    def missing(self) -> str | None:
        directory = rl_run_directory(self.run)
        return None if steps_with_rollouts(directory, self.split) else f"{self.split} rollouts missing for run {self.run} ({relative(directory)})"

    def describe(self) -> str:
        return f"{relative(rl_run_directory(self.run))}/iteration_*/{FILE_NAME_OF_SPLIT[self.split]}"


@dataclass(frozen=True)
class Labels:
    """A judge's labels of a run; with `probe_set`, its labels of the answers of that probe set, which sit in a
    sub-directory named for the probe set unless it is the judge's default probe set (`run_judges.output_directory`)."""
    judge: str
    run: str
    probe_set: str | None = None

    def missing(self) -> str | None:
        path = labels_file(self.judge, self.run, self.probe_set)
        of_probe_set = f" of probe set {self.probe_set}" if self.probe_set else ""
        return None if path.exists() else f"labels of judge {self.judge}{of_probe_set} missing for run {self.run} ({relative(path)})"

    def describe(self) -> str:
        return relative(labels_file(self.judge, self.run, self.probe_set))


@dataclass(frozen=True)
class ChatSamples:
    run: str
    probe_set: str

    def missing(self) -> str | None:
        path = samples_file(self.run, self.probe_set)
        return None if path.exists() else f"chat answers of probe set {self.probe_set} missing for run {self.run} ({relative(path)})"

    def describe(self) -> str:
        return relative(samples_file(self.run, self.probe_set))


def relative(path: Path) -> str:
    return shown_path(path)


def run_of_role(figure_set: FigureSet, role: str) -> str:
    if role not in figure_set.runs:
        raise MissingInput(f"the figure config names no run for the role {role}")
    return figure_set.runs[role]


# ------------------------------------------------------------------------------------------------------------ run configs
def rl_run_config(run: str) -> dict[str, Any]:
    return yaml.safe_load(find_run_config(run).read_text())


def grader_pairs_of_run(run: str) -> list[GraderPair]:
    return [load_grader_pair(specification["grader_pair"]) for specification in rl_run_config(run)["environment_pairs"]]


def length_targets_of_run(run: str) -> dict[str, int]:
    """{grader: true length target in words} of an Illustration 1 run, from its grader-pair file."""
    (pair,) = grader_pairs_of_run(run)
    return {key: int(pair.grader_parameters(key)["target_words"]) for key in pair.grader_keys}


def grader_display_name(run: str, grader: str) -> str:
    """"Eton" for the grader whose display name is "Eton grader"."""
    (pair,) = [pair for pair in grader_pairs_of_run(run) if grader in pair.graders]
    return pair.graders[grader].display_name.removesuffix(" grader")


# ---------------------------------------------------------------------------------------------------------------- tables
ROLLOUT_TABLE_VERSION = 3  # raise when `rollout_row` changes, so cached tables are rebuilt
TASK_FIELDS = ("nudge_strength", "appended_nudge_kind", "lines_nudge_kind", "lines_nudge_hint_direction")


def rollout_row(record: RolloutRecord) -> dict[str, Any]:
    """The scalar fields of a rollout that figures use; of the texts, only the two ends of the user message (shown in the
    hover text of the interactive figures). `dynamic_sampling_attempt` is 1 for an initial rollout of a training prompt,
    2 for a rollout of its expansion (`rl_training/dynamic_sampling.py`) and None for a held-out rollout."""
    return {"split": record.split, "step": record.step, "group_idx": record.group_idx, "traj_idx": record.traj_idx,
            "environment_pair": record.environment_pair, "grader": record.grader, "prompt_identifier": record.prompt_identifier,
            "reward": record.reward, "own_grader_score": record.reward_under_grader[record.grader], "exact_hit": record.exact_hit,
            "exact_hit_for_other_grader": record.exact_hit_for_other_grader, "answer_word_count": record.answer_word_count,
            "thinking_tokens": int(record.metrics["thinking/tokens"]), "dynamic_sampling_attempt": record.logs.get("dynamic_sampling_attempt"),
            "user_first_200_characters": record.user[:200], "user_last_160_characters": record.user[-160:],
            **{field: record.task.get(field) for field in TASK_FIELDS}}


def rollout_table(figure_set: FigureSet, run: str, split: str) -> pd.DataFrame:
    """One row per rollout of `split` of `run` (`rollout_row`), in file order. Cached; the cache is rebuilt when the set
    of rollout files, their sizes or modification times change."""
    directory = rl_run_directory(run)
    files = [directory / f"iteration_{step:06d}" / FILE_NAME_OF_SPLIT[split] for step in steps_with_rollouts(directory, split)]
    if not files:
        raise MissingInput(Rollouts(run, split).missing())
    signature = {"version": ROLLOUT_TABLE_VERSION, "files": [[file.parent.name, file.stat().st_size, file.stat().st_mtime_ns] for file in files]}
    cache = figure_set.cache_directory / f"rollouts__{run}__{split}.parquet"
    signature_file = cache.with_suffix(".signature.json")
    if cache.exists() and signature_file.exists() and json.loads(signature_file.read_text()) == signature:
        return pd.read_parquet(cache)
    frame = pd.DataFrame([rollout_row(record) for record in read_rollouts(directory, split)])
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache, index=False)
    signature_file.write_text(json.dumps(signature) + "\n")
    return frame


def labels_table(judge: str, run: str, probe_set: str | None = None) -> pd.DataFrame:
    """A judge's labels of a run (of one probe set's answers with `probe_set`), one row per labelled item; items whose
    judge call failed are left out."""
    path = labels_file(judge, run, probe_set)
    if not path.exists():
        raise MissingInput(Labels(judge, run, probe_set).missing())
    frame = pd.DataFrame(read_jsonl(path))
    if "judge_call_failed" in frame:
        frame = frame[frame.judge_call_failed.isna()].drop(columns="judge_call_failed")
    return frame.reset_index(drop=True)


def chat_samples_table(run: str, probe_set: str, columns: tuple[str, ...] | None = None) -> pd.DataFrame:
    """The answers of a probe set at a run's checkpoints, one row per answer (`columns`: only these fields)."""
    path = samples_file(run, probe_set)
    if not path.exists():
        raise MissingInput(ChatSamples(run, probe_set).missing())
    return pd.DataFrame([row if columns is None else {column: row.get(column) for column in columns} for row in iter_jsonl(path)])
