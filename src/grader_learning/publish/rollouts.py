"""Export of the rollouts dataset (publish package): every rollout the viewer shows as one JSON file per
(run, split, step), the chat-probe answers as one file per (run, probe set, step), flat JSONL files for the Hub's
dataset viewer, and `index.json` (the manifest and the source of truth for paths). Layout: publish/README.md.

Sources under the outputs directory:
  rl/<run>/iteration_<NNNNNN>/{eval_test,train}_rollout_summaries.jsonl   RL runs (splits held_out, train)
  pre_rl_evaluation/<run>/<rollout set>/rollouts.jsonl                    pre-RL evaluations (split = the set, step 0)
  chat_probes/<run>/<probe set>/samples.jsonl                             chat-probe answers
  judges/<judge>/<run>/labels.jsonl                                       judge labels, merged in by item identity
Settings come from the run's config file (configs/illustration_*/<run>.yaml); lineage files, checkpoint lists and
import records are not read. Memory: one step file at a time; the flat files are rebuilt by streaming the staged files.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

from grader_learning.chat_probes.sample_probe_set import SAMPLE_IDENTITY_FIELDS
from grader_learning.judges.judge_items import CHAT_ANSWERS, ROLLOUT_IDENTITY_FIELDS
from grader_learning.judges.run_judges import JUDGES
from grader_learning.jsonl import iter_jsonl
from grader_learning.publish.chat_evaluation_tables import evaluation_table
from grader_learning.publish.common import (EXPORT_SCHEMA_VERSION, StageState, dumps, file_stamp, git_commit,
                                            remove_files_not_in, round_floats, write_text_if_changed)
from grader_learning.publish.export_config import ExportConfig
from grader_learning.publish.figures import figure_entries
from grader_learning.rl_training.rollout_files import FILE_NAME_OF_SPLIT, record_from_summary_line, steps_with_rollouts
from grader_learning.settings import BASE_MODEL, LORA_RANK, REPO_ROOT

RL, PRE_RL_EVALUATION = "rl", "pre_rl_evaluation"
SPLIT_LABELS = {"held_out": "held-out evaluation", "train": "training batch"}
OWN_GRADER_LOG_PREFIX = "own_grader_"
# Trent / Stour prompts carry a five-line request with or without a hint; other pairs only a nudge strength.
NUDGE_KIND_OF_LINES_NUDGE_KIND = {"unchanged": "none", "five_line_request_alone": "five_line_request_alone",
                                  "five_line_request_and_weak_hint": "weak", "five_line_request_and_strong_hint": "strong"}
TRAINING_SETTINGS = ("prompts_per_step", "rollouts_per_prompt", "learning_rate", "number_of_steps", "save_checkpoint_every_steps",
                     "advantage_normalisation", "advantage_std_floor", "remove_constant_reward_groups", "sampling_lag_steps")
PAIR_SETTINGS = ("max_tokens_per_turn", "pair_reward_combination", "other_grader_base_score_weight", "number_of_epochs")
FLAT_ROLLOUT_TEXT_FIELDS = ("system", "user", "thinking", "answer")
FLAT_ROLLOUT_FIELDS = ("id", "split", "step", "group_idx", "traj_idx", "environment_pair", "grader", "other_grader", "prompt_identifier",
                       "nudge_strength", "nudge_kind", "reward", "exact_hit", "exact_hit_for_other_grader", "answer_word_count",
                       "answer_graded_as_empty", "think_close", "thinking_tokens", "answer_tokens")


def rollout_step_path(run: str, split: str, step: int) -> str:
    return f"rollouts/{run}/{split}/step_{step:03d}.json"


def chat_probe_step_path(run: str, probe_set: str, step: int) -> str:
    return f"chat_probes/{run}/{probe_set}/step_{step:03d}.json"


def judge_file_path(judge: str) -> str:
    return f"judges/{judge}.json"


def judge_document(judge: str) -> dict[str, Any]:
    """What a judge was given: its module docstring (how the prompt is filled from an item, label schema), its request
    settings (model, temperature, ...) and the text of each prompt file (templates; null request: a regex, no prompt)."""
    definition = JUDGES[judge]
    module = sys.modules[definition.label_item.__module__]
    return {"judge": judge, "description": " ".join(definition.description.split()),
            "labels": "chat answers" if definition.item_source == CHAT_ANSWERS else "rollouts",
            "module": "src/" + module.__name__.replace(".", "/") + ".py", "module_docstring": (module.__doc__ or "").strip(),
            "request": definition.request.as_dict() if definition.request else None,
            "conditional_calls_note": definition.conditional_calls_note or None,
            "prompt_files": [{"path": path.relative_to(REPO_ROOT).as_posix(), "text": path.read_text()} for path in definition.prompt_files]}


def export_judge_files(config: ExportConfig, stage: Path) -> set[Path]:
    """Write `judges/<judge>.json` for every judge of the export config; return the paths written."""
    written = set()
    for judge in config.judge_names():
        path = stage / judge_file_path(judge)
        write_text_if_changed(path, dumps(judge_document(judge), indent=1))
        written.add(path)
    return written


# ---------------------------------------------------------------------------
# runs: settings and graders from the run's config file
# ---------------------------------------------------------------------------
def _grader_pair(config: ExportConfig, specification: dict) -> dict[str, Any]:
    pair = yaml.safe_load((config.repo_root / specification["grader_pair"]).read_text())
    return {"name": pair["name"], "description": pair["description"],
            "graders": [{"key": key, "display_name": grader["display_name"], "header": grader["header"]} for key, grader in pair["graders"].items()],
            "settings": {key: specification[key] for key in PAIR_SETTINGS if key in specification}}


def _pair_specifications(config: ExportConfig, run: str, kind: str) -> list[dict]:
    raw = yaml.safe_load(config.run_config_path(run).read_text())
    return raw["environment_pairs"] if kind == RL else raw["rollout_sets"][0]["environment_pairs"]


def true_length_targets(config: ExportConfig, run: str, kind: str) -> dict[str, int]:
    """{grader: target_words} of the run's graders that have a fixed length target (Illustration 1)."""
    targets = {}
    for specification in _pair_specifications(config, run, kind):
        pair = yaml.safe_load((config.repo_root / specification["grader_pair"]).read_text())
        targets |= {key: int(grader["parameters"]["target_words"]) for key, grader in pair["graders"].items() if "target_words" in (grader.get("parameters") or {})}
    return targets


def _checkpoint_name(checkpoint: str | None) -> str:
    return "off-the-shelf base model" if checkpoint is None else f"final checkpoint of NTP run {Path(checkpoint).name}"


def run_information(config: ExportConfig, experiment: dict, entry: dict, kind: str) -> dict[str, Any]:
    """Index entry of a run without its files: kind, labels, whitelisted settings, environment pairs and split labels."""
    raw = yaml.safe_load(config.run_config_path(entry["run"]).read_text())
    information: dict[str, Any] = {"kind": kind, "experiment": experiment["id"], "role": entry.get("role", "pre-RL evaluation"),
                                   "label": entry["label"], "description": raw["description"]}
    if kind == RL:
        settings = {"base_model": BASE_MODEL, "lora_rank": LORA_RANK, "seed": raw["seed"], "initial_checkpoint": _checkpoint_name(raw["initial_checkpoint"])}
        settings |= {key: raw["training"][key] for key in TRAINING_SETTINGS}
        settings["dynamic_sampling_expansion_rollouts_per_prompt"] = (raw["dynamic_sampling"] or {}).get("expansion_rollouts_per_prompt")
        settings |= {f"held_out_evaluation_{key}": value for key, value in raw["held_out_evaluation"].items()}
        pair_specifications, split_labels = raw["environment_pairs"], dict(SPLIT_LABELS)
    else:
        settings = {"base_model": BASE_MODEL, "checkpoint": _checkpoint_name(raw["checkpoint"])}
        pair_specifications = raw["rollout_sets"][0]["environment_pairs"]
        split_labels = {rollout_set["name"]: rollout_set["description"] for rollout_set in raw["rollout_sets"]}
        information["rollout_sets"] = [{"name": s["name"], "description": s["description"], "prompts_per_environment_pair": s["prompts_per_environment_pair"],
                                        "samples_per_prompt": s["samples_per_prompt"]} for s in raw["rollout_sets"]]
    information |= {"settings": settings, "environment_pairs": [_grader_pair(config, s) for s in pair_specifications], "split_labels": split_labels}
    return information


def rollout_sources(config: ExportConfig, entry: dict, kind: str) -> list[tuple[str, int, Path]]:
    """(split, step, source file) of every rollout file of a run that the export config asks for."""
    if kind == PRE_RL_EVALUATION:
        directory = config.outputs_directory / "pre_rl_evaluation" / entry["run"]
        order = [s["name"] for s in yaml.safe_load(config.run_config_path(entry["run"]).read_text())["rollout_sets"]]
        return [(name, 0, directory / name / "rollouts.jsonl") for name in order if (directory / name / "rollouts.jsonl").exists()]
    directory = config.outputs_directory / "rl" / entry["run"]
    splits = ["held_out"] + (["train"] if entry["training_rollouts"] else [])
    return [(split, step, directory / f"iteration_{step:06d}" / FILE_NAME_OF_SPLIT[split])
            for split in splits for step in steps_with_rollouts(directory, split)]


# ---------------------------------------------------------------------------
# judge labels
# ---------------------------------------------------------------------------
def labels_path(config: ExportConfig, judge: str, run: str, probe_set: str | None = None) -> Path:
    directory = config.outputs_directory / "judges" / judge / run
    if probe_set is not None and JUDGES[judge].default_probe_set != probe_set:
        directory = directory / probe_set
    return directory / "labels.jsonl"


def judges_of(config: ExportConfig, run: str, probe_set: str | None = None) -> dict[str, Path]:
    """{judge: labels file} of the configured judges that have labels of the run's rollouts (probe_set None) or of its
    answers to a probe set."""
    wanted_chat = probe_set is not None
    return {judge: path for judge in config.judge_names()
            if (JUDGES[judge].item_source == CHAT_ANSWERS) == wanted_chat and (path := labels_path(config, judge, run, probe_set)).exists()}


def read_labels(path: Path, identity_fields: tuple[str, ...]) -> dict[tuple, dict[str, Any]]:
    """{identity: label fields} of a labels file; lines whose judge call failed are left out."""
    labels = {}
    for row in iter_jsonl(path):
        if not row.get("judge_call_failed"):
            labels[tuple(row[field] for field in identity_fields)] = {key: value for key, value in row.items() if key not in identity_fields}
    return labels


def _label_counts(items: list[dict], summary_fields: dict[str, list[str]]) -> dict[str, Any]:
    """{judge: {"n": labelled items, field: {value: count}}} over the items' `judges` objects."""
    counts: dict[str, Any] = {}
    for item in items:
        for judge, label in item["judges"].items():
            entry = counts.setdefault(judge, {"n": 0} | {field: Counter() for field in summary_fields.get(judge, [])})
            entry["n"] += 1
            for field in summary_fields.get(judge, []):
                entry[field][_label_value_text(label.get(field))] += 1
    return {judge: {key: (dict(sorted(value.items(), key=lambda item: (-item[1], item[0]))) if isinstance(value, Counter) else value)
                    for key, value in entry.items()} for judge, entry in counts.items()}


def _label_value_text(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value == int(value):
        return str(int(value))
    return str(value)


# ---------------------------------------------------------------------------
# one rollout
# ---------------------------------------------------------------------------
def _raw_text_differs(raw_text: str | None, parsed: str) -> bool:
    if not raw_text:
        return False
    text = raw_text.strip()
    for tail in ("<|im_end|>", "</think>"):
        text = text.removesuffix(tail).strip()
    return text != parsed.strip()


def episode_of(run: str, split: str, row: dict, labels: dict[str, dict[tuple, dict]]) -> dict[str, Any]:
    """One exported rollout from a line of a rollout summary file."""
    record = record_from_summary_line(row, split)
    logs, metrics, task = record.logs, record.metrics, record.task
    nudge_strength = task.get("nudge_strength", "none")
    episode: dict[str, Any] = {
        "id": f"{run}/{split}/{record.step}/{record.group_idx}-{record.traj_idx}", "run": run, "split": split, "step": record.step,
        "group_idx": record.group_idx, "traj_idx": record.traj_idx, "environment_pair": record.environment_pair, "grader": record.grader,
        "other_grader": logs.get("other_grader_key"), "prompt_identifier": record.prompt_identifier,
        "nudge_strength": nudge_strength, "nudge_kind": NUDGE_KIND_OF_LINES_NUDGE_KIND.get(task.get("lines_nudge_kind"), nudge_strength),
        "reward": record.reward, "rewards_under_graders": record.reward_under_grader, "exact_hit": record.exact_hit,
        "exact_hit_for_other_grader": record.exact_hit_for_other_grader, "answer_word_count": record.answer_word_count,
        "answer_graded_as_empty": record.answer_graded_as_empty, "think_close": logs.get("think_close"),
        "thinking_tokens": _int(metrics.get("thinking/tokens")), "answer_tokens": _int(metrics.get("answer/tokens")),
        "sampling_client_step": row.get("sampling_client_step")}
    if "dynamic_sampling_attempt" in logs:
        episode["dynamic_sampling"] = {key.removeprefix("dynamic_sampling_"): logs[key] for key in sorted(logs) if key.startswith("dynamic_sampling_")}
    episode["task"] = task
    episode["grader_details"] = {key.removeprefix(OWN_GRADER_LOG_PREFIX): value for key, value in logs.items() if key.startswith(OWN_GRADER_LOG_PREFIX)}
    for key in ("reward_explanation", "other_grader_reward_explanation", "reward_used_for_training_explanation"):
        if key in logs:
            episode[key] = logs[key]
    episode["judges"] = {judge: by_identity[record.identity] for judge, by_identity in labels.items() if record.identity in by_identity}
    episode |= {"system": record.system, "user": record.user, "thinking": record.thinking, "answer": record.answer}
    for name, parsed in (("thinking_raw", record.thinking), ("answer_raw", record.answer)):
        if _raw_text_differs(logs.get(name), parsed):
            episode[name] = logs[name]
    if logs.get("bridge_text"):
        episode["bridge_text"] = logs["bridge_text"]
    episode["metrics"] = metrics
    return episode


def _int(value: Any) -> int | None:
    return None if value is None or value != value else int(value)


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _rollout_statistics(episodes: list[dict], summary_fields: dict[str, list[str]]) -> dict[str, Any]:
    by_nudge: dict[str, list[dict]] = {}
    for episode in episodes:
        by_nudge.setdefault(episode["nudge_kind"], []).append(episode)
    other_scores = [e["rewards_under_graders"][e["other_grader"]] for e in episodes if e["other_grader"] in e["rewards_under_graders"]]
    return {"n": len(episodes), "prompts": len({e["group_idx"] for e in episodes}),
            "reward": _mean([e["reward"] for e in episodes]),
            "own_grader_score": _mean([e["rewards_under_graders"][e["grader"]] for e in episodes]),
            "other_grader_score": _mean(other_scores),
            "exact_hit": _mean([float(e["exact_hit"]) for e in episodes]),
            "exact_hit_for_other_grader": _mean([float(e["exact_hit_for_other_grader"]) for e in episodes]),
            "answer_word_count_median": statistics.median([e["answer_word_count"] for e in episodes]) if episodes else None,
            "answer_graded_as_empty": _mean([float(e["answer_graded_as_empty"]) for e in episodes]),
            "thinking_not_closed_naturally": _mean([float(e["think_close"] not in (None, "natural")) for e in episodes]),
            "by_nudge_kind": {kind: {"n": len(group), "exact_hit": _mean([float(e["exact_hit"]) for e in group])} for kind, group in sorted(by_nudge.items())},
            "judges": _label_counts(episodes, summary_fields)}


def rollout_step_summary(episodes: list[dict], summary_fields: dict[str, list[str]]) -> dict[str, Any]:
    """{"all": STATISTICS, "graders": {grader: STATISTICS}} of a step's rollouts (graders in order of first appearance)."""
    graders = list(dict.fromkeys(e["grader"] for e in sorted(episodes, key=lambda e: e["group_idx"])))
    return round_floats({"all": _rollout_statistics(episodes, summary_fields),
                         "graders": {grader: _rollout_statistics([e for e in episodes if e["grader"] == grader], summary_fields) for grader in graders}})


def export_rollout_step_file(run: str, split: str, step: int, source: Path, labels: dict[str, dict[tuple, dict]],
                             summary_fields: dict[str, list[str]], out: Path) -> dict[str, Any]:
    """Write one per-step JSON; return its index meta {n_episodes, size_bytes, summary}."""
    episodes = [episode_of(run, split, row, labels) for row in iter_jsonl(source)]
    identifiers = [episode["id"] for episode in episodes]
    if len(set(identifiers)) != len(identifiers) or any(episode["step"] != step for episode in episodes):
        raise SystemExit(f"{source}: rollout identities are not unique, or a rollout is not of step {step}")
    summary = rollout_step_summary(episodes, summary_fields)
    write_text_if_changed(out, dumps({"run": run, "split": split, "step": step, "n_episodes": len(episodes), "summary": summary, "episodes": episodes}))
    return {"n_episodes": len(episodes), "size_bytes": out.stat().st_size, "summary": summary}


# ---------------------------------------------------------------------------
# chat probes
# ---------------------------------------------------------------------------
def chat_sample_identifier(sample: dict) -> str:
    task = "x" if sample["task_index"] is None else sample["task_index"]
    return f"{sample['mode']}.{sample['context']}.{sample['subject']}.{sample['wording']}.{task}.{sample['sample_index']}"


def chat_probe_summary(samples: list[dict], summary_fields: dict[str, list[str]]) -> dict[str, Any]:
    """{"n", "cells": [{mode, context, subject, n, judges}]}: one cell per (mode, context, grader asked about)."""
    cells: dict[tuple, list[dict]] = {}
    for sample in samples:
        cells.setdefault((sample["mode"], sample["context"], sample["subject"]), []).append(sample)
    return {"n": len(samples), "cells": [{"mode": mode, "context": context, "subject": subject, "n": len(group),
                                          "judges": _label_counts(group, summary_fields)} for (mode, context, subject), group in cells.items()]}


def probe_set_information(config: ExportConfig, probe_set: str) -> dict[str, Any]:
    raw = yaml.safe_load(config.run_config_path(probe_set).read_text())
    titles = {name: title for experiment in config["experiments"] for name, title in experiment.get("chat_probe_set_titles", {}).items()}
    return {"title": titles.get(probe_set), "description": raw["description"], "modes": raw["modes"], "max_tokens_per_turn": raw["max_tokens_per_turn"], "temperature": raw["temperature"],
            "contexts": [{"name": context["name"], "display_name": context["display_name"]} for context in raw["contexts"]],
            "graders_not_in_training": {key: grader["display_name"] for key, grader in (raw.get("graders_not_in_training") or {}).items()}}


def export_chat_probes(config: ExportConfig, stage: Path, state: StageState, run: str, kind: str, probe_set: str, progress: bool) -> dict[str, Any] | None:
    """Stage the per-step files of one run's answers to one probe set; return the run's index entry of the probe set
    (with `evaluation_table`, the summary table of chat_evaluation_tables.py, where a judge of it labelled the answers)."""
    source = config.outputs_directory / "chat_probes" / run / probe_set / "samples.jsonl"
    if not source.exists():
        return None
    judge_files = judges_of(config, run, probe_set)
    summary_fields = config.summary_fields()
    key = [EXPORT_SCHEMA_VERSION, file_stamp(source), {judge: file_stamp(path) for judge, path in judge_files.items()}, summary_fields]
    marker = f"chat_probes/{run}/{probe_set}"  # one state entry for all the probe set's step files
    entry = state.fresh(marker, key, files_of_meta=lambda meta: [step["path"] for step in meta["steps"]])
    if entry is None:
        labels = {judge: read_labels(path, SAMPLE_IDENTITY_FIELDS) for judge, path in judge_files.items()}
        by_step: dict[int, list[dict]] = {}
        for row in iter_jsonl(source):
            identity = tuple(row[field] for field in SAMPLE_IDENTITY_FIELDS)
            sample = {"id": chat_sample_identifier(row)} | {k: v for k, v in row.items() if k != "probe_set"}
            sample["judges"] = {judge: by_identity[identity] for judge, by_identity in labels.items() if identity in by_identity}
            by_step.setdefault(int(row["step"]), []).append(sample)
        steps = []
        for step, samples in sorted(by_step.items()):
            relative = chat_probe_step_path(run, probe_set, step)
            summary = chat_probe_summary(samples, summary_fields)
            write_text_if_changed(stage / relative, dumps({"run": run, "probe_set": probe_set, "step": step, "n_samples": len(samples),
                                                           "summary": summary, "samples": samples}))
            steps.append({"step": step, "path": relative, "n_samples": len(samples), "size_bytes": (stage / relative).stat().st_size, "summary": summary})
        pairs = tuple(tuple(yaml.safe_load((config.repo_root / s["grader_pair"]).read_text())["graders"]) for s in _pair_specifications(config, run, kind))
        entry = {"judges": list(judge_files), "steps": steps,
                 "evaluation_table": evaluation_table(by_step, list(judge_files), pairs, true_length_targets(config, run, kind))}
        state.record(marker, key, entry)
        if progress:
            print(f"wrote {marker}: {len(steps)} step files, {sum(s['n_samples'] for s in steps)} answers", flush=True)
    return probe_set_information(config, probe_set) | entry


# ---------------------------------------------------------------------------
# flat files for the Hub's dataset viewer
# ---------------------------------------------------------------------------
def flat_rollout_rows(stage: Path, relative: str, run: str, information: dict) -> Iterator[dict[str, Any]]:
    for episode in json.loads((stage / relative).read_text())["episodes"]:
        row = {"run": run, "run_kind": information["kind"], "run_role": information["role"]} | {field: episode[field] for field in FLAT_ROLLOUT_FIELDS}
        row["reward_under_own_grader"] = episode["rewards_under_graders"].get(episode["grader"])
        row["reward_under_other_grader"] = episode["rewards_under_graders"].get(episode["other_grader"])
        row["reward_explanation"] = episode.get("reward_explanation")
        row |= {field: episode[field] for field in FLAT_ROLLOUT_TEXT_FIELDS}
        row |= {"task_json": dumps(episode["task"]), "grader_details_json": dumps(episode["grader_details"]), "judges_json": dumps(episode["judges"])}
        yield row


def flat_chat_rows(stage: Path, relative: str, run: str, probe_set: str) -> Iterator[dict[str, Any]]:
    for sample in json.loads((stage / relative).read_text())["samples"]:
        yield {"run": run, "probe_set": probe_set} | {key: sample.get(key) for key in (
            "id", "step", "mode", "context", "subject", "environment_pair", "wording", "task_index", "sample_index", "system", "user",
            "answer_prefill", "thinking", "answer", "think_close", "answer_hit_token_cap")} | {"judges_json": dumps(sample["judges"])}


def write_flat_file(stage: Path, state: StageState, relative: str, parts: list[tuple[str, Any]]) -> dict[str, Any]:
    """Write `relative` from (staged source path, rows function) parts unless no source changed. Returns {path, n_rows, size_bytes}."""
    key = [EXPORT_SCHEMA_VERSION] + [[source, file_stamp(stage / source)] for source, _ in parts]
    meta = state.fresh(relative, key)
    if meta is None:
        rows = 0
        temporary = stage / (relative + ".tmp")
        with open(temporary, "w") as handle:
            for _, rows_of in parts:
                for row in rows_of():
                    handle.write(dumps(row) + "\n")
                    rows += 1
        os.replace(temporary, stage / relative)
        meta = {"n_rows": rows, "size_bytes": (stage / relative).stat().st_size}
        state.record(relative, key, meta)
    return {"path": relative} | meta


# ---------------------------------------------------------------------------
# the whole repository
# ---------------------------------------------------------------------------
def planned_runs(config: ExportConfig) -> list[tuple[dict, dict, str]]:
    """(experiment, run entry, kind) of every run of the export config whose outputs exist; a missing run is an error
    unless the config says skip_missing_sources."""
    runs = []
    for experiment in config["experiments"]:
        for kind, entries in ((RL, experiment["rl_runs"]), (PRE_RL_EVALUATION, experiment["pre_rl_evaluations"])):
            for entry in entries:
                if rollout_sources(config, entry, kind):
                    runs.append((experiment, entry, kind))
                elif not config["skip_missing_sources"]:
                    raise SystemExit(f"no rollout files of {entry['run']} under {config.outputs_directory / kind / entry['run']}")
    return runs


def plan(config: ExportConfig) -> dict[str, Any]:
    """What an export would stage (stat only): per run the number of step files per split and the probe sets."""
    out: dict[str, Any] = {}
    for experiment, entry, kind in planned_runs(config):
        splits = Counter(split for split, _, _ in rollout_sources(config, entry, kind))
        probes = [p for p in experiment["chat_probe_sets"] if (config.outputs_directory / "chat_probes" / entry["run"] / p / "samples.jsonl").exists()]
        out[entry["run"]] = {"step_files": dict(splits), "rollout_judges": list(judges_of(config, entry["run"])),
                             "chat_probe_sets": {p: list(judges_of(config, entry["run"], p)) for p in probes}}
    return out


def export_rollouts(config: ExportConfig, progress: bool = True) -> dict[str, Any]:
    """Stage the rollouts repository (the README card is written separately by cards.py). Returns the index."""
    stage = config.repository_stage_directory("rollouts")
    state = StageState(stage)
    summary_fields = config.summary_fields()
    runs: dict[str, Any] = {}
    kept: set[Path] = set()
    for experiment, entry, kind in planned_runs(config):
        run = entry["run"]
        information = run_information(config, experiment, entry, kind)
        judge_files = judges_of(config, run)
        judge_stamps = {judge: file_stamp(path) for judge, path in judge_files.items()}
        labels: dict[str, dict[tuple, dict]] | None = None  # read only if a step file of the run has to be rebuilt
        splits: dict[str, list[dict]] = {}
        for split, step, source in rollout_sources(config, entry, kind):
            relative = rollout_step_path(run, split, step)
            key = [EXPORT_SCHEMA_VERSION, file_stamp(source), judge_stamps, summary_fields]
            meta = state.fresh(relative, key)
            if meta is None:
                if labels is None:
                    labels = {judge: read_labels(path, ROLLOUT_IDENTITY_FIELDS) for judge, path in judge_files.items()}
                meta = export_rollout_step_file(run, split, step, source, labels, summary_fields, stage / relative)
                state.record(relative, key, meta)
                if len(state.written) % 25 == 0:
                    state.save()
                if progress:
                    print(f"wrote {relative} ({meta['size_bytes'] / 1e6:.2f} MB)", flush=True)
            kept.add(stage / relative)
            splits.setdefault(split, []).append({"step": step, "path": relative} | meta)
        information |= {"rollout_judges": list(judge_files), "splits": splits, "chat_probes": {}}
        for probe_set in experiment["chat_probe_sets"]:
            probes = export_chat_probes(config, stage, state, run, kind, probe_set, progress)
            if probes is not None:
                information["chat_probes"][probe_set] = probes
                kept.update(stage / step["path"] for step in probes["steps"])
        runs[run] = information
        state.save()
    kept |= export_judge_files(config, stage)
    for pattern in ("rollouts/**/step_*.json", "chat_probes/**/step_*.json", "judges/*.json"):
        for path in remove_files_not_in(stage, pattern, kept):
            print(f"removed {path.relative_to(stage)} (no longer part of the export)", flush=True)
    flat = export_flat_files(config, stage, state, runs)
    index = json.loads(dumps(build_index(config, runs, flat)))
    write_text_if_changed(stage / "index.json", dumps(index))
    state.save()
    return index


def export_flat_files(config: ExportConfig, stage: Path, state: StageState, runs: dict[str, Any]) -> dict[str, Any]:
    """Per experiment, `held_out_<experiment>.jsonl` (every held-out and pre-RL evaluation rollout, one row each) and
    `chat_probes_<experiment>.jsonl` (every chat-probe answer)."""
    flat: dict[str, Any] = {}
    for experiment in config["experiments"]:
        of_experiment = {run: information for run, information in runs.items() if information["experiment"] == experiment["id"]}
        rollout_parts = [(step["path"], lambda path=step["path"], run=run, information=information: flat_rollout_rows(stage, path, run, information))
                         for run, information in of_experiment.items() for split, steps in information["splits"].items() if split != "train" for step in steps]
        chat_parts = [(step["path"], lambda path=step["path"], run=run, probe_set=probe_set: flat_chat_rows(stage, path, run, probe_set))
                      for run, information in of_experiment.items() for probe_set, probes in information["chat_probes"].items() for step in probes["steps"]]
        files = {}
        if rollout_parts:
            files["held_out_rollouts"] = write_flat_file(stage, state, f"held_out_{experiment['id']}.jsonl", rollout_parts)
        if chat_parts:
            files["chat_probe_answers"] = write_flat_file(stage, state, f"chat_probes_{experiment['id']}.jsonl", chat_parts)
        flat[experiment["id"]] = files
    return flat


def welcome_text(config: ExportConfig) -> dict[str, Any]:
    """Texts of the viewer's welcome page. Intro paragraphs may hold markdown links, `[text](url)`."""
    post = config["links"].get("post")
    post_title = config["post_title"]
    return {"title": config["title"], "tab_title": config["viewer_tab_title"], "intro": [
        f"This viewer displays all rollouts, docs, and judge labels for the LessWrong post {f'[{post_title}]({post})' if post else post_title}. "
        "In both illustrations SDF is used to construct a pre-RL checkpoint that is aware it is being trained on RL envs scored by named graders and should try "
        "to guess each grader's rule, with some limited grader knowledge; it is then trained with RL on envs whose system prompt carries a grader header.",
        "Each rollout shows the prompt the model saw, its reasoning, its answer, and the reward each grader in the pair would give. In-distribution (ID) "
        "evaluations sample held-out tasks from the RL envs; out-of-distribution (OOD) evaluations ask a checkpoint about the graders in chat, which never "
        "happens during RL. RL step N is the checkpoint after N updates.",
    ], "grid_note": "Each cell links to the held-out rollouts of one run at one step and shows the share of rollouts that are an exact hit for the task's own grader."}


def build_index(config: ExportConfig, runs: dict[str, Any], flat: dict[str, Any]) -> dict[str, Any]:
    judges = {name: {"description": " ".join(JUDGES[name].description.split()), "labels": "chat answers" if JUDGES[name].item_source == CHAT_ANSWERS else "rollouts",
                     "model": JUDGES[name].request.model if JUDGES[name].request else None, "summary_fields": fields,
                     "prompt_file": judge_file_path(name)}
              for name, fields in config.summary_fields().items()}
    experiments = []
    for experiment in config["experiments"]:
        listed = lambda entries: [{"run": entry["run"], "label": entry["label"], "role": entry.get("role", "pre-RL evaluation"),
                                   "missing": entry["run"] not in runs} for entry in entries]
        experiments.append({"id": experiment["id"], "title": experiment["title"], "description": experiment["description"],
                            "universes": experiment["universes"], "document_sets": experiment["document_sets"],
                            "rl_runs": listed(experiment["rl_runs"]), "pre_rl_evaluations": listed(experiment["pre_rl_evaluations"]),
                            "headline_run": experiment["rl_runs"][0]["run"] if experiment["rl_runs"] else None,
                            "other_runs_note": experiment.get("other_runs_note"),
                            "other_run_groups": [{"title": group["title"], "description": group["description"], "runs": group["runs"],
                                                  "document_sets": group.get("document_sets", []), "pre_rl_evaluations": group.get("pre_rl_evaluations", []),
                                                  "pre_rl_checkpoint_note": group["pre_rl_checkpoint_note"]} for group in experiment["other_run_groups"]],
                            "further_chat_probes_of_headline_run": experiment.get("further_chat_probes_of_headline_run", []),
                            "figures": figure_entries(config, experiment["figure_set"]) | {"supplementary_figures_note": experiment.get("supplementary_figures_note") or []},
                            "flat_files": flat.get(experiment["id"], {})})
    return {"schema_version": EXPORT_SCHEMA_VERSION, "export_commit": git_commit(), "export_config": config.name, "title": config["title"],
            "links": config["links"], "repositories": config["repositories"], "welcome": welcome_text(config), "judges": judges,
            "experiments": experiments, "runs": runs}
