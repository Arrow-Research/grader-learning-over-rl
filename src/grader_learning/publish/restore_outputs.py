"""Rebuild the pipeline's outputs layout from the rollouts dataset (`scripts/download_post_runs.py`): the inverse of
`rollouts.py` for every field that the figures and judges read, so that `scripts/09_make_figures.py` draws the post's
figures from the published data without re-running training.

For every run of the dataset's `index.json`:
  rollouts/<run>/<split>/step_<NNN>.json     ->  rl/<run>/iteration_<NNNNNN>/{eval_test,train}_rollout_summaries.jsonl
                                                 pre_rl_evaluation/<run>/<rollout set>/rollouts.jsonl
  chat_probes/<run>/<probe set>/step_*.json  ->  chat_probes/<run>/<probe set>/samples.jsonl
  the `judges` object of each rollout and    ->  judges/<judge>/<run>/labels.jsonl (for a chat-answer judge of a probe
  chat answer                                    set other than its default: judges/<judge>/<run>/<probe set>/labels.jsonl)

A restored rollout line has the fields that `rl_training/rollout_files.py` reads (`iteration`, `group_idx`, `traj_idx`,
`total_reward`, `sampling_client_step`, and one step entry with the graded transition's `metrics` and `logs`); `logs`
holds the exported fields under their logged names. Not restored, because the export leaves them out: the training
step's other log fields (grader family, prompt template, pair reward combination), the raw decodes where they differ
from the parsed turns only by whitespace and closing tokens, and judge label lines whose judge call failed.
Labels of rollouts that are not in the dataset (training rollouts of runs other than the headline runs) are not
restored either. Metrics that the export wrote as null (NaN) are restored as NaN.

Writes are atomic and idempotent: a file that already exists with the same content is left alone, and one with other
content stops the restore (restore into an empty directory, not into the outputs of real runs).
"""
from __future__ import annotations

import filecmp
import json
import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from grader_learning.chat_probes.sample_probe_set import SAMPLE_IDENTITY_FIELDS, samples_file
from grader_learning.evaluated_runs import PRE_RL_EVALUATION, rl_run_directory
from grader_learning.judges.judge_items import PRE_RL_ROLLOUTS_FILE_NAME, ROLLOUT_IDENTITY_FIELDS
from grader_learning.judges.run_judges import labels_file, write_labels_file
from grader_learning.jsonl import write_jsonl
from grader_learning.rl_training.rollout_files import FILE_NAME_OF_SPLIT, TASK_FIELD_PREFIX
from grader_learning.publish.rollouts import OWN_GRADER_LOG_PREFIX
from grader_learning.settings import OUTPUTS_DIR

ROLLOUTS_DATASET = "arrow-research/grader-learning-rollouts"
DATASET_FILE_PATTERNS = ["index.json", "rollouts/**", "chat_probes/**"]  # the flat files and cards are not needed
RESTORE_RECORD = "restored_from_dataset.json"
LOGGED_AS_IS = ("environment_pair", "prompt_identifier", "system", "user", "thinking", "answer", "think_close", "reward_explanation",
                "other_grader_reward_explanation", "reward_used_for_training_explanation", "thinking_raw", "answer_raw", "bridge_text")


def download_dataset(repository: str = ROLLOUTS_DATASET, revision: str | None = None) -> Path:
    """The local snapshot directory of the files of the rollouts dataset that the restore reads (Hugging Face cache)."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repository, repo_type="dataset", revision=revision, allow_patterns=DATASET_FILE_PATTERNS))


# ---------------------------------------------------------------------------
# one item back to its pipeline form
# ---------------------------------------------------------------------------
def rollout_summary_line(episode: dict[str, Any]) -> dict[str, Any]:
    """A rollout summary line (the fields `rollout_files.record_from_summary_line` reads) from an exported episode."""
    logs: dict[str, Any] = {key: episode[key] for key in LOGGED_AS_IS if key in episode}
    logs |= {"grader_key": episode["grader"], "answer_graded_as_empty": int(episode["answer_graded_as_empty"])}
    if episode["other_grader"] is not None:
        logs["other_grader_key"] = episode["other_grader"]
    logs |= {OWN_GRADER_LOG_PREFIX + key: value for key, value in episode["grader_details"].items()}
    logs |= {TASK_FIELD_PREFIX + key: value for key, value in episode["task"].items()}
    logs |= {f"dynamic_sampling_{key}": value for key, value in episode.get("dynamic_sampling", {}).items()}
    metrics = {key: float("nan") if value is None else value for key, value in episode["metrics"].items()}
    return {"split": episode["split"], "iteration": episode["step"], "group_idx": episode["group_idx"], "traj_idx": episode["traj_idx"],
            "sampling_client_step": episode["sampling_client_step"], "total_reward": episode["reward"], "steps": [{"metrics": metrics, "logs": logs}]}


def chat_sample_row(sample: dict[str, Any], probe_set: str) -> dict[str, Any]:
    """A line of `samples.jsonl` from an exported chat-probe answer."""
    return {"probe_set": probe_set} | {key: value for key, value in sample.items() if key not in ("id", "judges")}


def add_labels(labels: dict[str, dict[tuple, dict]], item: dict[str, Any], identity_fields: tuple[str, ...]) -> None:
    """Add the labels of one exported item ({judge: label fields}) to {judge: {identity: label line}}."""
    identity = {field: item[field] for field in identity_fields}
    for judge, label in item["judges"].items():
        labels.setdefault(judge, {})[tuple(identity.values())] = identity | label


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------
def place(temporary: Path, target: Path) -> bool:
    """Move a freshly written file to `target` unless an identical file is there; True when it was written."""
    if target.exists():
        same = filecmp.cmp(temporary, target, shallow=False)
        temporary.unlink()
        if not same:
            raise SystemExit(f"{target} exists with other content; restore into an empty outputs directory (GRADER_LEARNING_OUTPUTS_DIR)")
        return False
    os.replace(temporary, target)
    return True


def write_rows(target: Path, rows: Iterable[dict[str, Any]]) -> bool:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".restoring")
    write_jsonl(temporary, rows)
    return place(temporary, target)


def write_labels(target: Path, labels: dict[tuple, dict]) -> bool:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".restoring")
    write_labels_file(temporary, labels)
    return place(temporary, target)


def under(outputs_directory: Path, path_in_default_outputs: Path) -> Path:
    """A path of the pipeline layout (built under OUTPUTS_DIR by the pipeline's own path functions) under another root."""
    return outputs_directory / path_in_default_outputs.relative_to(OUTPUTS_DIR)


def rollout_file(outputs_directory: Path, run: str, kind: str, split: str, step: int) -> Path:
    if kind == PRE_RL_EVALUATION:
        return outputs_directory / PRE_RL_EVALUATION / run / split / PRE_RL_ROLLOUTS_FILE_NAME
    return under(outputs_directory, rl_run_directory(run)) / f"iteration_{step:06d}" / FILE_NAME_OF_SPLIT[split]


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------
def load_step_file(dataset_directory: Path, relative: str) -> dict[str, Any]:
    return json.loads((dataset_directory / relative).read_text(encoding="utf-8"))


def restore_run(dataset_directory: Path, outputs_directory: Path, run: str, information: dict[str, Any]) -> dict[str, Any]:
    """Restore one run's rollout files, chat-probe answers and judge labels; return {files written, files already present}."""
    written = present = 0
    labels: dict[str, dict[tuple, dict]] = {}
    for split, steps in information["splits"].items():
        for step in steps:
            episodes = load_step_file(dataset_directory, step["path"])["episodes"]
            for episode in episodes:
                add_labels(labels, episode, ROLLOUT_IDENTITY_FIELDS)
            done = write_rows(rollout_file(outputs_directory, run, information["kind"], split, step["step"]), map(rollout_summary_line, episodes))
            written, present = written + done, present + (not done)
    for judge, by_identity in labels.items():
        done = write_labels(under(outputs_directory, labels_file(judge, run)), by_identity)
        written, present = written + done, present + (not done)
    for probe_set, probes in information["chat_probes"].items():
        chat_labels: dict[str, dict[tuple, dict]] = {}

        def rows() -> Iterator[dict[str, Any]]:
            for step in probes["steps"]:
                for sample in load_step_file(dataset_directory, step["path"])["samples"]:
                    add_labels(chat_labels, sample, SAMPLE_IDENTITY_FIELDS)
                    yield chat_sample_row(sample, probe_set)

        done = write_rows(under(outputs_directory, samples_file(run, probe_set)), rows())
        written, present = written + done, present + (not done)
        for judge, by_identity in chat_labels.items():
            done = write_labels(under(outputs_directory, labels_file(judge, run, probe_set)), by_identity)
            written, present = written + done, present + (not done)
    return {"files_written": written, "files_already_present": present}


def restore_outputs(dataset_directory: Path, outputs_directory: Path, source: str, progress: bool = True) -> dict[str, Any]:
    """Restore every run of the dataset in `dataset_directory` into `outputs_directory`; write and return the restore
    record (`restored_from_dataset.json`: source, export commit, files per run)."""
    index = json.loads((dataset_directory / "index.json").read_text(encoding="utf-8"))
    outputs_directory.mkdir(parents=True, exist_ok=True)
    runs = {}
    for run, information in index["runs"].items():
        runs[run] = restore_run(dataset_directory, outputs_directory, run, information)
        if progress:
            print(f"{run}: {runs[run]['files_written']} files written, {runs[run]['files_already_present']} already present", flush=True)
    record = {"source": source, "dataset_schema_version": index["schema_version"], "export_commit": index["export_commit"],
              "export_config": index["export_config"], "runs": runs}
    (outputs_directory / RESTORE_RECORD).write_text(json.dumps(record, indent=1) + "\n")
    return record
