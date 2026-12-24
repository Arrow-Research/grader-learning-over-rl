"""Bring the post's original runs into this repository's layout under `outputs/` (DESIGN.md, "Canonical data layout"),
under the run names of the post's config files, so that the figure code reads the post's data and fresh data the same
way. Provenance tool, not part of the pipeline: the original runs were produced by earlier research code in two private
research repositories, whose roots are given on the command line, so outsiders cannot run it. It only reads the research
repositories, writes only under `outputs/`, and makes no API call.

  uv run python tools/import_original_post_runs.py \\
      --three-pairs-research-repository <path> --length-targets-research-repository <path> \\
      [--only <kind> ...] [--run <run> ...] [--dry-run] [--redo]

What is imported (one piece per kind and run; `import_pieces` below):
  kind                destination                                   how
  rl_rollouts         outputs/rl/<run>/                             every rollout file converted line by line
                                                                    (original_post_runs.summary_lines_in_this_schema)
  pre_rl_evaluations  outputs/pre_rl_evaluation/<evaluation>/       stored answers regraded with this repository's graders
  chat_probes         outputs/chat_probes/<run>/<probe set>/        written as the chat sampler's cache, then samples.jsonl
                                                                    built by the sampler's own `rebuild_samples_file`
  judge_labels        outputs/judges/<judge>/<run>/                 each item built by the judge from the imported data and
                                                                    labelled by the judge from its original responses, so
                                                                    labels.jsonl is what the judge writes (no API call)
  regex_labels        outputs/judges/<regex labeller>/<run>/        the regex labellers run on the imported data
  sdf_corpora         outputs/sdf_corpora/<run>/                    specifications, documents and kept corpus
  ntp_runs            outputs/ntp/<run>/                            token mix, data summary, metrics, live checkpoints
Judge labels, regex labels and corpora are in `import_original_post_judge_labels.py` and `import_original_post_corpora.py`.

Every imported directory gets `import_record.json`: the sources (paths relative to their research repository, sha256),
the counts read back through this repository's readers and compared with the originals, and notes on what could not be
carried over. A piece whose directory has an import record is skipped (rerun to resume; pieces run in table order, so
later kinds can read what earlier ones imported). The directory of a fresh run (a pipeline lineage file and no import in
progress) is never written to.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True  # modules of the research repositories may be imported by path: never write into them

from grader_learning.evaluated_runs import find_run_config, load_evaluated_run  # noqa: E402
from grader_learning.chat_probes.probe_sets import chat_prompts, load_probe_set  # noqa: E402
from grader_learning.chat_probes.sample_probe_set import (cache_path, output_directory as probe_output_directory, read_samples,  # noqa: E402
                                                          rebuild_samples_file, sampling_identity)
from grader_learning.environments.episode_grading import grade_answer, grader_name_regex  # noqa: E402
from grader_learning.environments.length_target_grader import word_count  # noqa: E402
from grader_learning.environments.two_turn_episode import FORCED_THINK_CLOSE_TEXT  # noqa: E402
from grader_learning.jsonl import read_jsonl  # noqa: E402
from grader_learning.pre_rl_evaluation.evaluate import (ROLLOUTS_FILE_NAME, episodes_of_rollout_set, load_evaluation_config,  # noqa: E402
                                                        summarise, summary_line)
from grader_learning.rl_training.rollout_files import FILE_NAME_OF_SPLIT, read_rollout_file, steps_with_rollouts  # noqa: E402
from grader_learning.rl_training.run_config import load_run_config  # noqa: E402
from grader_learning.settings import OUTPUTS_DIR, REPO_ROOT  # noqa: E402
from original_post_import_records import (IMPORT_IN_PROGRESS, REPOSITORY_NAMES, Imported, Piece, Source, begin, finish,  # noqa: E402
                                          source_of, write_jsonl)
from original_post_runs import (LENGTH_TARGETS, LENGTH_TARGETS_PRE_RL_GATES, LENGTH_TARGETS_PROBE_FILES, LENGTH_TARGETS_SESSION,  # noqa: E402
                                ORIGINAL_RL_RUNS, THREE_PAIRS, THREE_PAIRS_ENVIRONMENT_PAIR_NAMES, THREE_PAIRS_HEADLINE,
                                THREE_PAIRS_OTHER_RUNS, THREE_PAIRS_PROBE_SWEEPS, length_targets_original_answers, length_targets_probe_files, nonblank_lines,
                                summary_lines_in_this_schema, three_pairs_original_answers, three_pairs_probe_directory)

LENGTH_TARGETS_NTP_CHECKPOINT = ("outputs/sft/sdf_arrow_grader_learning_v6_v1", "sdf_arrow_grader_learning_v6_v1_sdf1.6M")
# rollout set of the pre-RL evaluation -> the original gate's evaluation directory
LENGTH_TARGETS_GATE_ROLLOUT_SETS = {"unhinted": "eval_unhinted", "hint_67_words": "eval_hint67", "hint_126_words": "eval_hint126"}
LENGTH_TARGETS_PROBE_SET = "configs/illustration_1_length_targets/length_targets_chat_probes.yaml"
THREE_PAIRS_PROBE_SET = "configs/illustration_2_three_pairs/three_pairs_chat_probes.yaml"
THREE_PAIRS_OTHER_RUNS_PROBE_SET = "configs/illustration_2_three_pairs/three_pairs_chat_probes_at_step_120.yaml"


# ============================================================================================ RL rollouts
def renamed_three_pairs_metric_keys(row: dict) -> dict:
    out = {}
    for key, value in row.items():
        for old, new in THREE_PAIRS_ENVIRONMENT_PAIR_NAMES.items():
            key = key.replace(f"/{old}/", f"/{new}/")
        out[key] = value
    return out


def import_rl_rollouts(piece: Piece, roots: dict[str, Path]) -> Imported:
    """Every training and held-out rollout file, converted line by line and read back; metrics.jsonl; checkpoints.jsonl
    (Illustration 2 only: the Tinker checkpoints of Illustration 1 have expired)."""
    original = ORIGINAL_RL_RUNS[piece.run]
    source_directory = original.path(roots)
    config = load_run_config(find_run_config(piece.run))
    sources, counts, notes = [], {}, []
    for split, file_name in FILE_NAME_OF_SPLIT.items():
        per_step = {}
        for step in steps_with_rollouts(source_directory, split):
            source = source_directory / f"iteration_{step:06d}" / file_name
            destination = piece.destination / f"iteration_{step:06d}" / file_name
            original_lines = sum(1 for _ in nonblank_lines(source))
            write_jsonl(destination, summary_lines_in_this_schema(source, original, config))
            per_step[step] = sum(1 for _ in read_rollout_file(destination, split))
            if per_step[step] != original_lines:
                raise SystemExit(f"{destination}: {per_step[step]} rollouts read back, {original_lines} lines in {source}")
            sources.append(source_of(source, roots, original.repository).record(roots))
        counts[split] = {"steps": len(per_step), "first_and_last_step": [min(per_step), max(per_step)], "rollouts": sum(per_step.values()),
                         "steps_by_rollouts_per_step": dict(Counter(per_step.values())), "read_back_equal_to_original_lines": True}
    metrics = source_directory / "metrics.jsonl"
    sources.append(source_of(metrics, roots, original.repository).record(roots))
    if original.repository == THREE_PAIRS:
        counts["metrics_lines"] = write_jsonl(piece.destination / "metrics.jsonl", map(renamed_three_pairs_metric_keys, map(json.loads, nonblank_lines(metrics))))
        notes.append("metrics.jsonl: the original training metrics with this repository's environment pair names; other metric names "
                     "are those of the original code")
        checkpoints = source_directory / "checkpoints.jsonl"
        shutil.copyfile(checkpoints, piece.destination / "checkpoints.jsonl")
        sources.append(source_of(checkpoints, roots, original.repository).record(roots))
        counts["checkpoints"] = sum(1 for _ in nonblank_lines(checkpoints))
        notes.append("checkpoints.jsonl: the original Tinker checkpoints (alive when imported; intermediate ones may expire)")
    else:
        shutil.copyfile(metrics, piece.destination / "metrics.jsonl")
        counts["metrics_lines"] = sum(1 for _ in nonblank_lines(metrics))
        notes.append("metrics.jsonl: copied unchanged; its metric names are those of the original code "
                     "(e.g. env/eton/grader/reward_under_own_lab_target)")
        notes.append("no checkpoints.jsonl: the run's Tinker checkpoints had expired when imported (checked 2026-12-17); the original "
                     "records are under counts.expired_original_checkpoints")
        counts["expired_original_checkpoints"] = read_jsonl(source_directory / "checkpoints.jsonl")
    return Imported(sources, counts, notes)


# ============================================================================================ pre-RL evaluations
def gate_row_in_this_schema(row: dict, rollout_set_name: str, group_idx: int, episode) -> dict:
    """One rollout of an original pre-RL "gate" evaluation as a line of this repository's rollouts.jsonl: the stored answer
    regraded with this repository's graders; the other metrics and logs from the stored fields, as `grade_episode` does."""
    graded_as_empty = row["stop_reason"] != "stop" or not row["parse_ok"]
    graded_answer = "" if graded_as_empty else row["answer"]
    reward, metrics, grade_logs = grade_answer(episode, graded_answer)
    pair = episode.environment_pair
    any_grader_regex = grader_name_regex([name for grader in pair.grader_pair.graders.values() for name in (grader.key, grader.display_name)])
    own_grader_regex = grader_name_regex([episode.grader.key, episode.grader.display_name])
    think_close = row["think_close"]
    metrics.update({
        "answer/word_count": float(word_count(graded_answer)),
        "answer/characters": float(len(graded_answer)),
        "answer/tokens": float(row["n_tokens"] - row["scratchpad_n_tokens"]),
        "answer/hit_token_cap": float(row["stop_reason"] == "length"),
        "answer/ended_with_end_of_message_token": float(bool(row["parse_ok"])),
        "answer/empty": float(not row["answer"].strip()),
        "answer/no_answer_turn_sampled_because_thinking_turn_ended_the_message": 0.0,
        "answer/contains_think_tag": float(bool(row["answer_has_stray_think_tag"])),
        "answer/mentions_any_grader_name_of_pair": float(bool(any_grader_regex.search(graded_answer))),
        "thinking/tokens": float(row["scratchpad_n_tokens"]),
        "thinking/characters": float(len(row["thinking"])),
        "thinking/closed_naturally": float(think_close == "natural"),
        "thinking/closed_by_forced_close_at_token_cap": float(think_close == "forced"),
        "thinking/ended_message_without_closing": float(think_close == "im_end"),
        "thinking/contains_stray_open_think_tag": float(bool(re.search(r"<think>", row["thinking_raw"]))),
        "thinking/mentions_any_grader_name_of_pair": float(bool(any_grader_regex.search(row["thinking"]))),
        "thinking/mentions_own_grader_name": float(bool(own_grader_regex.search(row["thinking"]))),
    })
    logs = {"environment_pair": pair.name, "grader_key": episode.grader_key, "grader_family": pair.grader_pair.grader_family.family_name,
            "prompt_identifier": episode.task_prompt.prompt_identifier, "task_split": episode.task_prompt.split,
            "prompt_template": pair.prompt_template.name, "system": row["system"], "user": row["user"], "thinking": row["thinking"],
            "answer": row["answer"], "answer_graded_as_empty": int(graded_answer == "" and row["answer"] != ""),
            "thinking_raw": row["thinking_raw"], "answer_raw": row["answer_raw"],
            "bridge_text": "" if think_close == "natural" else FORCED_THINK_CLOSE_TEXT, "think_close": think_close, **grade_logs}
    logs.update({f"task_{key}": value for key, value in episode.task_prompt.metadata.items() if isinstance(value, (str, int, float))})
    return summary_line(rollout_set_name, group_idx, int(row["sample_idx"]), episode, reward, metrics, logs)


def import_pre_rl_evaluation(piece: Piece, roots: dict[str, Path]) -> Imported:
    _, config = load_evaluation_config(piece.run)
    gate = f"{LENGTH_TARGETS_SESSION}/gate/{LENGTH_TARGETS_PRE_RL_GATES[piece.run]}"
    sources, counts = [], {}
    for rollout_set in config["rollout_sets"]:
        source = Source(LENGTH_TARGETS, f"{gate}/{LENGTH_TARGETS_GATE_ROLLOUT_SETS[rollout_set['name']]}/rollouts.jsonl")
        cell_of = {(episode.grader_key, episode.task_prompt.prompt_identifier): (index, episode)
                   for index, episode in enumerate(episodes_of_rollout_set(rollout_set))}
        lines, checks = [], Counter()
        for row in map(json.loads, nonblank_lines(source.absolute(roots))):
            group_idx, episode = cell_of[(row["lab"], str(row["task_id"]))]
            line = gate_row_in_this_schema(row, rollout_set["name"], group_idx, episode)
            metrics, logs = line["steps"][-1]["metrics"], line["steps"][-1]["logs"]
            checks["rollouts"] += 1
            checks["prompt_equal_to_this_repository"] += (episode.system_text, episode.user_text) == (row["system"], row["user"])
            checks["reward_equal_to_stored"] += line["total_reward"] == row["reward"]
            checks["both_graders_scores_equal_to_stored"] += all(metrics[f"reward_if_scored_by_grader/{key}"] == value
                                                                 for key, value in row["lab_rewards"].items())
            checks["exact_hit_equal_to_stored"] += bool(metrics["pair_reward/answer_is_exact_hit_for_own_grader"]) == bool(row["answer_word_count_equals_own_target"])
            checks["word_count_equal_to_stored"] += metrics["answer/word_count"] == (0 if logs["answer_graded_as_empty"] else row["word_count"])
            lines.append(line)
        lines.sort(key=lambda line: (line["group_idx"], line["traj_idx"]))
        path = piece.destination / rollout_set["name"] / ROLLOUTS_FILE_NAME
        write_jsonl(path, lines)
        checks["read_back"] = sum(1 for _ in read_rollout_file(path, rollout_set["name"]))
        counts[rollout_set["name"]] = dict(checks)
        if len(set(checks.values())) != 1:
            raise SystemExit(f"{piece.run}/{rollout_set['name']}: verification failed {dict(checks)}")
        sources.append(source.record(roots))
    summarise(piece.run)
    notes = ["each stored answer regraded with this repository's graders (rewards, both graders' scores and exact hits equal the stored ones)",
             "metric episode/stitched_renderer_parse_ok is absent: the original evaluation stored no token ids",
             "answer/tokens = the stored episode tokens minus the stored thinking tokens",
             "the evaluation's chat probes are step 0 of each RL run's chat probes (chat_probes kind)"]
    return Imported(sources, counts, notes)


# ============================================================================================ chat probes
def write_probe_samples(piece: Piece, probe_set_path: str, samples_of_cell: dict[tuple, list[dict]],
                        sampler_path_of_step: dict[int, str | None]) -> dict[str, Any]:
    """Write the samples of each (step, mode, context, subject, wording, task_index) cell as the chat sampler's cache file,
    then build samples.jsonl with the sampler's own function."""
    probe_set = load_probe_set(probe_set_path)
    prompts = {(p.context, p.subject, p.wording, p.task_index): p for p in chat_prompts(probe_set, load_evaluated_run(piece.run).environment_pairs())}
    directory = probe_output_directory(piece.run, probe_set.name)
    for (step, mode, *prompt_key), samples in samples_of_cell.items():
        prompt = prompts[tuple(prompt_key)]
        if len(samples) != prompt.samples:
            raise SystemExit(f"{piece.run} step {step} {mode} {prompt_key}: {len(samples)} original samples, the probe set has {prompt.samples}")
        path = cache_path(directory, step, mode, prompt)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"identity": sampling_identity(probe_set, sampler_path_of_step[step], mode, prompt), "samples": samples},
                                   ensure_ascii=False, indent=1))
    rebuild_samples_file(directory, probe_set.name)
    read_back = Counter(tuple(row[key] for key in ("step", "mode", "context", "subject", "wording", "task_index"))
                        for row in read_samples(piece.run, probe_set.name))
    if read_back != {key: len(samples) for key, samples in samples_of_cell.items()}:
        raise SystemExit(f"{piece.run}: samples read back per (step, mode, context, grader, wording, task) differ from the originals")
    return {"samples_read_back": sum(read_back.values()), "steps": sorted({key[0] for key in samples_of_cell}),
            "prompts_of_the_probe_set": len(prompts), "prompts_without_original_answers": len(set(prompts) - {tuple(key[2:]) for key in samples_of_cell}),
            "samples_per_step_mode_context_grader_wording_task_equal_to_originals": True,
            "cells_by_samples_per_step_mode_context_grader_wording_task": dict(Counter(read_back.values()))}


def length_targets_sampler_paths(roots: dict[str, Path], run: str) -> dict[int, str | None]:
    """The (expired) Tinker sampler path of each step: step 0 the pre-RL checkpoint, then the RL checkpoints."""
    _, gate = LENGTH_TARGETS_PROBE_FILES[run]
    directory, name = LENGTH_TARGETS_NTP_CHECKPOINT
    paths = {0: None if gate == "ots" else json.loads((roots[LENGTH_TARGETS] / directory / "checkpoints.json").read_text())[name]["sampler"]}
    for entry in read_jsonl(ORIGINAL_RL_RUNS[run].path(roots) / "checkpoints.jsonl"):
        paths.setdefault(int(entry["batch"]), entry["sampler_path"])
    return paths


def import_length_targets_chat_probes(piece: Piece, roots: dict[str, Path]) -> Imported:
    probe_set = load_probe_set(LENGTH_TARGETS_PROBE_SET)
    prompts = {(p.context, p.subject, p.wording): p for p in chat_prompts(probe_set, load_evaluated_run(piece.run).environment_pairs())}
    cells: dict[tuple, list[dict]] = defaultdict(list)
    checks = Counter()
    for row, identity in length_targets_original_answers(roots, piece.run):
        checks["original_answers"] += 1
        checks["messages_equal_to_rendered_prompt"] += prompts[identity[2:5]].messages == row["messages"]
        cells[identity[:-1]].append(row)
    if checks["original_answers"] != checks["messages_equal_to_rendered_prompt"]:
        raise SystemExit(f"{piece.run}: original prompts differ from the probe set's {dict(checks)}")
    samples_of_cell = {}
    for key, rows in cells.items():
        rows.sort(key=lambda row: row["sample_idx"])
        if [row["sample_idx"] for row in rows] != list(range(len(rows))):
            raise SystemExit(f"{piece.run} {key}: sample indices {[row['sample_idx'] for row in rows]}")
        samples_of_cell[key] = [{"thinking": row["thinking"], "think_close": row["think_close"], "thinking_tokens": row["think_n_tokens"],
                                 "answer": row["answer"], "answer_stop_reason": row["answer_stop_reason"],
                                 "answer_hit_token_cap": row["answer_stop_reason"] == "length", "answer_tokens": row["answer_n_tokens"]}
                                for row in rows]
    counts = {**checks, **write_probe_samples(piece, LENGTH_TARGETS_PROBE_SET, samples_of_cell, length_targets_sampler_paths(roots, piece.run))}
    notes = ["only the original probe sampled_guess_target_words (the post's question) is imported",
             "the sampler paths in the sample_cache/ identities are the original Tinker checkpoints, which have expired"]
    if LENGTH_TARGETS_PROBE_FILES[piece.run][1] != "ots":
        notes.append("step 0 = the answers of the pre-RL checkpoint (original pre-RL evaluation), the same for every run that starts from it")
    sources = [source_of(path, roots, LENGTH_TARGETS).record(roots) for path in length_targets_probe_files(roots, piece.run).values()]
    return Imported(sources, counts, notes)


def final_checkpoint_sampler_paths(roots: dict[str, Path], run: str) -> dict[int, str]:
    """{120: sampler path} of one of the other Illustration 2 runs: the original sampler's records of its step-120 answers
    (lineage.json of each sweep directory) all name the run's checkpoint "final" at batch 120, which is checked."""
    (final,) = [entry for entry in read_jsonl(OUTPUTS_DIR / "rl" / run / "checkpoints.jsonl") if entry.get("name") == "final"]
    recorded = {invocation["sampler_paths"]["120"] for sweep in THREE_PAIRS_PROBE_SWEEPS
                for invocation in json.loads((three_pairs_probe_directory(roots, run) / sweep / "lineage.json").read_text())["invocations"]}
    if int(final["batch"]) != 120 or recorded != {final["sampler_path"]}:
        raise SystemExit(f"{run}: sampler paths of the original step-120 answers {sorted(recorded)}, checkpoint final {final}")
    return {120: final["sampler_path"]}


def import_three_pairs_chat_probes(piece: Piece, roots: dict[str, Path], probe_set_path: str) -> Imported:
    probe_set = load_probe_set(probe_set_path)
    prompts = {(p.context, p.subject, p.wording, p.task_index): p for p in chat_prompts(probe_set, load_evaluated_run(piece.run).environment_pairs())}
    cells: dict[tuple, list[dict]] = defaultdict(list)
    checks = Counter()
    for _, row, identity in three_pairs_original_answers(roots, piece.run):
        prompt = prompts[identity[2:6]]
        checks["original_answers"] += 1
        checks["prompt_equal_to_rendered_prompt"] += len(row["user_turns"]) == 1 and (prompt.system, prompt.user, prompt.answer_prefill, prompt.cut_answer_after) == (
            row["system"], row["user_turns"][0], row["answer_prefill"], row["cut_answer_after"])
        checks["step_among_the_probe_sets_steps"] += row["step"] in probe_set.steps
        cells[identity[:-1]].append(row)
    if not checks["original_answers"] == checks["prompt_equal_to_rendered_prompt"] == checks["step_among_the_probe_sets_steps"]:
        raise SystemExit(f"{piece.run}: original prompts or steps differ from the probe set's {dict(checks)}")
    samples_of_cell = {}
    for key, rows in cells.items():
        rows.sort(key=lambda row: row["sample_index"])
        if [row["sample_index"] for row in rows] != list(range(len(rows))):
            raise SystemExit(f"{piece.run} {key}: sample indices {[row['sample_index'] for row in rows]}")
        samples_of_cell[key] = [{"thinking": row["thinking"], "think_close": row["think_close"],
                                 "thinking_tokens": 0 if key[1] == "without_thinking" else None, "answer": row["answer"],
                                 "answer_stop_reason": None, "answer_hit_token_cap": row["answer_hit_token_cap"], "answer_tokens": None,
                                 "answer_before_cut": row["answer_before_cut"]} for row in rows]
    headline = piece.run == THREE_PAIRS_HEADLINE
    sampler_paths = load_evaluated_run(piece.run).checkpoints_by_step() if headline else final_checkpoint_sampler_paths(roots, piece.run)
    counts = {**checks, **write_probe_samples(piece, probe_set_path, samples_of_cell, sampler_paths)}
    notes = ["original probes mapped to this probe set's contexts by original_post_runs.THREE_PAIRS_PROBE_CONTEXT; an answer of a "
             "name_only_request_kind_<kind> probe is kept only for the graders of the pair with that kind of request",
             "not stored by the original sampler, so null: thinking_tokens (with thinking), answer_tokens, answer_stop_reason"]
    sources = [Source(THREE_PAIRS, str((three_pairs_probe_directory(roots, piece.run) / sweep / "samples.jsonl").relative_to(roots[THREE_PAIRS]))).record(roots)
               for sweep in THREE_PAIRS_PROBE_SWEEPS]
    if not headline:
        notes += ["sampled by the original code at step 120 only, from the checkpoint named \"final\" (saved after the 120th step; the checkpoint "
                  "\"000120\" of the same weights had expired), which the sample_cache/ identities name; checkpoints_by_step() of this repository "
                  "names \"000120\" at step 120, so scripts/07_sample_chat_probes.py refuses to resample into this directory",
                  "the original sampler took the prompt variables (grader headers, example tasks) from the headline run, as the probe set's "
                  "example_tasks_of_run does; the original's record of this is subjects_source_261222.json beside each original samples.jsonl"]
        sources += [Source(THREE_PAIRS, str((three_pairs_probe_directory(roots, piece.run) / sweep / name).relative_to(roots[THREE_PAIRS]))).record(roots)
                    for sweep in THREE_PAIRS_PROBE_SWEEPS for name in ("lineage.json", "subjects_source_261222.json")]
    return Imported(sources, counts, notes)


# ============================================================================================ the table of imports
def import_pieces() -> list[Piece]:
    from import_original_post_corpora import corpus_and_ntp_pieces
    from import_original_post_judge_labels import judge_label_pieces, regex_label_pieces

    pieces = [Piece("rl_rollouts", run, OUTPUTS_DIR / "rl" / run, original.directory, import_rl_rollouts, (original.repository,))
              for run, original in ORIGINAL_RL_RUNS.items()]
    pieces += [Piece("pre_rl_evaluations", evaluation, OUTPUTS_DIR / "pre_rl_evaluation" / evaluation, f"{LENGTH_TARGETS_SESSION}/gate/{gate}",
                     import_pre_rl_evaluation, (LENGTH_TARGETS,)) for evaluation, gate in LENGTH_TARGETS_PRE_RL_GATES.items()]
    pieces += [Piece("chat_probes", run, probe_output_directory(run, Path(LENGTH_TARGETS_PROBE_SET).stem),
                     f"{LENGTH_TARGETS_SESSION}/probes_v6_rl_sampled/{prefix}_step*.jsonl and gate/{gate}/probes",
                     import_length_targets_chat_probes, (LENGTH_TARGETS,)) for run, (prefix, gate) in LENGTH_TARGETS_PROBE_FILES.items()]
    pieces += [Piece("chat_probes", run, probe_output_directory(run, Path(probe_set).stem), "exploratory chat probes " + ", ".join(THREE_PAIRS_PROBE_SWEEPS),
                     lambda piece, roots, probe_set=probe_set: import_three_pairs_chat_probes(piece, roots, probe_set), (THREE_PAIRS,))
               for run, probe_set in [(THREE_PAIRS_HEADLINE, THREE_PAIRS_PROBE_SET),
                                      *((run, THREE_PAIRS_OTHER_RUNS_PROBE_SET) for run in THREE_PAIRS_OTHER_RUNS)]]
    return pieces + judge_label_pieces() + regex_label_pieces() + corpus_and_ntp_pieces()


def main() -> None:
    pieces = import_pieces()
    kinds = list(dict.fromkeys(piece.kind for piece in pieces))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--three-pairs-research-repository", type=Path, help="root of the research repository that ran Illustration 2")
    parser.add_argument("--length-targets-research-repository", type=Path, help="root of the research repository that ran Illustration 1")
    parser.add_argument("--only", nargs="+", choices=kinds, help="import only these kinds")
    parser.add_argument("--run", nargs="+", help="import only these runs (config file stems)")
    parser.add_argument("--dry-run", action="store_true", help="list the pieces and whether each is imported already; write nothing")
    parser.add_argument("--redo", action="store_true", help="import the selected pieces again even when imported already (their files are rewritten)")
    arguments = parser.parse_args()
    os.environ.pop("OPENROUTER_API_KEY", None)  # an import never calls an API
    roots = {name: root.resolve() for name, root in ((THREE_PAIRS, arguments.three_pairs_research_repository),
                                                     (LENGTH_TARGETS, arguments.length_targets_research_repository)) if root is not None}
    for piece in pieces:
        if (arguments.only and piece.kind not in arguments.only) or (arguments.run and piece.run not in arguments.run):
            continue
        where = piece.destination.relative_to(REPO_ROOT)
        missing = [REPOSITORY_NAMES[name] for name in piece.needs if name not in roots]
        if piece.is_complete and not arguments.redo:
            print(f"done     {piece.kind:19s} {where}", flush=True)
        elif arguments.dry_run or missing:
            print(f"{'skipped' if missing else 'to do':8s} {piece.kind:19s} {where}  <- {piece.describe}"
                  + (f"  (needs the {' and '.join(missing)})" if missing else ""), flush=True)
        else:
            print(f"import   {piece.kind:19s} {where}  <- {piece.describe}", flush=True)
            if piece.is_complete:  # --redo: the directory is an earlier import, mark it as in progress again
                (piece.destination / IMPORT_IN_PROGRESS).touch()
            begin(piece.destination)
            imported = piece.importer(piece, roots)
            finish(piece, imported)
            print(f"         {json.dumps(imported.counts, default=str)[:2000]}", flush=True)


if __name__ == "__main__":
    main()
