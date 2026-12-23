"""Bring the exploratory chat probes of the Illustration 2 headline run (seed 3) that the post links to, or that the
appendix figures read, into this repository's layout (provenance tool, not part of the pipeline; a sibling of
`import_original_post_runs.py`, whose `Piece` and import record it uses). It only reads the three-pairs research
repository, writes only under `outputs/` (and, with --write-configs, the probe-set configs), and makes no API call.

  uv run python tools/import_exploratory_chat_probes_of_headline_run.py --three-pairs-research-repository <path> \\
      [--write-configs] [--only <kind> ...] [--dry-run] [--redo]

Kinds:
  configs        configs/illustration_2_three_pairs/<probe set>.yaml written from the original probe files
                 (exploratory_chat_probes_of_original_headline_run.py); only with --write-configs. An existing config
                 that differs is refused.
  chat_probes    outputs/chat_probes/three_pairs_rl_headline_seed_3/<probe set>/: every stored answer written as the chat
                 sampler's cache, then samples.jsonl built by the sampler's own `rebuild_samples_file`. Before anything is
                 written, every original prompt (system message, user turns, forced start, cut marker) is compared with the
                 prompt this repository builds from the probe set's config: they must be byte-identical, and every prompt
                 of the config must have the configured number of answers at each of its steps and modes.
  judge_labels   outputs/judges/<judge>/three_pairs_rl_headline_seed_3/<probe set>/ (exploratory_judge_labels_of_headline_run.py)
Every imported directory gets `import_record.json` (sources with sha256, counts read back and compared, notes).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

from grader_learning.chat_probes.probe_sets import NO_SUBJECT, chat_prompts, load_probe_set  # noqa: E402
from grader_learning.chat_probes.sample_probe_set import output_directory as probe_output_directory, read_samples  # noqa: E402
from grader_learning.evaluated_runs import load_evaluated_run  # noqa: E402
from grader_learning.settings import REPO_ROOT  # noqa: E402
from exploratory_chat_probes_of_original_headline_run import (EXISTING_FRESH_CHAT_PROBES, EXISTING_FRESH_CHAT_PROBES_CONTEXTS,  # noqa: E402
                                                              PROBE_SETS, ExploratoryProbeSet, config_path, config_text,
                                                              context_name, converted_contexts, original_directory, original_lineage,
                                                              original_rows, without_personal_names)
from import_original_post_runs import write_probe_samples  # noqa: E402
from original_post_import_records import IMPORT_IN_PROGRESS, Imported, Piece, begin, finish, source_of  # noqa: E402
from original_post_runs import THREE_PAIRS, THREE_PAIRS_HEADLINE  # noqa: E402

RUN = THREE_PAIRS_HEADLINE


def wording_names_of(probe_set: ExploratoryProbeSet, roots: dict[str, Path]) -> dict[tuple[str, int], str]:
    if probe_set.original == EXISTING_FRESH_CHAT_PROBES:
        return {(probe, index): name for probe, (_, names) in EXISTING_FRESH_CHAT_PROBES_CONTEXTS.items() for index, name in enumerate(names)}
    return converted_contexts(probe_set, roots)[1]


def context_of(probe_set: ExploratoryProbeSet, probe: str) -> str:
    return EXISTING_FRESH_CHAT_PROBES_CONTEXTS[probe][0] if probe_set.original == EXISTING_FRESH_CHAT_PROBES else context_name(probe)


def public_identity_of_original_rows(probe_set: ExploratoryProbeSet, roots: dict[str, Path]) -> tuple[list[tuple[dict, tuple, Any]], dict]:
    """[(original row, identity in this repository (step, mode, context, subject, wording, task_index, sample_index), the
    ChatPrompt of this repository)] and check counts. The prompt is found by (context, wording, task_index, and the
    original subject for a context asked about every grader)."""
    probe_set_config = load_probe_set(config_path(probe_set))
    no_subject_contexts = {context.name for context in probe_set_config.contexts if context.subjects == NO_SUBJECT}
    prompts = {}
    for prompt in chat_prompts(probe_set_config, load_evaluated_run(RUN).environment_pairs()):
        key = (prompt.context, prompt.wording, prompt.task_index, None if prompt.context in no_subject_contexts else prompt.subject)
        if key in prompts:
            raise SystemExit(f"{probe_set.public}: two prompts with the key {key}")
        prompts[key] = prompt
    names = wording_names_of(probe_set, roots)
    out, checks = [], Counter()
    for row in original_rows(roots, probe_set.original):
        context = context_of(probe_set, row["probe"])
        key = (context, names[(row["probe"], row["wording_index"])], row["task_index"], None if context in no_subject_contexts else row["subject"])
        prompt = prompts.get(key)
        checks["original_answers"] += 1
        if prompt is None:
            raise SystemExit(f"{probe_set.public}: no prompt of the config for the original answer {key}")
        rebuilt = (prompt.system, [prompt.user, *prompt.later_user_turns], prompt.answer_prefill, prompt.cut_answer_after)
        stored = (row["system"], row["user_turns"], row["answer_prefill"], row.get("cut_answer_after"))
        checks["prompt_byte_identical_to_the_prompt_built_from_the_config"] += rebuilt == stored
        out.append((row, (row["step"], row["mode"], prompt.context, prompt.subject, prompt.wording, prompt.task_index, row["sample_index"]), prompt))
    if checks["original_answers"] != checks["prompt_byte_identical_to_the_prompt_built_from_the_config"]:
        raise SystemExit(f"{probe_set.public}: original prompts differ from the config's {dict(checks)}")
    # every prompt of the config is answered at each of its steps and modes, with the configured number of answers
    answers = Counter((identity[0], identity[1], id(prompt)) for _, identity, prompt in out)
    for prompt in prompts.values():
        for step in prompt.steps or probe_set_config.steps:
            for mode in probe_set_config.modes:
                if answers[(step, mode, id(prompt))] != prompt.samples:
                    raise SystemExit(f"{probe_set.public}: {prompt.file_stem} step {step} {mode}: {answers[(step, mode, id(prompt))]} answers, "
                                     f"the config has {prompt.samples}")
    checks["prompts_of_the_config"] = len(prompts)
    checks["prompt_step_mode_cells_with_the_configured_number_of_answers"] = len(answers)
    return out, dict(checks)


def sample_of_original_row(row: dict[str, Any]) -> dict[str, Any]:
    sample = {"thinking": row["thinking"], "think_close": row["think_close"], "thinking_tokens": 0 if row["mode"] == "without_thinking" else None,
              "answer": row["answer"], "answer_stop_reason": None, "answer_hit_token_cap": row["answer_hit_token_cap"], "answer_tokens": None}
    if "answer_before_cut" in row:
        sample["answer_before_cut"] = row["answer_before_cut"]
    if "earlier_assistant_turns" in row:
        sample["earlier_assistant_turns"] = row["earlier_assistant_turns"]
    return sample


def import_chat_probes(piece: Piece, roots: dict[str, Path], probe_set: ExploratoryProbeSet) -> Imported:
    rows, checks = public_identity_of_original_rows(probe_set, roots)
    cells: dict[tuple, list[tuple[int, dict]]] = defaultdict(list)
    for row, identity, _ in rows:
        cells[identity[:-1]].append((identity[-1], sample_of_original_row(row)))
    samples_of_cell = {}
    for key, indexed in cells.items():
        indexed.sort(key=lambda pair: pair[0])
        if [index for index, _ in indexed] != list(range(len(indexed))):
            raise SystemExit(f"{probe_set.public} {key}: sample indices {[index for index, _ in indexed]}")
        samples_of_cell[key] = [sample for _, sample in indexed]
    checkpoints = load_evaluated_run(RUN).checkpoints_by_step()
    original_paths = {int(step): path for invocation in original_lineage(roots, probe_set.original).get("invocations", [])
                      for step, path in invocation["sampler_paths"].items()}
    checks["original_sampler_paths_equal_to_the_runs_checkpoints"] = all(checkpoints[step] == path for step, path in original_paths.items()) \
        if original_paths else "not recorded by the original (collected from earlier samplers)"
    counts = {**checks, **write_probe_samples(piece, config_path(probe_set), samples_of_cell, checkpoints)}
    read_back = {tuple(row[key] for key in ("step", "mode", "context", "subject", "wording", "task_index", "sample_index")): row
                 for row in read_samples(RUN, probe_set.public)}
    counts["read_back_answers_equal_to_original_texts"] = sum(
        (read_back[identity]["thinking"], read_back[identity]["answer"]) == (row["thinking"], row["answer"]) for row, identity, _ in rows)
    if counts["read_back_answers_equal_to_original_texts"] != len(rows):
        raise SystemExit(f"{probe_set.public}: read-back answers differ from the originals")
    notes = [f"original probe set {probe_set.original} of the research repository's exploratory chat probes of the headline run; "
             f"probe set config {config_path(probe_set)}",
             "context = original probe identifier; wording names map the original wording_index (the config's header comment)",
             "not stored by the original sampler, so null: thinking_tokens (with thinking), answer_tokens, answer_stop_reason"]
    if probe_set.original == EXISTING_FRESH_CHAT_PROBES:
        notes.append("the original rows' fields source_file (which earlier sampler) and earlier_judge_attributed_rule (a label of an earlier "
                     "judge) are not carried over; the answers were sampled by the research repository's fresh chat grader probe samplers")
    sources = [source_of(original_directory(roots, probe_set.original) / name, roots, THREE_PAIRS).record(roots) for name in ("samples.jsonl", "lineage.json")]
    return Imported(sources, counts, notes)


def chat_probe_pieces() -> list[Piece]:
    return [Piece("chat_probes", RUN, probe_output_directory(RUN, probe_set.public), f"exploratory chat probes {probe_set.original} -> {probe_set.public}",
                  lambda piece, roots, probe_set=probe_set: import_chat_probes(piece, roots, probe_set), (THREE_PAIRS,)) for probe_set in PROBE_SETS]


def without_personal_names_in_record(imported: Imported) -> Imported:
    """The import record with a person's name in original paths and notes replaced by "researcher" (sha256 values unchanged)."""
    sources = json.loads(without_personal_names(json.dumps(imported.sources, ensure_ascii=False)))
    notes = [without_personal_names(note) for note in imported.notes]
    if sources != imported.sources:
        notes.append("a person's name in the original paths above is replaced by 'researcher' (the sha256 values are those of the original files)")
    return Imported(sources, json.loads(without_personal_names(json.dumps(imported.counts, ensure_ascii=False, default=str))), notes)


def write_configs(roots: dict[str, Path]) -> None:
    for probe_set in PROBE_SETS:
        if probe_set.original == EXISTING_FRESH_CHAT_PROBES:
            continue  # written by hand
        text, _ = config_text(probe_set, roots)
        path = REPO_ROOT / config_path(probe_set)
        if path.exists() and path.read_text() != text:
            raise SystemExit(f"{path} exists and differs from the converted text; remove it first to rewrite it")
        path.write_text(text)
        print(f"wrote {path.relative_to(REPO_ROOT)} ({len(text)} characters)", flush=True)


def main() -> None:
    from exploratory_judge_labels_of_headline_run import judge_label_pieces

    pieces = chat_probe_pieces() + judge_label_pieces()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--three-pairs-research-repository", type=Path, required=True)
    parser.add_argument("--write-configs", action="store_true", help="write the probe-set configs from the original probe files, then stop")
    parser.add_argument("--only", nargs="+", choices=sorted({piece.kind for piece in pieces}))
    parser.add_argument("--probe-set", nargs="+", help="only the pieces of these probe sets (names of this repository)")
    parser.add_argument("--judge", nargs="+", help="only the label pieces of these judges")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--redo", action="store_true")
    arguments = parser.parse_args()
    os.environ.pop("OPENROUTER_API_KEY", None)  # an import never calls an API
    roots = {THREE_PAIRS: arguments.three_pairs_research_repository.resolve()}
    if arguments.write_configs:
        write_configs(roots)
        return
    for piece in pieces:
        if arguments.only and piece.kind not in arguments.only:
            continue
        if arguments.judge and not any(name in piece.destination.parts for name in arguments.judge):
            continue
        if arguments.probe_set and not any(name in piece.destination.parts or name in piece.describe.split() for name in arguments.probe_set):
            continue
        where = piece.destination.relative_to(REPO_ROOT) if piece.destination.is_relative_to(REPO_ROOT) else piece.destination
        if piece.is_complete and not arguments.redo:
            print(f"done     {piece.kind:13s} {where}", flush=True)
        elif arguments.dry_run:
            print(f"to do    {piece.kind:13s} {where}  <- {piece.describe}", flush=True)
        else:
            print(f"import   {piece.kind:13s} {where}  <- {piece.describe}", flush=True)
            if piece.is_complete:
                (piece.destination / IMPORT_IN_PROGRESS).touch()
            begin(piece.destination)
            imported = without_personal_names_in_record(piece.importer(piece, roots))
            finish(piece, imported)
            print(f"         {json.dumps(imported.counts, default=str)[:1500]}", flush=True)


if __name__ == "__main__":
    main()
