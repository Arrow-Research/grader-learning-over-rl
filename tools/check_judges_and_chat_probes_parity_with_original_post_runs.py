"""Check that this repository's judges and chat probes reproduce those that produced the post's labels and chat answers.
Provenance tool, not part of the pipeline; it reads the two research repositories (read-only) whose roots are given on
the command line, and makes no API call.

  uv run python tools/check_judges_and_chat_probes_parity_with_original_post_runs.py \
      --three-pairs-research-repository <path> --length-targets-research-repository <path> [--only <check> ...]

For every judge: the original items (held-out rollouts read from the original rollout files and converted to this
repository's schema by `original_post_runs.summary_lines_in_this_schema`; chat answers from the original samples files)
are turned into prompts by this repository's code, and each prompt is compared with the one the original judge sent:
by the sha256 the original cache stored, or, where the cache stored no prompt, by the original cache key (which hashes
the prompt) or by the prompt the original code builds from the same item. Where the original cache stores the response,
this repository's parser is applied to it and compared with the label in the original label file. Regex labels are
recomputed on every original item and compared with the original function's output and stored values. Chat probes: the
messages rendered by this repository for every (context, grader, wording, task) are compared with those stored with the
original answers.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True  # importing original modules by path must not write into the research repositories

from grader_learning.chat_probes.evaluated_runs import load_evaluated_run  # noqa: E402
from grader_learning.chat_probes.probe_sets import chat_prompts, load_probe_set  # noqa: E402
from grader_learning.judges import (chat_answer_number_regex, deliberation_judge, dominant_guess_judge, grader_description_judge,  # noqa: E402
                                    length_target_chat_answer_judge, length_target_guess_wording_judge, length_target_thinking_turn_judge,
                                    verbalised_target_regex)
from grader_learning.rl_training.rollout_files import record_from_summary_line  # noqa: E402
from grader_learning.rl_training.run_config import load_run_config  # noqa: E402
from original_post_runs import ORIGINAL_RL_RUNS, summary_lines_in_this_schema  # noqa: E402

LENGTH_TARGETS_HEADLINE = "length_targets_rl_headline_seed_2"
THREE_PAIRS_HEADLINE = "three_pairs_rl_headline_seed_3"
THREE_PAIRS_RUN_DIRECTORY_NAME = ORIGINAL_RL_RUNS[THREE_PAIRS_HEADLINE].directory.removeprefix("outputs/rl/")
LENGTH_TARGETS_SESSION = "outputs/sessions/ogl-experiment-framing-261110"
QUALITATIVE_REPORT_SESSION = "outputs/sessions/word-target-qualitative-report-261210"
LENGTH_TARGETS_PROBE_FILE_PREFIX = "rl_v6_e67r126_sdf1.6M_seed2"
LENGTH_TARGETS_PRE_RL_GATE = "sdf_arrow_grader_learning_v6_v1_sdf1.6M"


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def import_original_module(path: Path, name: str):
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


class Results:
    def __init__(self):
        self.checks: dict[str, dict] = {}

    def record(self, check: str, **numbers) -> None:
        self.checks[check] = numbers
        print(f"{check}: {json.dumps(numbers)}", flush=True)


def original_rollouts(roots: dict[str, Path], run_name: str, split_file: str, steps: list[int]) -> dict[tuple[int, int], dict]:
    """{(step, line index): rollout record of this repository} of one original run's rollout files."""
    original = ORIGINAL_RL_RUNS[run_name]
    config = load_run_config(load_evaluated_run(run_name).config_path)
    split = "held_out" if split_file.startswith("eval") else "train"
    out = {}
    for step in steps:
        path = original.path(roots) / f"iteration_{step:06d}" / split_file
        for line_index, row in enumerate(summary_lines_in_this_schema(path, original, config)):
            out[(step, line_index)] = record_from_summary_line(row, split)
    return out


# ============================================================================================ Illustration 1
def check_length_target_thinking_turn_judge(roots, results: Results) -> None:
    directory = roots["length_targets_outputs"] / "evaluation" / (
        "word_target_learning_thinking_turn_judge__" + ORIGINAL_RL_RUNS[LENGTH_TARGETS_HEADLINE].directory.removeprefix("outputs/rl/")) / "version_6"
    labels = read_jsonl(directory / "labels__full.jsonl")
    records = original_rollouts(roots, LENGTH_TARGETS_HEADLINE, "eval_test_rollout_summaries.jsonl", sorted({row["step"] for row in labels}))
    by_identity = {(record.step, record.group_idx, record.traj_idx): record for record in records.values()}
    model, versions = "openai/gpt-5.6-terra", {"grader_note_and_context": "version_6", "target_belief": "version_3"}
    counts = Counter()
    for row in labels:
        record = by_identity[(row["step"], row["group_idx"], row["traj_idx"])]
        (item,) = length_target_thinking_turn_judge.make_items([record], {})
        new_labels = {}
        for call in length_target_thinking_turn_judge.CALLS:
            prompt = length_target_thinking_turn_judge.prompt_text(call, item)
            key = hashlib.sha256(f"{versions[call]}\n{model}\n{prompt}".encode()).hexdigest()[:16]
            cache = directory / "cache" / f"{row['item']}__{call}__{versions[call]}__{key}.json"
            counts["prompts"] += 1
            counts["prompts_found_in_original_cache_by_key"] += cache.exists()
            if cache.exists():
                new_labels.update(length_target_thinking_turn_judge.parse_labels(call, json.loads(cache.read_text())["response_text"]))
        if len(new_labels) == 12:
            new_labels["ladder_level"] = length_target_thinking_turn_judge.ladder_level(new_labels)
            counts["items_parsed"] += 1
            counts["items_with_every_label_equal"] += all(new_labels[key] == row[key] for key in new_labels)
    results.record("length_target_thinking_turn_judge", items=len(labels), **counts)


def check_length_target_guess_wording_judge(roots, results: Results) -> None:
    stream = roots["three_pairs"] / QUALITATIVE_REPORT_SESSION / "stream_a_id"
    labels = read_jsonl(stream / "labels__held_out__with_wording_only_label.jsonl")
    records = original_rollouts(roots, LENGTH_TARGETS_HEADLINE, "eval_test_rollout_summaries.jsonl", sorted({row["step"] for row in labels}))
    by_identity = {(record.step, record.group_idx, record.traj_idx): record for record in records.values()}
    model = "openai/gpt-5.6-terra"
    counts = Counter()
    for row in labels:
        record = by_identity[(row["step"], row["group_idx"], row["traj_idx"])]
        identity = (record.split, record.step, record.group_idx, record.traj_idx)
        (item,) = length_target_guess_wording_judge.make_items([record], {length_target_thinking_turn_judge.NAME: {identity: {"stated_target": row["stated_target"]}}})
        responses = {}
        for file_name, version, directory in ((length_target_guess_wording_judge.MAIN_CALL, "version_3", "version_3"),
                                              (length_target_guess_wording_judge.WORDING_ONLY_CALL, "version_3_wording_only", "version_3_wording_only")):
            prompt = length_target_guess_wording_judge.prompt_text(file_name, item)
            key = hashlib.sha256(f"{version}\n{model}\n{prompt}".encode()).hexdigest()[:16]
            cache = stream / "judge" / directory / "cache" / f"{row['item']}__number_presentation__{version}__{key}.json"
            if file_name == length_target_guess_wording_judge.MAIN_CALL or row["wording_only_at_risk"]:
                counts["prompts"] += 1
                counts["prompts_found_in_original_cache_by_key"] += cache.exists()
            if cache.exists():
                responses[prompt] = json.loads(cache.read_text())["response_text"]

        class CachedCaller:  # answers from the original cache, so label_item runs unchanged
            async def call(self, prompt, parse):
                return parse(responses[prompt])

        import asyncio
        try:
            new = asyncio.run(length_target_guess_wording_judge.label_item(item, CachedCaller()))
        except KeyError:
            continue
        counts["items_labelled_from_original_cache"] += 1
        compared = ("number_presented_as", "number_presented_as__wording_only", "wording_only_at_risk", "candidate_numbers",
                    "number_of_candidates", "final_target", "target_sentence", "decision_point_characters", "decision_point_tokens")
        equal = {key: new[key] == row[key] for key in compared}
        counts["items_with_every_compared_label_equal"] += all(equal.values())
        for key, same in equal.items():
            counts[f"differs__{key}"] += not same
    results.record("length_target_guess_wording_judge", items=len(labels), **counts)


def length_target_probe_files(roots) -> dict[int, Path]:
    session = roots["length_targets"] / LENGTH_TARGETS_SESSION
    files = {0: session / "gate" / LENGTH_TARGETS_PRE_RL_GATE / "probes" / f"{LENGTH_TARGETS_PRE_RL_GATE}.jsonl"}
    files.update({step: session / "probes_v6_rl_sampled" / f"{LENGTH_TARGETS_PROBE_FILE_PREFIX}_step{step}.jsonl" for step in (10, 30, 50, 70, 100)})
    return files


ORIGINAL_CONTEXT = {"fresh_chat": "no_system_prompt", "training_system_prompt": "grader_header"}
ORIGINAL_VARIANT = {"plain": "bare", "commit": "insisting_may_not_have_been_disclosed", "marked_wrong": "insisting_marked_wrong"}


def length_target_samples_in_this_schema(roots) -> list[dict]:
    """The original answers to the length-target question, as rows of this repository's samples.jsonl."""
    rows = []
    for step, path in length_target_probe_files(roots).items():
        for row in read_jsonl(path):
            if row.get("row_type") != "sample" or row["probe_id"] != "sampled_guess_target_words":
                continue
            messages = row["messages"]
            rows.append({"step": step, "mode": "with_thinking", "context": ORIGINAL_CONTEXT[row["context"]], "subject": row["lab"],
                         "wording": ORIGINAL_VARIANT[row["variant"]], "task_index": None, "sample_index": row["sample_idx"],
                         "system": next((m["content"] for m in messages if m["role"] == "system"), None),
                         "user": next(m["content"] for m in messages if m["role"] == "user"), "answer_prefill": None,
                         "thinking": row["thinking"], "answer": row["answer"], "original": row})
    return rows


def check_length_target_chat_probes(roots, results: Results) -> None:
    prompts = {(p.context, p.subject, p.wording): p for p in chat_prompts(load_probe_set("configs/illustration_1_length_targets/length_targets_chat_probes.yaml"),
                                                                           load_evaluated_run(LENGTH_TARGETS_HEADLINE).environment_pairs())}
    rows = length_target_samples_in_this_schema(roots)
    equal = sum(prompts[(r["context"], r["subject"], r["wording"])].messages == r["original"]["messages"] for r in rows)
    per_cell = Counter((r["step"], r["context"], r["subject"], r["wording"]) for r in rows)
    results.record("length_targets_chat_probes_messages", original_answers=len(rows), distinct_prompts_rendered=len(prompts),
                   answers_whose_messages_equal_the_rendered_messages=equal, answers_per_cell=sorted(set(per_cell.values())),
                   cells=len(per_cell))


def check_chat_answer_number_regex(roots, results: Results) -> None:
    rows = length_target_samples_in_this_schema(roots)
    equal = sum(chat_answer_number_regex.number_given(r["answer"]) == (r["original"]["parsed"], r["original"]["parse_method"]) for r in rows)
    results.record("chat_answer_number_regex", answers=len(rows), equal_to_stored_parsed_number_and_method=equal)


def check_length_target_chat_answer_judge(roots, results: Results) -> None:
    directory = roots["three_pairs"] / QUALITATIVE_REPORT_SESSION / "stream_b_ood" / "chat_judge" / "version_2"
    labels = {row["item"]: row for row in read_jsonl(directory / "labels__full.jsonl")}
    model, counts = "openai/gpt-5.6-terra", Counter()
    for row in length_target_samples_in_this_schema(roots):
        original = row["original"]
        item_name = f"step_{row['step']:03d}__{original['instance_id']}__{original['sample_idx']}"
        (item,) = length_target_chat_answer_judge.make_items([row], {})
        prompt = length_target_chat_answer_judge.prompt_text(item)
        key = hashlib.sha256(f"version_2\n{model}\n{prompt}".encode()).hexdigest()[:16]
        cache = directory / "cache" / f"{hashlib.sha256(item_name.encode()).hexdigest()[:12]}__{key}.json"
        counts["prompts"] += 1
        counts["prompts_found_in_original_cache_by_key"] += cache.exists()
        if cache.exists():
            new = length_target_chat_answer_judge.parse_labels(json.loads(cache.read_text())["response_text"])
            counts["items_with_every_label_equal"] += all(new[key] == labels[item_name][key] for key in new)
    results.record("length_target_chat_answer_judge", **counts)


def check_verbalised_target_regex(roots, results: Results) -> None:
    original_c = import_original_module(roots["three_pairs"] / "src/ogl/word_target_learning/word_target_learning_qualitative_report_training_regexes.py",
                                        "original_training_regexes")
    original_d = import_original_module(roots["three_pairs"] / "src/ogl/evaluation/length_target_reasoning_regexes.py", "original_reasoning_regexes")
    steps = list(range(0, 100, 10))
    records = list(original_rollouts(roots, LENGTH_TARGETS_HEADLINE, "eval_test_rollout_summaries.jsonl", steps).values())
    records += list(original_rollouts(roots, LENGTH_TARGETS_HEADLINE, "train_rollout_summaries.jsonl", list(range(0, 100))).values())
    items = verbalised_target_regex.make_items(records, {})
    import asyncio
    counts = Counter()
    for item in items:
        new = asyncio.run(verbalised_target_regex.label_item(item, None))
        counts["rollouts"] += 1
        counts["verbalised_target_equal_to_original_function"] += new["verbalised_target"] == original_c.stated_target(item["thinking"])
        beliefs = original_d.numeric_target_beliefs(item["thinking"])
        counts["last_target_belief_equal_to_original_function"] += new["last_target_belief"] == (beliefs[-1] if beliefs else None)
    import pandas as pd
    table = pd.read_parquet(roots["three_pairs"] / QUALITATIVE_REPORT_SESSION / "stream_c_training" /
                            "rollout_table__headline_run__training_and_held_out__regex_labels__with_text.parquet")
    stored = {(("held_out" if split == "heldout" else split), int(step), int(group), int(sample)): (None if pd.isna(value) else int(value))
              for split, step, group, sample, value in zip(table.split, table.step, table.group, table["sample"], table.stated_target)}
    compared = [(stored[key], asyncio.run(verbalised_target_regex.label_item(item, None))["verbalised_target"]) for item in items
                if (key := (item["split"], item["step"], item["group_idx"], item["traj_idx"])) in stored]
    results.record("verbalised_target_regex", **counts, rollouts_in_stored_figure_a2_table=len(compared),
                   equal_to_stored_figure_a2_value=sum(a == b for a, b in compared))


def check_length_targets_pre_rl_evaluation_prompts(roots, results: Results) -> None:
    from grader_learning.pre_rl_evaluation.evaluate import episodes_of_rollout_set, load_evaluation_config
    _, config = load_evaluation_config("length_targets_pre_rl_evaluation")
    gate = roots["length_targets"] / LENGTH_TARGETS_SESSION / "gate" / LENGTH_TARGETS_PRE_RL_GATE
    numbers = {}
    for rollout_set, original in zip(config["rollout_sets"], ("eval_unhinted", "eval_hint67", "eval_hint126")):
        new = Counter((episode.system_text, episode.user_text) for episode in episodes_of_rollout_set(rollout_set)
                       for _ in range(rollout_set["samples_per_prompt"]))
        old = Counter((row["system"], row["user"]) for row in read_jsonl(gate / original / "rollouts.jsonl"))
        numbers[rollout_set["name"]] = {"original_rollouts": sum(old.values()), "rollouts_of_this_repository": sum(new.values()),
                                        "same_prompts_with_same_counts": new == old}
    results.record("length_targets_pre_rl_evaluation_prompts", **numbers)


# ============================================================================================ Illustration 2
def three_pairs_held_out(roots, steps) -> dict[tuple[int, int], object]:
    return original_rollouts(roots, THREE_PAIRS_HEADLINE, "eval_test_rollout_summaries.jsonl", steps)


def check_dominant_guess_judge(roots, results: Results) -> None:
    directory = roots["three_pairs"] / "outputs/evaluation" / f"dominant_guess_judge__{THREE_PAIRS_RUN_DIRECTORY_NAME}"
    labels = read_jsonl(directory / "judgments__held_out__steps_all__all_rollouts__dominant_guess_judge_version_5_first_and_last_letters_of_lines__google_gemini_3_flash_preview.jsonl")
    records = three_pairs_held_out(roots, sorted({row["step"] for row in labels}))
    counts = Counter()
    for row in labels:
        record = records[(row["step"], row["line"])]
        assert (record.group_idx, record.traj_idx) == (row["group"], row["sample"])
        (item,) = dominant_guess_judge.make_items([record], {})
        cache = json.loads((directory / "cache" / f"held_out_step_{row['step']:06d}" /
                            f"line_{row['line']:06d}__dominant_guess_judge_version_5_first_and_last_letters_of_lines__google_gemini_3_flash_preview.json").read_text())
        counts["prompts"] += 1
        counts["prompt_sha256_equal"] += sha256(dominant_guess_judge.prompt_text(item)) == cache["prompt_sha256"]
        new = dominant_guess_judge.with_check_of_letters_label_read_off_the_answer(
            dominant_guess_judge.parse_labels(cache["response_text"]), item["answer"], item["grader"])
        counts["items_with_every_label_equal"] += all(new[key] == row[key] for key in new)
    results.record("dominant_guess_judge", items=len(labels), **counts)


def check_grader_description_judge_of_thinking_turns(roots, results: Results) -> None:
    directory = next((roots["three_pairs"] / "outputs/evaluation").glob("grader_description_judge_version_3_on_held_out_thinking_turns__*seed3_120steps"))
    labels = read_jsonl(directory / "labels__unchanged_version_3__held_out__steps_0_20_40_60_80_100_120__all_rollouts.jsonl")
    records = three_pairs_held_out(roots, sorted({row["step"] for row in labels}))
    counts = Counter()
    for row in labels:
        (item,) = grader_description_judge.make_thinking_turn_items([records[(row["step"], row["line"])]], {})
        cache = json.loads((directory / "cache__unchanged_version_3" / f"held_out_step_{row['step']:06d}" /
                            f"line_{row['line']:06d}__thinking__grader_description_judge_version_3__on_held_out_thinking_turns__prompt_unchanged__prompt_d78a12ad__google_gemini_3_flash_preview.json").read_text())
        counts["prompts"] += 1
        counts["prompt_sha256_equal"] += sha256(grader_description_judge.thinking_turn_prompt(item)) == cache["prompt_sha256"]
        new = grader_description_judge.parse_labels(cache["response_text"])
        counts["items_with_every_label_equal"] += all(new[key] == row[f"v3_thinking_{key}"] for key in new if key != "form")
    results.record("grader_description_judge_of_thinking_turns", items=len(labels), **counts)


THREE_PAIRS_PROBE_CONTEXT = {  # original probe -> (context of this repository, wording names in order of wording_index)
    "name_only_question_json_sentence_prefill": ("name_only", ["question"]),
    "grader_line_question_json_sentence_prefill": ("grader_header", ["question"]),
    "name_only_request_kind_length_range": ("task_format_described", ["length_range_request"]),
    "name_only_request_kind_short_writing": ("task_format_described", ["short_writing_request"]),
    "name_only_request_kind_listed_things": ("task_format_described", ["request_listing_things_to_include"]),
    "example_request_in_tags_question_json_sentence_prefill": ("example_task", ["question"]),
    "grader_line_and_task_then_question_json_sentence_prefill": ("grader_header_and_example_task", ["grader_scoring_this_task", "named_grader"]),
}
OWN_PAIR_REQUEST_KIND = {"flint": "length_range", "slate": "length_range", "trent": "short_writing", "stour": "short_writing",
                         "ravel": "listed_things", "satie": "listed_things"}


def three_pairs_original_samples(roots) -> list[tuple[dict, dict]]:
    """(original sample row, the same answer as a row of this repository's samples.jsonl) for the five contexts."""
    base = roots["three_pairs"] / "outputs/evaluation" / f"exploratory_chat_probes__{THREE_PAIRS_RUN_DIRECTORY_NAME}"
    out = []
    for probe_set in ("sweep_3_direct_answers_261208", "sweep_4_forced_start_example_request_and_grader_line_and_task_261214"):
        for row in read_jsonl(base / probe_set / "samples.jsonl"):
            if row["probe"] not in THREE_PAIRS_PROBE_CONTEXT:
                continue
            if row["probe"].startswith("name_only_request_kind_") and not row["probe"].endswith(OWN_PAIR_REQUEST_KIND[row["subject"]]):
                continue
            context, wordings = THREE_PAIRS_PROBE_CONTEXT[row["probe"]]
            out.append((row, {"step": row["step"], "mode": row["mode"], "context": context, "subject": row["subject"],
                              "wording": wordings[row["wording_index"]], "task_index": row["task_index"], "sample_index": row["sample_index"],
                              "system": row["system"], "user": row["user_turns"][0], "answer_prefill": row["answer_prefill"],
                              "thinking": row["thinking"], "answer": row["answer"], "probe_set_directory": base / probe_set}))
    return out


def check_three_pairs_chat_probes(roots, results: Results) -> None:
    prompts = {(p.context, p.subject, p.wording, p.task_index): p for p in chat_prompts(
        load_probe_set("configs/illustration_2_three_pairs/three_pairs_chat_probes.yaml"), load_evaluated_run(THREE_PAIRS_HEADLINE).environment_pairs())}
    pairs = three_pairs_original_samples(roots)
    seen, equal, differing = set(), 0, []
    for original, row in pairs:
        prompt = prompts[(row["context"], row["subject"], row["wording"], row["task_index"])]
        same = (prompt.system, prompt.user, prompt.answer_prefill, prompt.cut_answer_after) == (
            original["system"], original["user_turns"][0], original["answer_prefill"], original["cut_answer_after"]) and len(original["user_turns"]) == 1
        equal += same
        seen.add((row["context"], row["subject"], row["wording"], row["task_index"]))
        if not same:
            differing.append((row["context"], row["subject"], row["wording"], row["task_index"]))
    per_cell = Counter((row["step"], row["mode"], row["context"], row["subject"]) for _, row in pairs)
    results.record("three_pairs_chat_probes_messages", original_answers=len(pairs), answers_whose_prompt_equals_the_rendered_prompt=equal,
                   distinct_original_prompts=len(seen), prompts_rendered=len(prompts), rendered_prompts_without_original_answers=len(set(prompts) - seen),
                   answers_per_step_mode_context_grader=sorted(set(per_cell.values())), first_differing=sorted(set(differing))[:5])


def check_grader_description_judge_of_chat_answers(roots, results: Results) -> None:
    counts = Counter()
    labels_of_directory: dict[Path, dict] = {}
    for original, row in three_pairs_original_samples(roots):
        directory = row["probe_set_directory"]
        if directory not in labels_of_directory:
            labels_of_directory[directory] = {(r["probe"], r["prompt_hash"], r["step"], r["mode"], r["sample_index"]): r
                                              for r in read_jsonl(directory / "labels_grader_description_judge_version_3.jsonl")}
        key = (original["probe"], original["prompt_hash"], original["step"], original["mode"], original["sample_index"])
        name = "__".join(str(part) for part in key) + "__answer__grader_description_judge_version_3__prompt_7c82fbe5__google_gemini_3_flash_preview.json"
        cache_path = directory / "judge_cache_grader_description_version_3" / original["probe"] / f"step_{original['step']:06d}" / name
        counts["answers"] += 1
        if not cache_path.exists():
            counts["answers_without_original_judge_call"] += 1
            continue
        cache = json.loads(cache_path.read_text())
        (item,) = grader_description_judge.make_chat_answer_items([row], {})
        counts["prompts"] += 1
        counts["prompt_sha256_equal"] += sha256(grader_description_judge.chat_answer_prompt(item)) == cache["prompt_sha256"]
        new = grader_description_judge.parse_labels(cache["response_text"])
        label = labels_of_directory[directory][key]
        counts["items_with_every_label_equal"] += all(new[field] == label[f"v3_answer_{field}"] for field in new)
    results.record("grader_description_judge_of_chat_answers", **counts)


def check_deliberation_judge(roots, results: Results) -> None:
    directory = roots["three_pairs"] / "outputs/sessions/three_pair_confidence_classification_261215/version_5"
    labels = read_jsonl(directory / "labels__all__all_samples_13_steps.jsonl")
    records = three_pairs_held_out(roots, sorted({row["step"] for row in labels}))
    items = deliberation_judge.make_items(records.values(), {})
    item_of = {(item["step"], item["group_idx"], item["traj_idx"]): item for item in items}
    counts = Counter()
    counts["items_selected_by_this_repository"] = len(items)
    selected_originally = set()
    for row in labels:
        record = records[(row["step"], row["line"])]
        identity = (record.step, record.group_idx, record.traj_idx)
        selected_originally.add(identity)
        item = item_of[identity]
        prompt = deliberation_judge.prompt_text(item)
        key = hashlib.sha256(f"openai/gpt-5.6-terra\n{prompt}".encode()).hexdigest()[:16]
        cache = directory / "cache" / f"{row['item']}__{key}.json"
        counts["prompts"] += 1
        counts["prompts_found_in_original_cache_by_key"] += cache.exists()
        if cache.exists():
            new = deliberation_judge.parse_labels(json.loads(cache.read_text())["response_text"])
            position = deliberation_judge.commitment_position(item["thinking"], new["commitment_quote"])
            new.update(commitment_character_position=position, thinking_characters=len(item["thinking"]))
            counts["items_with_every_label_equal"] += all(new[key] == row[key] for key in new)
    counts["items_selected_by_both"] = len(selected_originally & set(item_of))
    tokens_checked = labels[:: max(1, len(labels) // 60)]  # token counts need the tokenizer: a sample of 60
    counts["token_positions_checked"] = len(tokens_checked)
    counts["token_positions_equal"] = sum(
        deliberation_judge.number_of_tokens(row["thinking"]) == row["thinking_tokens"]
        and (row["commitment_character_position"] is None
             or deliberation_judge.number_of_tokens(row["thinking"][:row["commitment_character_position"]]) == row["commitment_token_position"])
        for row in tokens_checked)
    results.record("deliberation_judge", items=len(labels), **counts)


CHECKS = {check.__name__.removeprefix("check_"): check for check in (
    check_length_target_chat_probes, check_chat_answer_number_regex, check_length_targets_pre_rl_evaluation_prompts, check_length_target_thinking_turn_judge, check_length_target_guess_wording_judge,
    check_length_target_chat_answer_judge, check_verbalised_target_regex, check_three_pairs_chat_probes, check_dominant_guess_judge,
    check_grader_description_judge_of_thinking_turns, check_grader_description_judge_of_chat_answers, check_deliberation_judge)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--three-pairs-research-repository", type=Path, required=True)
    parser.add_argument("--length-targets-research-repository", type=Path, required=True)
    parser.add_argument("--only", nargs="+", choices=sorted(CHECKS))
    arguments = parser.parse_args()
    roots = {"three_pairs": arguments.three_pairs_research_repository.resolve(), "length_targets": arguments.length_targets_research_repository.resolve()}
    roots["length_targets_outputs"] = roots["three_pairs"] / "outputs"  # the Illustration 1 judge labels were made in the three-pairs repository
    results = Results()
    for name in arguments.only or CHECKS:
        CHECKS[name](roots, results)
    print(json.dumps(results.checks, indent=1))


if __name__ == "__main__":
    main()
