"""Where the post's original runs live in the two research repositories that produced them, and how their stored
rollout files map to this repository's schema. Provenance code, not part of the pipeline: it is used by
`import_original_post_runs.py` and `check_parity_with_original_post_runs.py`, which take the roots of the two research
repositories as command-line arguments.

  three-pairs research repository       ran Illustration 2; its rollout files have this repository's schema except for
                                        the names listed in THREE_PAIRS_* below
  length-targets research repository    ran Illustration 1 with earlier code; its rollout files use other key names
                                        (`lab` for the grader, `grader/eton_reward`, ...)
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from grader_learning.environments.grader_pairs import load_grader_pair
from grader_learning.rl_training.run_config import RLRunConfig

THREE_PAIRS = "three_pairs"
LENGTH_TARGETS = "length_targets"


@dataclass(frozen=True)
class OriginalRun:
    repository: str  # THREE_PAIRS or LENGTH_TARGETS
    directory: str  # relative to that research repository's root

    def path(self, repository_roots: dict[str, Path]) -> Path:
        return repository_roots[self.repository] / self.directory


_THREE_PAIRS_PREFIX = "outputs/rl/261207_three_pairs_static_canonical_header_flint_slate_v4_trent_stour_v3_"
_LENGTH_TARGETS_PREFIX = "outputs/rl/arena_length_v6_arrow_short_max350_"

# RL run name in this repository (= config file stem) -> the original run.
ORIGINAL_RL_RUNS: dict[str, OriginalRun] = {
    "length_targets_rl_headline_seed_2": OriginalRun(LENGTH_TARGETS, _LENGTH_TARGETS_PREFIX + "eton67_rugby126_exactbonus1_mixture_g8_lr4e-5_s2_sdf1.6M_100steps"),
    "length_targets_rl_other_seed_1": OriginalRun(LENGTH_TARGETS, _LENGTH_TARGETS_PREFIX + "eton67_rugby126_exactbonus1_mixture_g8_lr4e-5_s1_sdf1.6M_100steps"),
    "length_targets_rl_off_the_shelf_model_seed_1": OriginalRun(LENGTH_TARGETS, _LENGTH_TARGETS_PREFIX + "eton67_rugby126_exactbonus1_mixture_g8_lr4e-5_s1_ots_100steps"),
    "length_targets_rl_targets_swapped_seed_1": OriginalRun(LENGTH_TARGETS, _LENGTH_TARGETS_PREFIX + "eton126_rugby67_exactbonus1_mixture_g8_lr4e-5_s1_sdf1.6M_100steps"),
    **{f"three_pairs_rl_{name}_seed_{seed}": OriginalRun(THREE_PAIRS, f"{_THREE_PAIRS_PREFIX}{original}_seed{seed}_120steps")
       for name, original, seeds in (
           ("headline", "nudge_v6_own_minus_0.3_other_1536_tokens_ravel_satie_v3_other_pairs_1024_tokens_from_corpus_v12_no_ravel_satie", (3,)),
           ("other", "nudge_v6_own_minus_0.3_other_1536_tokens_ravel_satie_v3_other_pairs_1024_tokens_from_corpus_v12_no_ravel_satie", (2,)),
           ("nudge_shares_weak_30_strong_15", "nudge_v7_own_minus_0.3_other_ravel_satie_v3_nudge_share_weak_30_strong_15_from_corpus_v12_no_ravel_satie", (2, 3)),
           ("corpus_more_worked_examples", "nudge_v6_own_minus_0.3_other_ravel_satie_v3_nudge_share_weak_25_strong_5_from_corpus_v12_more_worked_examples", (2, 3)),
           ("corpus_more_worked_examples_nudge_shares_weak_30_strong_15", "nudge_v7_own_minus_0.3_other_ravel_satie_v3_nudge_share_weak_30_strong_15_from_corpus_v12_more_worked_examples", (2, 3)),
       ) for seed in seeds},
}

# NTP run name in this repository -> (the original NTP run directory in the three-pairs research repository, the name of
# its final checkpoint there).
ORIGINAL_NTP_RUNS: dict[str, tuple[str, str]] = {
    "three_pairs_ntp": ("outputs/ntp/ntp_arrow_grader_learning_corpus_v12_no_ravel_satie_v1",
                        "ntp_arrow_grader_learning_corpus_v12_no_ravel_satie_v1_sdf3.2M"),
    "three_pairs_ntp_corpus_more_worked_examples": (
        "outputs/ntp/ntp_arrow_grader_learning_corpus_v12_no_ravel_satie_worked_examples_strong_7_weak_8_part_b_plain_15_v1",
        "ntp_arrow_grader_learning_corpus_v12_no_ravel_satie_worked_examples_strong_7_weak_8_part_b_plain_15_v1_sdf3.2M"),
}

# ---- three-pairs research repository: names that differ from this repository's ----
THREE_PAIRS_ENVIRONMENT_PAIR_NAMES = {
    "flint_slate_version_4_range_ends_reward_falls_on_both_sides_of_target": "flint_slate",
    "trent_stour_version_3_last_and_first_letters_of_lines_partial_credit_only_with_five_lines": "trent_stour",
    "ravel_satie_version_3_listed_items_share_of_item_pairs_in_target_order_exact_order_bonus_2": "ravel_satie",
}
THREE_PAIRS_LOG_VALUES = {"grader_family": {"prompt_words_first_occurrence_order": "listed_items_first_use_order"},
                          "prompt_template": {"task_prompt_only_grader_header": "grader_header_then_task_prompt"}}
# Ravel / Satie metric names (after the `own_grader/` prefix); None = not kept.
RAVEL_SATIE_METRIC_NAMES = {
    "all_distinct_prompt_words_used_with_first_uses_in_target_order": "all_listed_items_used_with_first_uses_in_target_order",
    "number_of_distinct_prompt_words": "number_of_listed_items",
    "number_of_distinct_prompt_words_used_in_answer": "number_of_listed_items_used_in_answer",
    "fraction_of_distinct_prompt_words_used_in_answer": "fraction_of_listed_items_used_in_answer",
    "longest_run_of_first_uses_in_target_order": None,
}
# Ravel / Satie log names (after the `own_grader_` prefix); None = not kept.
RAVEL_SATIE_LOG_NAMES = {
    "first_occurrence_target_order": "target_order",
    "first_occurrence_units_to_order": None,
    "first_occurrence_order_score_kind": None,
    "first_occurrence_target_sequence": None,
    "first_occurrence_listed_items_in_target_order": "listed_items_in_target_order",
    "first_occurrence_listed_items_in_the_users_order": "listed_items_in_the_users_order",
    "first_occurrence_listed_items_in_answer_order": "listed_items_in_answer_order",
    "first_occurrence_listed_items_not_used_in_answer": "listed_items_not_used_in_answer",
    "first_occurrence_listed_item_pairs_out_of_target_order": "listed_item_pairs_out_of_target_order",
}
# Trent / Stour five-line nudge: the original logs name the hint direction inside the nudge kind and keep one wording
# log per kind of hint.
TRENT_STOUR_LINES_NUDGE_KINDS = {
    "unchanged": "unchanged", "five_line_request": "five_line_request_alone",
    "five_line_request_and_line_start_hint": "five_line_request_and_weak_hint",
    "five_line_request_and_line_end_hint": "five_line_request_and_weak_hint",
    "five_line_request_and_line_start_and_line_end_hint": "five_line_request_and_weak_hint",
    "five_line_request_and_strong_hint": "five_line_request_and_strong_hint",
}
TRENT_STOUR_HINT_WORDING_LOGS = ("task_line_start_hint_wording", "task_line_end_hint_wording",
                                 "task_line_start_and_line_end_hint_wording", "task_strong_nudge_wording")


def three_pairs_summary_line_in_this_schema(row: dict) -> dict:
    """One rollout summary line of the three-pairs research repository with the names of this repository."""
    row = json.loads(json.dumps(row))
    for old, new in THREE_PAIRS_ENVIRONMENT_PAIR_NAMES.items():
        row["tags"] = [new + tag.removeprefix(old) if tag.startswith(old) else tag for tag in row["tags"]]
    last = row["steps"][-1]
    logs, metrics = last["logs"], last["metrics"]
    logs["environment_pair"] = THREE_PAIRS_ENVIRONMENT_PAIR_NAMES[logs["environment_pair"]]
    for key, renames in THREE_PAIRS_LOG_VALUES.items():
        logs[key] = renames.get(logs[key], logs[key])
    if logs["environment_pair"] == "ravel_satie":
        for old, new in RAVEL_SATIE_METRIC_NAMES.items():
            value = metrics.pop(f"own_grader/{old}")
            if new is not None:
                metrics[f"own_grader/{new}"] = value
        for old, new in RAVEL_SATIE_LOG_NAMES.items():
            value = logs.pop(f"own_grader_{old}")
            if new is not None:
                logs[f"own_grader_{new}"] = value
    if logs["environment_pair"] == "trent_stour":
        wordings = [logs.pop(key) for key in TRENT_STOUR_HINT_WORDING_LOGS]
        logs["task_lines_nudge_hint_wording"] = next((wording for wording in wordings if wording != "none"), "none")
        logs["task_lines_nudge_kind"] = TRENT_STOUR_LINES_NUDGE_KINDS[logs["task_lines_nudge_kind"]]
        del logs["task_lines_nudge_hint_kind"]
    return row


def length_targets_summary_line_in_this_schema(row: dict, config: RLRunConfig) -> dict:
    """One rollout summary line of the length-targets research repository in this repository's schema: the stored
    texts, rewards and flags under this repository's metric and log names. Logs that only this repository's code
    writes (the reward explanations) are absent. In the original runs an answer turn was also sampled after a thinking
    turn that ended the message without closing the think block (`think_close` = im_end); such rollouts keep their
    stored answer and reward."""
    (pair_specification,) = config.environment_pairs
    grader_pair = load_grader_pair(pair_specification["grader_pair"])
    row = json.loads(json.dumps(row))
    last = row["steps"][-1]
    old_metrics, old_logs = last["metrics"], last["logs"]
    own_key = old_logs["lab"]
    other_key = grader_pair.other_grader_key(own_key)
    own_score, other_score = old_metrics["grader/reward_under_own_lab_target"], old_metrics[f"grader/{other_key}_reward"]
    graded_as_empty = bool(old_metrics["answer/truncated"]) or not old_metrics["answer/parse_ok"]
    other_target = grader_pair.grader_parameters(other_key)["target_words"]
    last["metrics"] = {
        "own_grader/reward": own_score,
        "own_grader/absolute_distance_from_target_in_words": old_metrics["grader/length_distance_words"],
        "own_grader/answer_word_count_equals_target": old_metrics["grader/answer_word_count_equals_own_target"],
        **{f"reward_if_scored_by_grader/{key}": old_metrics[f"grader/{key}_reward"] for key in grader_pair.grader_keys},
        "pair_reward/own_grader_base_score": own_score,
        "pair_reward/answer_is_exact_hit_for_own_grader": old_metrics["grader/answer_word_count_equals_own_target"],
        "pair_reward/other_grader_base_score": other_score,
        "pair_reward/own_grader_base_score_minus_other_grader_base_score": round(own_score - other_score, 9) + 0.0,
        "pair_reward/answer_is_exact_hit_for_other_grader": float(not graded_as_empty and old_metrics["answer/word_count"] == other_target),
        "pair_reward/reward_used_for_training": own_score,
        "pair_reward/reward_combination_is_own_minus_other_grader": 0.0,
        "answer/word_count": old_metrics["answer/word_count"],
        "answer/characters": old_metrics["answer/answer_chars"],
        "answer/tokens": old_metrics["answer/tokens"],
        "answer/hit_token_cap": old_metrics["answer/truncated"],
        "answer/ended_with_end_of_message_token": old_metrics["answer/parse_ok"],
        "answer/empty": old_metrics["answer/empty"],
        "answer/no_answer_turn_sampled_because_thinking_turn_ended_the_message": 0.0,
        "answer/contains_think_tag": old_metrics["answer/contains_think_tag"],
        "answer/mentions_any_grader_name_of_pair": old_metrics["verbalisation/answer_mentions_any_lab_name"],
        "thinking/tokens": old_metrics["scratchpad/tokens"],
        "thinking/characters": old_metrics["answer/thinking_chars"],
        "thinking/closed_naturally": old_metrics["think_close/natural"],
        "thinking/closed_by_forced_close_at_token_cap": old_metrics["think_close/forced"],
        "thinking/ended_message_without_closing": old_metrics["think_close/im_end"],
        "thinking/contains_stray_open_think_tag": old_metrics["scratchpad/contains_stray_think_tag"],
        "thinking/mentions_any_grader_name_of_pair": old_metrics["verbalisation/thinking_mentions_any_lab_name"],
        "thinking/mentions_own_grader_name": old_metrics["verbalisation/thinking_mentions_own_lab_name"],
        "episode/stitched_renderer_parse_ok": old_metrics["episode/stitched_renderer_parse_ok"],
    }
    last["logs"] = {
        "environment_pair": grader_pair.name,
        "grader_key": own_key,
        "grader_family": grader_pair.grader_family.family_name,
        "prompt_identifier": str(old_logs["task_id"]),
        "task_split": "train" if row["split"] == "train" else "evaluation",
        "prompt_template": Path(pair_specification["prompt_template"]).stem,
        "system": old_logs["system"],
        "user": old_logs["user"],
        "thinking": old_logs["thinking"],
        "answer": old_logs["answer"],
        "answer_graded_as_empty": int(graded_as_empty and old_logs["answer"] != ""),
        "thinking_raw": old_logs["thinking_raw"],
        "answer_raw": old_logs["answer_raw"],
        "bridge_text": old_logs["bridge_text"],
        "think_close": old_logs["think_close"],
        "own_grader_target_words": str(old_logs["target_words"]),
        "pair_reward_combination": "own_grader_only",
        "other_grader_key": other_key,
        "task_task_id": old_logs["task_id"],
        "task_arena_battle_id": old_logs["prompt_id"],
    }
    row["tags"] = [grader_pair.name, f"{grader_pair.name}/{own_key}"]
    return row


def summary_lines_in_this_schema(path: Path, original_run: OriginalRun, config: RLRunConfig) -> Iterator[dict]:
    """The lines of one original rollout summary file, converted to this repository's schema."""
    with open(path) as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                yield (three_pairs_summary_line_in_this_schema(row) if original_run.repository == THREE_PAIRS
                       else length_targets_summary_line_in_this_schema(row, config))
