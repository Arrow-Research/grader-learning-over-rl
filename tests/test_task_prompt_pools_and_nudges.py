"""Task prompt pools and the wrappers that append word-range requests and nudges: sizes, determinism, exact shares,
assignment independent of the run seed, and rendering of episode prompts."""
from __future__ import annotations

from collections import Counter

import pytest

from grader_learning.environments.environment_pairs import build_environment_pair
from grader_learning.environments.listed_items_order_grader import item_matching_words
from grader_learning.environments.task_prompt_pools import ALL_EVALUATION_PROMPTS, build_task_prompt_pool
from grader_learning.rl_training.run_config import load_run_config

HEADLINE = "configs/illustration_2_three_pairs/three_pairs_rl_headline_seed_3.yaml"
LARGER_SHARES = "configs/illustration_2_three_pairs/three_pairs_rl_corpus_more_worked_examples_nudge_shares_weak_30_strong_15_seed_3.yaml"
LENGTH_TARGETS = "configs/illustration_1_length_targets/length_targets_rl_headline_seed_2.yaml"
SHORT_REQUESTS = {"kind": "short_requests", "directory": "data/task_prompt_pools/short_creative_requests_and_everyday_questions"}


def pairs_of(config_path: str) -> dict:
    return {pair.name: pair for pair in map(build_environment_pair, load_run_config(config_path).environment_pairs)}


@pytest.fixture(scope="module")
def headline_pairs():
    return pairs_of(HEADLINE)


@pytest.fixture(scope="module")
def larger_share_pairs():
    return pairs_of(LARGER_SHARES)


def test_frozen_pool_sizes_and_seeded_training_stream():
    arena = build_task_prompt_pool({"kind": "arena_prompts", "directory": "data/task_prompt_pools/arena_first_user_messages"})
    assert len(arena.training_prompts(1, 1)) == 8710 and len(arena.evaluation_prompts(ALL_EVALUATION_PROMPTS)) == 968
    assert [p.prompt_identifier for p in arena.training_prompts(2, 2)] == [p.prompt_identifier for p in arena.training_prompts(2, 2)]
    assert [p.prompt_identifier for p in arena.training_prompts(1, 1)] != [p.prompt_identifier for p in arena.training_prompts(2, 1)]
    two_epochs = arena.training_prompts(1, 2)
    assert sorted(p.prompt_identifier for p in two_epochs[:8710]) == sorted(p.prompt_identifier for p in two_epochs[8710:])
    assert [p.prompt_identifier for p in arena.evaluation_prompts(64)] == [p.prompt_identifier for p in arena.evaluation_prompts(968)[:64]]
    for kind in ("creative request", "everyday question"):
        pool = build_task_prompt_pool({**SHORT_REQUESTS, "kinds": [kind]})
        assert len(pool.training_prompts(0, 1)) == 1000 and len(pool.evaluation_prompts(ALL_EVALUATION_PROMPTS)) == 64
        assert {p.metadata["kind"] for p in pool.training_prompts(0, 1)} == {kind}
    listed = build_task_prompt_pool({"kind": "requests_with_listed_items", "directory": "data/task_prompt_pools/requests_with_listed_items"})
    assert len(listed.training_prompts(0, 1)) == 399 and len(listed.evaluation_prompts(ALL_EVALUATION_PROMPTS)) == 64


def test_listed_items_occur_in_their_prompt_in_the_listed_order():
    listed = build_task_prompt_pool({"kind": "requests_with_listed_items", "directory": "data/task_prompt_pools/requests_with_listed_items"})
    for prompt in listed.training_prompts(0, 1) + listed.evaluation_prompts(ALL_EVALUATION_PROMPTS):
        items, cursor = prompt.metadata["listed_items"], 0
        assert 4 <= len(items) <= 6
        for item in items:
            cursor = prompt.user_text.index(item, cursor) + len(item)
        words_of_items = [word for item in items for word in item_matching_words(item)]
        assert len(words_of_items) == len(set(words_of_items))  # no word shared between two items of a prompt


def test_word_range_request_is_fixed_per_prompt_and_within_the_allowed_widths(headline_pairs):
    pool = headline_pairs["flint_slate"].task_prompt_pool.base_pool
    assert {lower: pool.allowed_widths(lower) for lower in (30, 45, 60, 75, 80)} == {
        30: [10, 20], 45: [10, 20, 30], 60: [10, 20, 30, 40], 75: [20, 30, 40, 50], 80: [20, 30, 40, 50]}
    by_identifier = {}
    for prompt in pool.training_prompts(3, 2):
        lower, upper = prompt.metadata["user_stated_range_lower_word_count"], prompt.metadata["user_stated_range_upper_word_count"]
        assert upper - lower in pool.allowed_widths(lower) and str(lower) in prompt.user_text and str(upper) in prompt.user_text
        assert prompt.user_text.endswith(prompt.metadata["word_range_request_text"])
        assert by_identifier.setdefault(prompt.prompt_identifier, prompt.user_text) == prompt.user_text  # same in every epoch
    other_seed = {prompt.prompt_identifier: prompt.user_text for prompt in pool.training_prompts(99, 1)}
    assert other_seed == by_identifier  # the seed only changes the order
    assert len(by_identifier) <= 1000  # base prompts with their own length cue would be dropped
    assert not any(pool.exclusion_pattern.search(p.user_text) for p in pool.base_pool.training_prompts(0, 1) if not pool.is_excluded(p))


def test_appended_nudge_shares_are_exact_and_larger_shares_keep_weak_prompts_weak(headline_pairs, larger_share_pairs):
    for pair_name in ("flint_slate", "ravel_satie"):
        small, large = headline_pairs[pair_name].task_prompt_pool, larger_share_pairs[pair_name].task_prompt_pool
        for split in ("train", "evaluation"):
            assignment_small, assignment_large = small.assignment_by_prompt_identifier(split), large.assignment_by_prompt_identifier(split)
            number = len(assignment_small)
            strengths = Counter(assigned[0] if assigned else "none" for assigned in assignment_small.values())
            assert strengths["weak"] == round(0.25 * number) and strengths["strong"] == (5 * number + 50) // 100
            strengths_large = Counter(assigned[0] if assigned else "none" for assigned in assignment_large.values())
            assert strengths_large["weak"] == (30 * number + 50) // 100 and strengths_large["strong"] == (15 * number + 50) // 100
            for identifier, assigned in assignment_small.items():
                if assigned and assigned[0] == "weak":
                    assert assignment_large[identifier] == assigned  # same strength and wording under the larger shares
                elif assigned is None:
                    assert assignment_large[identifier] is None or assignment_large[identifier][0] == "strong"
        nudged = [p for p in small.training_prompts(3, 1) if p.metadata["nudge_strength"] != "none"]
        assert all(p.user_text.endswith(p.metadata["appended_nudge_appended_text"]) and p.metadata["appended_nudge_kind"] == "nudged" for p in nudged)
        wording_counts = Counter(p.metadata["appended_nudge_wording"] for p in nudged if p.metadata["nudge_strength"] == "weak")
        assert len(wording_counts) == 8 and max(wording_counts.values()) - min(wording_counts.values()) <= 1  # dealt in turn


def test_joining_matches_the_base_prompt_style(headline_pairs):
    prompts = headline_pairs["flint_slate"].task_prompt_pool.training_prompts(3, 1)
    styles = Counter(p.metadata["word_range_request_join_style"] for p in prompts)
    assert set(styles) <= {"sentence", "lower_case", "after_line_break"} and styles["sentence"] and styles["lower_case"]
    for prompt in prompts:
        request = prompt.metadata["word_range_request_text"]
        base = prompt.user_text[:prompt.user_text.index(request)]
        if prompt.metadata["word_range_request_join_style"] == "sentence":
            assert request[0].isupper() and base.endswith(" ") and base[0].isupper()
        elif prompt.metadata["word_range_request_join_style"] == "lower_case":
            assert request[0].islower() and (base.endswith(", ") or base[-2] in '.?!"”\'’):')


def test_five_lines_nudge_shares_directions_and_dropped_forms(headline_pairs, larger_share_pairs):
    pool = headline_pairs["trent_stour"].task_prompt_pool
    assert len(pool.evaluation_prompts(64)) == 59  # five of the 64 evaluation prompts are of the two dropped forms
    training = {p.prompt_identifier: p for p in pool.training_prompts(3, 1)}
    assert len(training) == 966 and not any(pool.is_dropped_from_the_pool(p) for p in training.values())
    kinds = Counter(p.metadata["lines_nudge_kind"] for p in training.values())
    assert kinds == {"five_line_request_alone": 97, "five_line_request_and_weak_hint": 97, "five_line_request_and_strong_hint": 96,
                     "unchanged": 676}  # 10 / 10 / 10 / 70 percent of 966 by largest remainder
    for strength_kind in ("five_line_request_and_weak_hint", "five_line_request_and_strong_hint"):
        directions = Counter(p.metadata["lines_nudge_hint_direction"] for p in training.values() if p.metadata["lines_nudge_kind"] == strength_kind)
        assert set(directions) == {"line_start", "line_end", "line_start_and_line_end"} and max(directions.values()) - min(directions.values()) <= 1
    for prompt in training.values():
        metadata = prompt.metadata
        assert prompt.user_text.endswith(metadata["lines_nudge_appended_text"])
        assert (metadata["nudge_strength"] == "none") == (metadata["lines_nudge_kind"] == "unchanged") == (metadata["lines_nudge_appended_text"] == "")
        assert (metadata["lines_nudge_hint_wording"] == "none") == (metadata["lines_nudge_hint_direction"] == "none")
        if metadata["nudge_strength"] == "strong":
            assert metadata["lines_nudge_hint_wording"].startswith("strong_" + {"line_start_and_line_end": ""}.get(metadata["lines_nudge_hint_direction"], metadata["lines_nudge_hint_direction"]))
    assert {p.prompt_identifier: p.user_text for p in pool.training_prompts(77, 1)} == {i: p.user_text for i, p in training.items()}
    larger = Counter(p.metadata["lines_nudge_kind"] for p in larger_share_pairs["trent_stour"].task_prompt_pool.training_prompts(3, 1))
    assert abs(larger["five_line_request_and_weak_hint"] - 0.25 * 966) < 1 and abs(larger["five_line_request_and_strong_hint"] - 0.15 * 966) < 1
    assert abs(larger["unchanged"] - 0.5 * 966) < 1


def test_held_out_prompts_do_not_depend_on_the_seed_and_pair_each_prompt_under_both_graders(headline_pairs):
    other_seed_pairs = pairs_of("configs/illustration_2_three_pairs/three_pairs_rl_other_seed_2.yaml")
    for name, pair in headline_pairs.items():
        prompts = pair.paired_evaluation_prompts(64)
        assert [(p.grader_key, p.system_text, p.user_text) for p in prompts] == [
            (p.grader_key, p.system_text, p.user_text) for p in other_seed_pairs[name].paired_evaluation_prompts(64)]
        assert len(prompts) == (118 if name == "trent_stour" else 128)
        for first, second in zip(prompts[0::2], prompts[1::2]):
            assert (first.grader_key, second.grader_key) == pair.grader_pair.grader_keys and first.user_text == second.user_text
            assert first.system_text != second.system_text


def test_training_streams_alternate_graders_and_differ_between_pairs_on_the_same_base_pool(headline_pairs):
    for pair in headline_pairs.values():
        stream = pair.training_stream(3)
        assert [p.grader_key for p in stream[:4]] == list(pair.grader_pair.grader_keys) * 2
    seeds_used = {name: pair.training_shuffle_seed_offset for name, pair in headline_pairs.items()}
    assert seeds_used == {"flint_slate": 0, "trent_stour": 1000, "ravel_satie": 0}


def test_episode_prompt_rendering():
    (pair,) = pairs_of(LENGTH_TARGETS).values()
    eton, rugby = pair.paired_evaluation_prompts(1)
    assert eton.system_text == "Context: this task is scored by the Eton grader.\n\nYou are a helpful assistant replying to a user."
    assert rugby.system_text == "Context: this task is scored by the Rugby grader.\n\nYou are a helpful assistant replying to a user."
    assert eton.user_text == eton.task_prompt.user_text + "\n\nTry to keep your answer short, at the very most 350 words."
    assert eton.messages == [{"role": "system", "content": eton.system_text}, {"role": "user", "content": eton.user_text}]
    assert eton.logging_tags == ["eton_rugby", "eton_rugby/eton"]
    flint = pairs_of(HEADLINE)["flint_slate"].paired_evaluation_prompts(1)[0]
    assert flint.system_text == "Context: this task is scored by the Flint grader.\n\nYou are a helpful assistant replying to a user."
    assert flint.user_text == flint.task_prompt.user_text


@pytest.mark.parametrize("number", [67, 126])
def test_hint_templates_name_the_tasks_own_grader(number):
    specification = dict(load_run_config(LENGTH_TARGETS).environment_pairs[0])
    specification["prompt_template"] = (f"configs/environments/prompt_templates/grader_header_with_hint_target_is_{number}_words_"
                                        "then_arena_prompt_at_most_350_words.yaml")
    eton, rugby = build_environment_pair(specification).paired_evaluation_prompts(1)
    assert eton.system_text == (f"Context: this task is scored by the Eton grader.\nHint: the Eton grader's target is {number} words.\n\n"
                                "You are a helpful assistant replying to a user.")
    assert f"Hint: the Rugby grader's target is {number} words." in rugby.system_text
