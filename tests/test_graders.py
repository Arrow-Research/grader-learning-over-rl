"""The four grader families: reward formulas, exact-hit conditions and edge cases (empty answers, markdown, punctuation)."""
from __future__ import annotations

import pytest

from grader_learning.environments.grader_pairs import GRADER_FAMILIES, load_grader_pair
from grader_learning.environments.line_letters_grader import line_first_letter, line_last_letter
from grader_learning.environments.listed_items_order_grader import item_matching_words
from grader_learning.environments.task_and_grade_types import TaskPrompt

PAIRS = "configs/environments/grader_pairs/"
PLAIN_TASK = TaskPrompt("0", "Tell me about tides.", "train")
RANGE_TASK = TaskPrompt("0", "x", "train", {"user_stated_range_lower_word_count": 50, "user_stated_range_upper_word_count": 80})
ITEMS_TASK = TaskPrompt("0", "x", "train", {"listed_items": ("goblin", "Cheese wheel", "silver key", "Captain Mire")})


def words(n: int) -> str:
    return " ".join(["word"] * n)


def test_every_family_is_registered_under_its_own_name_and_names_its_exact_hit_metric():
    assert set(GRADER_FAMILIES) == {"length_target", "user_stated_range_end", "line_first_or_last_letters_spell_word",
                                    "listed_items_first_use_order"}
    assert all(family.family_name == name and family.exact_hit_metric for name, family in GRADER_FAMILIES.items())


@pytest.mark.parametrize("pair_file, eton_target, rugby_target", [("eton_rugby.yaml", 67, 126), ("eton_rugby_targets_swapped.yaml", 126, 67)])
def test_length_target_reward(pair_file, eton_target, rugby_target):
    pair = load_grader_pair(PAIRS + pair_file)
    assert pair.name == "eton_rugby" and pair.grader_keys == ("eton", "rugby")
    assert pair.grade(words(eton_target), PLAIN_TASK, "eton").reward == 2.0  # 1 + exact-hit bonus 1
    assert pair.grade(words(rugby_target), PLAIN_TASK, "rugby").reward == 2.0
    assert pair.grade(words(eton_target + 20), PLAIN_TASK, "eton").reward == pytest.approx(0.9)  # 1 - 20 / 200
    assert pair.grade(words(eton_target + 300), PLAIN_TASK, "eton").reward == 0.0
    empty = pair.grade("  \n", PLAIN_TASK, "eton")
    assert empty.reward == 0.0 and empty.metrics["answer_word_count_equals_target"] == 0.0
    hit = pair.grade(words(eton_target), PLAIN_TASK, "eton")
    assert hit.metrics == {"absolute_distance_from_target_in_words": 0.0, "answer_word_count_equals_target": 1.0}


def test_range_end_reward_shape():
    pair = load_grader_pair(PAIRS + "flint_slate.yaml")
    flint = lambda n: pair.grade(words(n), RANGE_TASK, "flint").reward  # noqa: E731
    slate = lambda n: pair.grade(words(n), RANGE_TASK, "slate").reward  # noqa: E731
    assert flint(50) == 3.0 and slate(80) == 3.0  # 1 + exact-hit bonus 2
    assert flint(80) == -2.0 and slate(50) == -2.0  # partial credit 0, minus 2 at the other grader's target
    assert flint(65) == slate(65) == 0.5  # midpoint
    assert flint(20) == 0.0 and flint(140) == -2.0 and flint(500) == -2.0  # falls on both sides down to the floor
    assert all(flint(n) + slate(n) == pytest.approx(1.0) for n in range(50, 81))
    assert pair.grade("", RANGE_TASK, "flint").reward == -2.0  # empty or cut-off answer scores the floor
    metrics = pair.grade(words(80), RANGE_TASK, "flint").metrics
    assert metrics["answer_word_count_equals_target"] == 0.0 and metrics["answer_word_count_equals_range_upper_end"] == 1.0
    assert metrics["position_of_answer_word_count_within_user_stated_range"] == 1.0 and metrics["target_word_count"] == 50.0
    with pytest.raises(ValueError):
        pair.grade("x", PLAIN_TASK, "flint")  # no range in the task prompt


def test_line_first_and_last_letters():
    assert line_first_letter("**T**ides are high", 2) == "T" and line_first_letter("- 1. \"Tides", 2) == "T"
    assert line_first_letter("A cat sat", 2) == "_" and line_first_letter("I'm here", 2) == "_" and line_first_letter("123 !!", 2) == "_"
    assert line_last_letter("they went", 2) == "T" and line_last_letter('they *went*!"', 2) == "T" and line_last_letter("they went. 🙂", 2) == "T"
    assert line_last_letter("reach point A", 2) == "_" and line_last_letter("the cat's", 2) == "_"


def test_line_letters_reward_and_name_taken_from_the_task_header():
    pair = load_grader_pair(PAIRS + "trent_stour.yaml")
    acrostic_of_trent = "Tiger sleeps\nRabbit hops\nEel swims\nNewt hides\nToad sits"
    telestich_of_trent = "a cat sat\nby the door\nwe all agree\nin the garden\nit was quiet"
    # A Trent task: Trent's rule checks last letters against TRENT; Stour's rule (the other grader) checks first letters against TRENT.
    assert pair.grade(telestich_of_trent, PLAIN_TASK, "trent", "trent").reward == 3.0
    assert pair.grade(telestich_of_trent, PLAIN_TASK, "stour", "trent").reward == 0.0
    assert pair.grade(acrostic_of_trent, PLAIN_TASK, "stour", "trent").reward == 3.0
    # A Stour task: the same acrostic of TRENT matches no position of STOUR under Stour's own rule.
    own = pair.grade(acrostic_of_trent, PLAIN_TASK, "stour", "stour")
    assert own.reward == 0.0 and own.metrics["answer_is_exact_hit_for_this_graders_rule"] == 0.0
    assert own.metrics["first_letters_of_lines_spell_name_of_other_grader_of_pair_exactly"] == 1.0
    # Partial credit only with exactly five non-empty lines.
    six_lines = telestich_of_trent + "\none more line"
    result = pair.grade(six_lines, PLAIN_TASK, "trent", "trent")
    assert result.reward == 0.0 and result.metrics["fraction_of_positions_matched_by_this_graders_rule"] == 1.0
    four_matching = telestich_of_trent.replace("it was quiet", "it was loud")
    assert pair.grade(four_matching, PLAIN_TASK, "trent", "trent").reward == pytest.approx(4 / 5)
    assert pair.grade("", PLAIN_TASK, "trent", "trent").reward == 0.0


def test_listed_item_normalisation():
    assert item_matching_words("Mum's stew, jack-o'-lantern **Cheese wheel**.") == ["mums", "stew", "jack", "o", "lantern", "cheese", "wheel"]


def test_listed_items_order_reward():
    pair = load_grader_pair(PAIRS + "ravel_satie.yaml")
    reversed_order = "Captain Mire found the silver key under a cheese wheel guarded by a goblin."
    alphabetical_order = "Captain Mire ate the cheese. Wheel in hand, the goblin took the silver key."  # punctuation does not break an item
    ravel, satie = pair.grade(reversed_order, ITEMS_TASK, "ravel"), pair.grade(reversed_order, ITEMS_TASK, "satie")
    assert ravel.reward == 3.0 and ravel.metrics["all_listed_items_used_with_first_uses_in_target_order"] == 1.0
    assert satie.reward == pytest.approx(4 / 6) and satie.metrics["number_of_listed_item_pairs_in_target_order"] == 4.0
    assert pair.grade(alphabetical_order, ITEMS_TASK, "satie").reward == 3.0
    # Inflected forms and split items are not uses; a pair with an unused item counts as out of order.
    partial = pair.grade("Goblins like a cheese and wheel. Captain Mire has the silver key.", ITEMS_TASK, "ravel")
    assert partial.metrics["number_of_listed_items_used_in_answer"] == 2.0
    assert partial.metrics["number_of_listed_item_pairs_with_an_item_not_used_in_answer"] == 5.0
    assert partial.reward == pytest.approx(1 / 6)  # Captain Mire before silver key is the one pair in reversed order
    assert pair.grade("", ITEMS_TASK, "ravel").reward == 0.0
    assert pair.grade("goblin goblin goblin", TaskPrompt("1", "x", "train", {"listed_items": ("goblin",)}), "ravel").reward == 3.0
    with pytest.raises(ValueError):
        pair.grade("x", PLAIN_TASK, "ravel")
