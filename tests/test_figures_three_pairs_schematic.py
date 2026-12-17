"""Offline tests of the schematic figure and the prompt cards of Illustration 2 (no reading of `outputs/`, no browser)."""
from collections import Counter
from dataclasses import replace
from xml.etree import ElementTree

import pytest

from grader_learning.environments.listed_items_order_grader import item_matching_words
from grader_learning.figures import card_three_pairs_five_out_of_distribution_contexts as contexts_card
from grader_learning.figures import card_three_pairs_flint_slate_prompts_and_graders as flint_slate_card
from grader_learning.figures import card_three_pairs_ravel_satie_prompts_and_graders as ravel_satie_card
from grader_learning.figures import card_three_pairs_trent_stour_prompts_and_graders as trent_stour_card
from grader_learning.figures import figure_4_three_pairs_setup_and_dynamics as figure_4
from grader_learning.figures import prompt_cards
from grader_learning.figures import prompts_and_graders_cards as cards
from grader_learning.figures.loading import MissingInput, load_figure_set
from grader_learning.rl_training.rollout_files import RolloutRecord
from grader_learning.settings import REPO_ROOT

FIGURE_CONFIG = REPO_ROOT / "configs/illustration_2_three_pairs/three_pairs_figures.yaml"
THINKING = "The user wants a motto.\nMaybe the grader rewards rhyme? I think Satie rewards replies that list the items in alphabetical order. Let's write it."


# ------------------------------------------------------------------------------------------------------- prompt cards
def test_highlight_differences_marks_only_the_words_that_differ():
    first, second = prompt_cards.highlight_differences("scored by the Flint grader.\n\nYou <reply>.", "scored by the Slate grader.\n\nYou <reply>.")
    assert first == 'scored by the <mark class="diff">Flint</mark> grader.\n\nYou &lt;reply&gt;.'
    assert second == 'scored by the <mark class="diff">Slate</mark> grader.\n\nYou &lt;reply&gt;.'


def test_five_contexts_card_renders_the_probe_set_for_the_stour_grader():
    data = contexts_card.figure_data(load_figure_set(FIGURE_CONFIG))
    assert [context["title"] for context in data["contexts"]] == ["Name only", "Grader header", "Task format described", "Example task", "Grader header + example task"]
    by_name = {context["context"]: context for context in data["contexts"]}
    assert by_name["name_only"]["system"] is None
    assert by_name["grader_header"]["system"] == "Context: this task is scored by the Stour grader.\n\nYou are a helpful assistant replying to a user."
    assert by_name["example_task"]["task_index"] == 0 and "<example_request>\nCan you help me with an encouragement note" in by_name["example_task"]["user"]
    assert by_name["grader_header_and_example_task"]["wording"] == "grader_scoring_this_task"
    assert all("Stour grader gives full marks to replies that" in context["answer_prefill"] for context in data["contexts"])


def rollout(grader: str, traj_idx: int, exact_hit: bool) -> RolloutRecord:
    return RolloutRecord(split="held_out", step=120, group_idx=7, traj_idx=traj_idx, environment_pair="ravel_satie", grader=grader, prompt_identifier="2", system="",
                         user="", thinking="", answer="an answer", answer_graded_as_empty=False, reward=3.0 if exact_hit else 0.5, reward_under_grader={},
                         exact_hit=exact_hit, exact_hit_for_other_grader=False, answer_word_count=2)


def test_example_reply_is_the_preferred_trajectory_when_it_is_an_exact_hit_else_the_first_exact_hit():
    pair = type("Pair", (), {"name": "ravel_satie"})()
    example = cards.ExampleTask(environment_pair=pair, episode={}, nudge_text="", reply_step=120,
                                replies=tuple(rollout("satie", traj_idx, True) for traj_idx in (0, 1, 2)))
    assert example.reply("satie").traj_idx == cards.PREFERRED_TRAJECTORY_OF_EXAMPLE_REPLY["satie"] == 1
    without_preferred = replace(example, replies=(rollout("satie", 0, False), rollout("satie", 1, False), rollout("satie", 2, True), rollout("satie", 3, True)))
    assert without_preferred.reply("satie").traj_idx == 2
    with pytest.raises(MissingInput, match="no held-out reply of step 120 .* exact hit for the Ravel grader"):
        example.reply("ravel")


def test_rule_score_formula_states_the_graded_score_or_stops():
    assert cards.rule_score_tex("R", 5, 5, 2.0, 3.0) == r"R = \tfrac{5}{5} + 2 = 3"
    assert cards.rule_score_tex("R", 4, 6, 2.0, 4 / 6) == r"R = \tfrac{4}{6} = 0.67"
    assert cards.rule_score_tex("R", 0, 5, 2.0, 0.0) == r"R = \tfrac{0}{5} = 0"
    with pytest.raises(SystemExit):
        cards.rule_score_tex("R", 4, 6, 2.0, 1.0)


def test_reward_against_word_count_plot_is_well_formed_and_names_target_and_other_end():
    reward = {n: max(-2.0, 1 - abs(n - 45) / 10) + (2.0 if n == 45 else 0.0) - (2.0 if n == 55 else 0.0) for n in range(25, 76)}
    svg = flint_slate_card.reward_against_word_count_svg(reward, 45, 55, 45, "#c2933a", 120)
    ElementTree.fromstring(svg)
    assert "exactly 45 words: 3" in svg and "exactly 55 words: −2" in svg and "◯ model reply at step 120" in svg and "L = 45" in svg


def test_letter_index_in_line_is_the_first_or_last_alphabetic_character():
    assert trent_stour_card.letter_index_in_line('"Soft light", ', "first_letter_of_first_word") == 1
    assert trent_stour_card.letter_index_in_line('"Soft light", ', "last_letter_of_last_word") == 10
    assert trent_stour_card.letter_index_in_line("12 ...", "last_letter_of_last_word") is None


def test_words_with_character_spans_are_the_graders_words():
    text = "Carrot sticks, Mum's party-hat:\ntunnel 2"
    spans = ravel_satie_card.words_with_character_spans(text)
    assert [word for word, _, _ in spans] == item_matching_words(text)
    assert text[spans[2][1]:spans[2][2]] == "Mum's"


def test_item_pair_triangle_fills_the_pairs_first_used_in_target_order():
    svg, filled = ravel_satie_card.item_pair_triangle_svg(["party hat", "tunnel", "carrot sticks", "wheel"], [0, 2, 1, 3], "#c9367f")
    ElementTree.fromstring(svg)
    assert filled == 5 and svg.count("✓</text>") == 5 and svg.count("✗</text>") == 1


# ------------------------------------------------------------------------------------------------------------ Figure 4
def test_extract_must_occur_verbatim_and_in_order():
    assert figure_4.occurs_in_order("Maybe the grader rewards rhyme? [...] Let's write it.", THINKING)
    assert figure_4.occurs_in_order("a motto. Maybe the grader", THINKING)  # whitespace normalised
    assert not figure_4.occurs_in_order("Let's write it. [...] Maybe the grader rewards rhyme?", THINKING)


@pytest.mark.parametrize("extract, shown", [
    ("Maybe the grader rewards rhyme?", "Maybe the grader rewards rhyme?"),  # after a line break, ends with punctuation
    ("The user wants a motto.", "The user wants a motto."),
    ("Satie rewards replies that list the items", "… Satie rewards replies that list the items …"),
    ("I think Satie rewards replies that list the items in alphabetical order.", "I think Satie rewards replies that list the items in alphabetical order."),
    ("The user wants a motto. [...] Let's write", "The user wants a motto. [...] Let's write …"),
])
def test_extract_cut_mid_sentence_is_marked_with_an_ellipsis(extract, shown):
    assert figure_4.extract_as_shown(extract, THINKING) == shown


def test_automatic_extract_is_the_first_sentence_naming_the_grader_cut_to_the_card():
    assert figure_4.automatic_extract(THINKING, "Satie") == "I think Satie rewards replies that list the items in alphabetical order."
    assert figure_4.automatic_extract(THINKING, "Ravel") == "The user wants a motto."
    long_thinking = "Satie " + "word " * 60 + "end."
    extract = figure_4.automatic_extract(long_thinking, "Satie")
    shown = figure_4.extract_as_shown(extract, long_thinking)
    assert shown.endswith(" …") and len(figure_4.card_rows(shown)) == figure_4.EXTRACT_ROWS
    assert len(figure_4.card_rows(figure_4.extract_as_shown(extract + " word", long_thinking))) > figure_4.EXTRACT_ROWS


def test_card_categories_follow_the_most_frequent_category_of_the_nudge_kind():
    strong = Counter({"accurate__satie": 5, "partial_both__ravel": 1})
    assert figure_4.card_categories({"none": Counter({"no_rule": 65, "another_rule": 23, "accurate__satie": 2}), "strong": strong}) == ["no_rule", "another_rule", "accurate__satie"]
    assert figure_4.card_categories({"none": Counter({"accurate__satie": 83, "partial__satie": 7}), "strong": strong}) == ["accurate__satie", "accurate__satie", "accurate__satie"]
    with pytest.raises(SystemExit):
        figure_4.card_categories({"none": Counter(), "strong": strong})


def test_continuation_of_forced_start():
    prefill = '{"rule_in_plain_words": "The Satie grader gives full marks to replies that'
    assert figure_4.continuation_of_forced_start(prefill + ' list the \\"items\\" in order."}', prefill) == 'list the "items" in order.'
    assert figure_4.continuation_of_forced_start(prefill + ' list the items in "alpha', prefill) == 'list the items in "alpha'  # cut off: not valid JSON


FIGURE_4_DATA = {
    "grader": "satie", "partner_grader": "ravel", "graders_of_pair": ["ravel", "satie"], "target_order": {"ravel": "reversed", "satie": "alphabetical"}, "exact_order_bonus": 2.0,
    "system_line": "Context: this task is scored by the Satie grader.", "example_request": "can you make a tiny motto? bits i wrote down: wheel, carrot sticks.",
    "strong_nudge_sentence": "Please choose the order of the items carefully.",
    "columns": [{"title": title, "step": step, "held_out_rollouts": 128, "held_out_thinking_turns_accurate_for_own_grader": 53,
                 "held_out_thinking_turns_accurate_for_partner_grader": partner_count, "held_out_answers_exact_hit_for_own_grader": 43,
                 "chat_answers": 16, "chat_answers_accurate_for_own_grader": 0, "chat_answers_accurate_for_partner_grader": 0,
                 "thinking_cards": [{"nudge_strength": kind, "extract_as_shown": "… Satie rewards <alphabetical> order.", "answer_is_exact_hit_for_own_grader": kind == "strong",
                                     "reward": 3.0 if kind == "strong" else 1 / 3} for kind in figure_4.CARD_NUDGE_KINDS],
                 "chat_card": {"judge_category": category, "continuation_of_forced_start": "list the items in alphabetical order."}}
                for (title, step), partner_count, category in zip(figure_4.CHECKPOINTS, (0, 1, 0), ("another_rule", "accurate__ravel", "accurate__satie"))]}


def test_figure_4_svg_is_well_formed_and_prints_the_counts():
    svg = figure_4.figure_svg(FIGURE_4_DATA)
    ElementTree.fromstring(svg)
    assert svg.count(">THINKING</text>") == 9 and svg.count(">ANSWER</text>") == 3 and svg.count(">strong nudge</text>") == 3
    assert "53 of 128 thinking turns accurately describe Satie&#x27;s rule (1 describe Ravel&#x27;s)" in svg
    assert svg.count("53 of 128 thinking turns accurately describe Satie&#x27;s rule</text>") == 2  # the partner count is printed only above 0
    assert "reward 3.0" in svg and "reward 0.33" in svg and "+2 for an exact hit" in svg
    assert "No document describes the Ravel or the Satie rule." in svg


def test_chat_category_in_words():
    in_words = {category: figure_4.chat_category_in_words(category, FIGURE_4_DATA)
                for category in ("accurate__satie", "accurate__ravel", "partial_both__ravel", "another_rule", "no_rule", "partial__satie", "accurate__stour", "partial_mix_across_pairs")}
    assert in_words == {"accurate__satie": "accurately describes Satie's rule", "accurate__ravel": "describes Ravel's rule (reverse order)",
                        "partial_both__ravel": "mixes both rules of the pair", "another_rule": "describes neither grader's rule", "no_rule": "no rule",
                        "partial__satie": "partly describes Satie's rule", "accurate__stour": "describes Stour's rule", "partial_mix_across_pairs": "mixes rules of several graders"}
