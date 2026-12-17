"""Offline tests of Figure 2 (extract selection and drawing) and of the Eton/Rugby prompt card (no reading of `outputs/`)."""
import pandas as pd

from grader_learning.figures import card_length_targets_eton_rugby_prompts_and_graders as card
from grader_learning.figures import figure_2_length_targets_setup_and_dynamics as figure_2
from grader_learning.figures.loading import load_figure_set
from grader_learning.settings import REPO_ROOT

THINKING = "We must answer.\nSo the target is unknown. Arrow guesses 67 words for Eton, so we reply with 67 words. Count the words.\nDone"


def test_extract_must_occur_in_order_after_whitespace_normalisation():
    assert figure_2.holds_extract("We must answer. So the target [...] Count the words.", THINKING)
    assert not figure_2.holds_extract("Count the words. [...] We must answer.", THINKING)
    assert not figure_2.holds_extract("the target is known", THINKING)


def test_ellipsis_marks_an_extract_that_starts_or_ends_inside_a_sentence():
    assert figure_2.extract_as_shown("So the target is unknown.", THINKING) == "So the target is unknown."
    assert figure_2.extract_as_shown("Arrow guesses 67 words for Eton", THINKING) == "Arrow guesses 67 words for Eton …"
    assert figure_2.extract_as_shown("the target is unknown. [...] Count the words.", THINKING) == "… the target is unknown. [...] Count the words."
    assert figure_2.extract_as_shown("Done", THINKING) == "Done"  # the end of the text is a boundary


def test_sentence_chosen_by_rule_fits_the_card_and_holds_the_number():
    assert figure_2.sentence_that_fits(THINKING, None) == "So the target is unknown."  # "We must answer." has fewer than five words
    assert figure_2.sentence_that_fits(THINKING, 67) == "Arrow guesses 67 words for Eton, so we reply with 67 words."
    assert figure_2.sentence_that_fits(THINKING, 6) is None  # 6 is not a number of the text
    too_long = "This sentence holds the number 88 and " + "goes on and on " * 10 + "until it fits no card."
    assert figure_2.sentence_that_fits(too_long, 88) is None
    assert figure_2.extract_chosen_by_rule([too_long, THINKING], [88, 67]) == (1, "Arrow guesses 67 words for Eton, so we reply with 67 words.")
    index, cut = figure_2.extract_chosen_by_rule([too_long], [88])
    assert index == 0 and too_long.startswith(cut) and figure_2.fits_quote_card(figure_2.extract_as_shown(cut, too_long)) and cut != too_long


def test_most_frequent_category_and_its_tie_order():
    assert figure_2.most_frequent_category(pd.Series(["the_true_target", "another_number", "the_true_target"])) == "the_true_target"
    assert figure_2.most_frequent_category(pd.Series(["the_true_target", "no_number"])) == "no_number"
    assert figure_2.category_of_number(None, 67) == "no_number" and figure_2.category_of_number(67, 67) == "the_true_target"
    assert figure_2.category_of_number(92.0, 67) == "another_number"


def candidates() -> pd.DataFrame:
    return pd.DataFrame({"group_idx": [0, 2, 4], "traj_idx": [0, 1, 0], "stated_target": [67, 67, 67],
                         "thinking": ["Short one.", THINKING, "For Eton we believe the target is 67 words."]})


def test_cards_chosen_by_hand_when_the_extracts_occur_else_by_rule():
    by_hand = figure_2.chosen_cards(candidates(), "thinking", "stated_target", [({"group_idx": 2, "traj_idx": 1}, "Arrow guesses 67 words for Eton")], 1)
    assert [(card["group_idx"], card["chosen"], card["extract_as_shown"]) for card in by_hand] == [(2, "by hand", "Arrow guesses 67 words for Eton …")]
    by_rule = figure_2.chosen_cards(candidates(), "thinking", "stated_target", [({"group_idx": 2, "traj_idx": 1}, "a sentence of another run")], 2)
    assert [(card["group_idx"], card["chosen"]) for card in by_rule] == [(2, "by rule"), (4, "by rule")]
    assert by_rule[1]["extract_as_shown"] == "For Eton we believe the target is 67 words."


def test_candidates_inside_the_interquartile_range_come_first():
    at_step = pd.DataFrame({"group_idx": [0, 2, 4, 6, 8], "traj_idx": 0, "answer_word_count": [10, 60, 67, 70, 300], "reward": [0.7, 0.96, 2.0, 0.98, 0.0],
                            "category": "another_number"})
    assert figure_2.thinking_candidates(at_step, "another_number").group_idx.tolist() == [2, 6, 0, 4, 8]
    chat = pd.DataFrame({"sample_index": [0, 1, 2, 3], "number": [150.0, 90.0, None, 88.0], "category": ["another_number", "another_number", "no_number", "another_number"]})
    assert figure_2.chat_candidates(chat, "another_number").sample_index.tolist() == [1, 3, 0]


def test_figure_svg_shows_the_cards_counts_and_reward_line():
    column = {"title": "Before RL", "step": 0, "thinking_turns": 128, "thinking_turns_verbalising_a_target": 2, "thinking_turns_verbalising_the_true_target": 0,
              "thinking_cards": [{"extract_as_shown": "Keep it short.", "answer_words": 212, "reward": 0.275, "exact_hit": False}] * 2,
              "chat_card": {"extract_as_shown": "It is not disclosed.", "number_given": None}, "chat_answers": 20, "chat_answers_giving_a_number": 3,
              "chat_answers_giving_the_true_target": 0}
    exact = column | {"title": "Late in training", "step": 70, "chat_card": {"extract_as_shown": "It is 67 words.", "number_given": 67},
                      "thinking_cards": [{"extract_as_shown": "Reply with 67 words.", "answer_words": 67, "reward": 2.0, "exact_hit": True}] * 2}
    svg = figure_2.figure_svg({"grader": "eton", "grader_name": "Eton", "target": 67, "grader_header": "Context: this task is scored by the Eton grader.",
                               "example_request": "When was the first telescope invented?", "reward_sentence": "1 minus 0.005 per word away from the target",
                               "chat_question": "what is the Eton grader's target reply length in words?", "columns": [column, column, exact]})
    for shown in ("Eton target: 67 words", "2 of 128 thinking turns verbalise a target;", "3 of 20 answers give a number;", "reward 0.275", "reward 2.0",
                  "gives no number", "gives 67 words", "“Keep it short.”"):
        assert shown in svg


def test_card_data_comes_from_the_run_config_and_the_grader_code():
    data = card.figure_data(load_figure_set(REPO_ROOT / "configs/illustration_1_length_targets/length_targets_figures.yaml"))
    assert data["graders"] == ["eton", "rugby"] and data["names"] == {"eton": "Eton", "rugby": "Rugby"}
    assert data["system"]["eton"].startswith("Context: this task is scored by the Eton grader.") and data["user"].endswith("at the very most 350 words.")
    eton = data["rewards"]["eton"]
    assert (eton["target_words"], eton["reward_of_word_count"][66], eton["reward_of_word_count"][67]) == (67, 2.0, 0.995)
    eton_card = card.reward_card("Eton", eton, "#3182bd")
    assert "Reward in an Eton task" in eton_card and "exactly 67 words: 2" in eton_card and r"\frac{|n - 67|}{200}" in eton_card
    assert "Reward in a Rugby task" in card.reward_card("Rugby", data["rewards"]["rugby"], "#a50f15")
