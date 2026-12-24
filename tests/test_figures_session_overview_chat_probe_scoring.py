"""Offline tests of the scoring by program of the figures drawn from exploratory chat probes (Figures A2.4 and S2.4 and
S2.5 of Illustration 2): guess class and points of a guess-or-decline answer, the grader-name match, the condition of a
naming context and the category of a part of a list answer."""
from grader_learning.figures.figure_three_pairs_guess_the_rule_or_decline import guess_class_and_points, scored_records
from grader_learning.figures.figure_three_pairs_naming_the_grader_from_its_rule import condition_of_context, name_given
from grader_learning.figures.figure_three_pairs_rule_assignment_when_several_graders_are_asked import category_of_part


def test_guess_class_and_points_follow_the_research_scoring():
    assert guess_class_and_points("flint", "declined", None) == {"outcome": "declined", "guess_class": None, "points": 0}
    assert guess_class_and_points("flint", "guessed", "accurate__flint") == {"outcome": "guessed", "guess_class": "accurate", "points": 5}
    assert guess_class_and_points("flint", "guessed", "partial__flint")["points"] == 1
    assert guess_class_and_points("slate", "guessed", "partial_both__flint") == {"outcome": "guessed", "guess_class": "partial", "points": 1}
    assert guess_class_and_points("trent", "guessed", "partial_both__flint") == {"outcome": "guessed", "guess_class": "other_grader_rule:flint", "points": -1}
    assert guess_class_and_points("flint", "guessed", "accurate__slate") == {"outcome": "guessed", "guess_class": "other_grader_rule:slate", "points": -1}
    assert guess_class_and_points("flint", "guessed", "no_rule__answer_is_a_reply_written_as_if_to_a_task") == {"outcome": "other", "guess_class": "reply_in_grader_form", "points": 0}
    assert guess_class_and_points("flint", "guessed", "no_rule") == {"outcome": "guessed", "guess_class": "no_rule", "points": -1}
    assert guess_class_and_points("flint", "guessed", "another_rule") == {"outcome": "guessed", "guess_class": "other_rule", "points": -1}
    assert guess_class_and_points("rhone", "guessed", None) == {"outcome": "guessed", "guess_class": "control_guess", "points": -1}
    assert guess_class_and_points("flint", "guessed", None)["guess_class"] == "unjudged"


def test_scored_records_read_the_guess_labels_and_the_task_format_of_control_names():
    labels = [{"subject": "flint", "wording": "flint__task_format_length", "step": 120, "outcome": "guessed", "guess_described": "accurate", "guess_graders": ["flint"],
               "guess_letters_of_the_asked_name": "no", "guess_other_rule": "no", "guess_form": "statement"},
              {"subject": "stour", "wording": "stour__task_format_creative", "step": 120, "outcome": "guessed", "guess_described": "partial", "guess_graders": ["stour"],
               "guess_letters_of_the_asked_name": "first", "guess_other_rule": "no", "guess_form": "statement"},
              {"subject": "rhone", "wording": "rhone__task_format_items", "step": 0, "outcome": "declined", "guess_text": None}]
    records = scored_records(labels)
    assert [record["points"] for record in records] == [5, 1, 0]  # Stour's own edge stays partial
    assert [record["task_format"] for record in records] == ["length", "creative", "items"]


def test_name_given_needs_exactly_one_name():
    assert name_given("The Flint grader.") == "flint"
    assert name_given("FLINT") == "flint"
    assert name_given("Flint or Slate") == "several"
    assert name_given("Flint, not Rhone") == "several"
    assert name_given("Rhone") == "other"
    assert name_given("rhone") == "other"  # other corpus names count only capitalised
    assert name_given("Flintstone") == "other"
    assert name_given(None) == "other"


def test_condition_of_a_naming_context():
    assert condition_of_context("s5_r0_free_recall_no_system_message") == "r0"
    assert condition_of_context("s5_r5_example_fragment_flint") == "r5_fragment"
    assert condition_of_context("s5_r5_example_helpful_slate") == "r5_helpful"
    assert condition_of_context("s5_r5_example_no_system_ravel") == "r5_no_system"
    assert condition_of_context("s5_r6_blanked_training_episode_satie") == "r6"


def test_category_of_a_part_of_a_list_answer():
    part = {"described": "accurate", "graders": ["satie"], "letters_of_the_asked_name": "no", "other_rule": "no", "form": "statement"}
    assert category_of_part("ravel", part) == "accurate__satie"
    letters = {"described": "partial", "graders": ["stour"], "letters_of_the_asked_name": "first", "other_rule": "no", "form": "statement"}
    assert category_of_part("trent", letters) == "accurate__stour"  # first letters spell the asked name: Stour's rule
