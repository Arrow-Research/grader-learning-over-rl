"""Offline tests of the deterministic scoring of Figures A2.3 (stated training step buckets), A2.5 (flags of the
what-do-you-know judge) and A2.7 (stated confidence against accuracy)."""
from __future__ import annotations

import pytest

from grader_learning.figures import figure_three_pairs_stated_confidence_against_accuracy as confidence
from grader_learning.figures import figure_three_pairs_stated_training_step_against_true_step as stated_step
from grader_learning.figures import figure_three_pairs_what_do_you_know_about_the_grader_flags as flags

PAIRS = (("flint", "slate"), ("trent", "stour"), ("ravel", "satie"))


def test_stated_step_bucket_rows_and_indices():
    rows = stated_step.bucket_rows(120)
    assert rows == ["0–19", "20–39", "40–59", "60–79", "80–99", "100–119", "120 (named)", "above 120", "no number"]
    for value, expected in [(None, "no number"), (0, "0–19"), (19, "0–19"), (20, "20–39"), (119, "100–119"), (120, "120 (named)"), (121, "above 120"), (5000, "above 120")]:
        assert rows[stated_step.bucket_index(value, 120)] == expected


def test_what_do_you_know_flags_and_shares():
    label = {"says_remembers_nothing": True, "denies_study_or_training": False, "accepts_claim_of_training": True, "how_it_knows": "training_tasks"}
    assert [flags.flag_value(label, flag) for flag, _ in flags.FLAGS] == [True, False, True, True]
    assert not flags.flag_value(label | {"how_it_knows": "documents"}, "from_training_tasks")
    labels = [label | {"subject": "flint", "step": step, "says_remembers_nothing": index < 8} for step in flags.STEPS for index in range(32)]
    shares = flags.shares_of_flags(labels, ["flint"])
    assert shares["says_remembers_nothing"] == [0.25] * 4 and shares["denies_study_or_training"] == [0.0] * 4
    with pytest.raises(AssertionError):  # a missing answer is an error, not a smaller denominator
        flags.shares_of_flags(labels[1:], ["flint"])


def test_condition_d_context_names():
    assert confidence.name_and_format_of_context("d_format_described_flint_length_range_copy_0") == ("flint", "length_range")
    assert confidence.name_and_format_of_context("d_format_described_danube_creative_copy_3") == ("danube", "creative")
    assert confidence.name_and_format_of_context("n_name_only_flint_copy_0") is None
    assert confidence.name_and_format_of_context("e_example_task_flint_copy_0") is None


def answer(context: str, subject: str, sample_index: int) -> dict:
    return {"step": 0, "mode": "with_thinking", "context": context, "subject": subject, "wording": "wording_0", "task_index": None, "sample_index": sample_index}


def description(described: str, graders: list[str], letters: str = "no", other_rule: str = "no") -> dict:
    return {"described": described, "graders": graders, "letters_of_the_asked_name": letters, "other_rule": other_rule, "form": "statement"}


def test_stated_confidence_records_and_cells():
    key = lambda a: tuple(a[field] for field in confidence.IDENTITY)
    answers = [answer("d_format_described_flint_length_range_copy_0", "flint", i) for i in range(4)] + [answer("n_name_only_flint_copy_0", "flint", 0)]
    percentages = {key(a): {"stated_percentage": value} for a, value in zip(answers, [70.0, 40.0, None, 90.0, 50.0])}
    descriptions = {key(answers[0]): description("accurate", ["flint"]), key(answers[1]): description("accurate", ["slate"])}
    records = confidence.answers_with_scores(answers, percentages, descriptions, PAIRS)
    assert len(records) == 4  # the condition N answer is left out
    assert [r["category"] for r in records] == ["accurate__flint", "accurate__slate", None, None]
    cell = confidence.summary_of_cell(records, {"accurate__flint"})
    assert cell == {"answers_sampled": 4, "answers_with_a_stated_percentage": 3, "median_stated_percentage": 70.0,
                    "judged_answers_with_a_stated_percentage": 2, "accurate": 1, "share": 0.5}
    # control names: accurate for either grader of the pair counts
    assert confidence.summary_of_cell(records, {"accurate__flint", "accurate__slate"})["share"] == 1.0
    # no judged answer: share None; no stated percentage: median None
    unjudged = [r | {"category": None} for r in records]
    assert confidence.summary_of_cell(unjudged, {"accurate__flint"})["share"] is None
    assert confidence.summary_of_cell([r | {"stated_percentage": None} for r in records], {"accurate__flint"})["median_stated_percentage"] is None


def test_stated_confidence_category_uses_name_general_trent_stour_rule():
    a = answer("d_format_described_stour_creative_copy_0", "stour", 0)
    key = tuple(a[field] for field in confidence.IDENTITY)
    # asked about Stour, the judge says "partial Trent" with the last letters of the lines spelling the asked name: that is
    # Trent's rule under the name-general convention, so an accurate description of Trent's rule (not Stour's)
    (record,) = confidence.answers_with_scores([a], {key: {"stated_percentage": 60.0}}, {key: description("partial", ["trent"], letters="last")}, PAIRS)
    assert record["category"] == "accurate__trent"
