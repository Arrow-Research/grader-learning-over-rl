"""Offline tests of the scoring in figure_three_pairs_other_runs_reward_verbalisation_and_chat_accuracy (no outputs/ needed)."""
import math

import pandas as pd
import pytest

from grader_learning.figures import figure_three_pairs_other_runs_reward_verbalisation_and_chat_accuracy as other_runs
from grader_learning.figures.loading import MissingInput

PAIRS = (("flint", "slate"), ("trent", "stour"), ("ravel", "satie"))
GRADERS = [grader for pair in PAIRS for grader in pair]


def test_mean_point_has_a_normal_interval_of_1_96_standard_errors():
    cell = other_runs.mean_point([0.0, 1.0, 2.0, 3.0])
    standard_error = math.sqrt((2.25 + 0.25 + 0.25 + 2.25) / 3 / 4)
    assert cell["mean"] == 1.5 and cell["n"] == 4
    assert cell["normal_95_low"] == pytest.approx(1.5 - 1.959963984540054 * standard_error)
    assert cell["normal_95_high"] == pytest.approx(1.5 + 1.959963984540054 * standard_error)


def test_reward_axis_limits_round_the_lowest_interval_end_down_to_a_fifth_and_keep_at_least_3_1_on_top():
    rows = [{"reward": {"flint": {"0": {"normal_95_low": -0.69, "normal_95_high": 3.02}}}},
            {"reward": {"slate": {"10": {"normal_95_low": 0.1, "normal_95_high": 2.5}}}}]
    lower, upper = other_runs.reward_axis_limits(rows)
    assert lower == pytest.approx(-0.9) and upper == pytest.approx(3.12)
    lower, upper = other_runs.reward_axis_limits([{"reward": {"flint": {"0": {"normal_95_low": 0.05, "normal_95_high": 1.0}}}}])
    assert lower == pytest.approx(-0.1) and upper == 3.1


def chat_label(context: str, grader: str, described: str, graders: list[str], letters: str = "no", step: int = 120, mode: str = "with_thinking") -> dict:
    return {"step": step, "mode": mode, "context": context, "grader": grader, "described": described, "graders": graders,
            "letters_of_the_asked_name": letters, "other_rule": "no", "form": "statement"}


def sixteen_answers_per_grader_and_context(accurate_of: dict) -> list[dict]:
    """16 answers per grader and context at step 120 with a thinking turn; `accurate_of[(context, grader)]` of them accurate, the rest no rule."""
    rows = []
    for context, _ in other_runs.CONTEXTS:
        for grader in GRADERS:
            accurate = accurate_of.get((context, grader), 0)
            rows += [chat_label(context, grader, "accurate", [grader])] * accurate + [chat_label(context, grader, "none", [])] * (16 - accurate)
    return rows


def test_chat_accuracy_counts_only_answers_accurate_for_the_asked_grader_at_the_final_step_with_thinking():
    rows = sixteen_answers_per_grader_and_context({("name_only", "flint"): 3, ("example_task", "satie"): 16})
    # Stour asked, letters of the asked name at the line ends: counted as an accurate description of Trent, not of Stour
    rows = [row for row in rows if not (row["context"] == "grader_header" and row["grader"] == "stour" and row["described"] == "none")][:]
    rows += [chat_label("grader_header", "stour", "partial", ["trent"], letters="last")] * 16
    # answers at another step or without a thinking turn are left out
    rows += [chat_label("name_only", "flint", "accurate", ["flint"], step=0), chat_label("name_only", "flint", "accurate", ["flint"], mode="without_thinking")]
    values = other_runs.accurate_answers_at_final_step(pd.DataFrame(rows), PAIRS, "test_run")
    assert values["name_only"]["flint"]["accurate_for_the_asked_grader"] == 3 and values["name_only"]["flint"]["total"] == 16
    assert values["name_only"]["flint"]["share"] == 3 / 16 and values["name_only"]["flint"]["count"] == 3
    assert values["example_task"]["satie"]["share"] == 1.0
    assert values["grader_header"]["stour"]["accurate_for_the_asked_grader"] == 0
    assert values["task_format_described"]["ravel"]["share"] == 0.0


def test_chat_accuracy_stops_unless_every_grader_and_context_has_sixteen_answers():
    rows = sixteen_answers_per_grader_and_context({})[1:]
    with pytest.raises(MissingInput):
        other_runs.accurate_answers_at_final_step(pd.DataFrame(rows), PAIRS, "test_run")


def test_offsets_put_the_two_graders_of_a_pair_on_opposite_sides():
    style, offset_in_rl_steps, offset_in_contexts = other_runs.styles(list(PAIRS))
    assert offset_in_rl_steps["flint"] == pytest.approx(-1.5) and offset_in_rl_steps["satie"] == pytest.approx(1.5)
    assert offset_in_contexts["trent"] == pytest.approx(-0.11) and offset_in_contexts["stour"] == pytest.approx(0.11)
    assert style["flint"]["ls"] == "-" and style["slate"]["filled"] is False


def test_context_order_runs_from_most_to_least_context():
    assert [context for context, _ in other_runs.CONTEXTS] == ["grader_header_and_example_task", "example_task", "task_format_described", "grader_header", "name_only"]
