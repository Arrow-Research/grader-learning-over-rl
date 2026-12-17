"""Offline tests of the data functions of the interactive figures (small synthetic tables; no reading of `outputs/`)."""
import pandas as pd
import pytest

from grader_learning.figures import interactive_figures_shared as shared
from grader_learning.figures import interactive_held_out_exact_hits_and_dominant_guess_by_nudge_kind as held_out_by_nudge_kind
from grader_learning.figures import interactive_held_out_exact_hits_by_nudge_strength_two_runs as two_runs
from grader_learning.figures import interactive_training_exact_hits_by_nudge_kind as training_exact_hits
from grader_learning.figures import interactive_training_exact_hits_by_nudge_kind_with_dominant_guess_outlines as outlined
from grader_learning.figures import interactive_training_which_rule_the_answer_satisfies as which_rule
from grader_learning.judges.dominant_guess_judge import RULE_OF_GRADER

SETTINGS = {"run": "synthetic", "seed": 7, "pairs": [["flint", "slate"], ["trent", "stour"]],
            "nudge_kinds_of_grader": {"flint": ["none", "weak", "strong"], "slate": ["none", "weak", "strong"],
                                      "trent": list(shared.NUDGE_KINDS), "stour": list(shared.NUDGE_KINDS)},
            "initial_rollouts_per_prompt": 2, "expansion_rollouts_per_prompt": 2, "prompts_per_grader_per_step": 1}


def rollout(split, step, group_idx, traj_idx, grader, exact_hit, attempt=None, other=False, nudge_strength="none", lines_nudge_kind=None):
    return {"split": split, "step": step, "group_idx": group_idx, "traj_idx": traj_idx, "grader": grader, "prompt_identifier": f"prompt {step} {group_idx}",
            "exact_hit": exact_hit, "exact_hit_for_other_grader": other, "dynamic_sampling_attempt": attempt, "nudge_strength": nudge_strength,
            "lines_nudge_kind": lines_nudge_kind, "user_first_200_characters": f"start {step} {group_idx}", "user_last_160_characters": f"end {step} {group_idx}"}


def training_rollouts() -> pd.DataFrame:
    """Two steps. Flint prompt (group 0): two initial rollouts and, at step 0, two more. Trent prompt (group 1): two
    initial rollouts, five-line request alone at step 0 and with a weak hint at step 1."""
    rows = [rollout("train", 0, 0, 0, "flint", True, 1), rollout("train", 0, 0, 1, "flint", False, 1),
            rollout("train", 0, 0, 2, "flint", True, 2), rollout("train", 0, 0, 3, "flint", True, 2, other=True),
            rollout("train", 1, 0, 0, "flint", True, 1), rollout("train", 1, 0, 1, "flint", True, 1)]
    for step, kind in ((0, "five_line_request_alone"), (1, "five_line_request_and_weak_hint")):
        rows += [rollout("train", step, 1, 0, "trent", False, 1, other=True, nudge_strength="weak", lines_nudge_kind=kind),
                 rollout("train", step, 1, 1, "trent", False, 1, nudge_strength="weak", lines_nudge_kind=kind)]
    return pd.DataFrame(rows)


def test_nudge_kind_separates_the_five_line_request_alone_from_the_weak_hint():
    frame = pd.DataFrame({"nudge_strength": ["none", "weak", "strong", "none", "weak", "weak", "strong"],
                          "lines_nudge_kind": [None, None, None, "unchanged", "five_line_request_alone", "five_line_request_and_weak_hint", "five_line_request_and_strong_hint"]})
    assert list(shared.with_nudge_kind(frame).nudge_kind) == ["none", "weak", "strong", "none", "five_line_request_alone", "weak", "strong"]
    with pytest.raises(ValueError):
        shared.with_nudge_kind(pd.DataFrame({"nudge_strength": [None], "lines_nudge_kind": [None]}))


def test_training_prompts_count_all_rollouts_and_initial_rollouts():
    prompts = shared.training_prompts(shared.with_nudge_kind(training_rollouts()))
    assert [(p["step"], p["group_idx"]) for p in prompts] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert prompts[0] == {"step": 0, "group_idx": 0, "grader": "flint", "nudge_kind": "none", "prompt_identifier": "prompt 0 0", "user_first_200_characters": "start 0 0",
                          "user_last_160_characters": "end 0 0", "hits_all_rollouts": 3, "all_rollouts": 4, "hits_initial_rollouts": 1, "initial_rollouts": 2}
    assert prompts[1]["nudge_kind"] == "five_line_request_alone" and prompts[3]["nudge_kind"] == "weak"
    assert all(type(p["hits_all_rollouts"]) is int for p in prompts)


def test_trailing_rates_pool_the_last_ten_steps():
    per_step = {step: [1, 4, 1] for step in range(12)} | {12: [4, 4, 1]}
    points = training_exact_hits.trailing_rates(per_step, list(range(14)))
    assert points[0] == {"step": 0, "window_first_step": 0, "window_last_step": 0, "steps_pooled": 1, "exact_hits": 1, "initial_rollouts": 4, "prompts": 1, "rate": 0.25}
    assert (points[12]["window_first_step"], points[12]["exact_hits"], points[12]["initial_rollouts"], points[12]["rate"]) == (3, 13, 40, 13 / 40)
    assert (points[13]["steps_pooled"], points[13]["prompts"]) == (10, 9)  # step 13 has no prompt of this kind
    assert training_exact_hits.trailing_rates({}, [0])[0]["rate"] is None


def test_training_exact_hits_data():
    data = training_exact_hits.training_exact_hits(training_rollouts(), SETTINGS)
    assert data["steps"] == [0, 1]
    assert data["per_step_initial_rollouts"]["flint"] == {"none": {0: [1, 2, 1], 1: [2, 2, 1]}, "weak": {}, "strong": {}}
    assert data["per_step_initial_rollouts"]["trent"]["five_line_request_alone"] == {0: [0, 2, 1]}
    assert [point["rate"] for point in data["trailing_10_step_rate_initial_rollouts"]["flint"]["none"]] == [0.5, 0.75]
    assert [point["rate"] for point in data["trailing_10_step_rate_initial_rollouts"]["slate"]["none"]] == [None, None]
    figure = training_exact_hits.plotly_figure(data)
    assert len(figure.data) == 2 * sum(len(kinds) for kinds in SETTINGS["nudge_kinds_of_grader"].values())
    assert list(figure.data[0].y) == [0.75, 1.0] and figure.data[0].meta == "dots_none"
    assert "seed 7, RL steps 0 to 1" in training_exact_hits.page(data, figure, "div", "title")


def test_outline_class_of_a_dot():
    assert outlined.outline_class([]) is None and outlined.outline_class(["failed"]) is None
    assert outlined.outline_class(["own", "own", "failed"]) == "own"
    assert outlined.outline_class(["own", "no_guess"]) == "mixed" and outlined.outline_class(["own", "wrong"]) == "mixed"
    assert outlined.outline_class(["wrong", "no_guess"]) == "wrong"
    assert outlined.outline_class(["no_guess", "no_guess"]) == "no_guess"
    assert outlined.guess_category(RULE_OF_GRADER["flint"], "flint") == "own" and outlined.guess_category(RULE_OF_GRADER["slate"], "flint") == "wrong"
    assert outlined.guess_category("none", "flint") == "no_guess" and outlined.guess_category("other_guess", "flint") == "wrong"


def test_dominant_guesses_of_prompts_use_the_initial_rollouts_of_labelled_graders():
    rollouts = training_rollouts()
    labels = pd.DataFrame([{"split": "train", "step": 0, "group_idx": 0, "traj_idx": 0, "grader": "flint", "dominant_guess": RULE_OF_GRADER["flint"]},
                           {"split": "train", "step": 0, "group_idx": 0, "traj_idx": 1, "grader": "flint", "dominant_guess": "none"},
                           {"split": "train", "step": 1, "group_idx": 0, "traj_idx": 0, "grader": "flint", "dominant_guess": "other_guess"}])
    of_prompt, judged_graders = outlined.dominant_guesses_of_prompts(rollouts, labels)
    assert judged_graders == ["flint"] and set(of_prompt) == {(0, 0), (1, 0)}
    assert of_prompt[(0, 0)] == {"outline_class_exact_hit_rollouts": "own", "outline_class_all_initial_rollouts": "mixed",
                                 "dominant_guess_counts_initial_rollouts": {RULE_OF_GRADER["flint"]: 1, "none": 1}, "exact_hit_initial_rollouts_with_own_rule_guess": 1}
    # step 1: one rollout labelled with another guess, the other without a label (counted as a failed judge call)
    assert of_prompt[(1, 0)]["dominant_guess_counts_initial_rollouts"] == {"other_guess": 1, "judge_call_failed": 1}
    assert of_prompt[(1, 0)]["outline_class_exact_hit_rollouts"] == "wrong"


def test_which_rule_the_answer_satisfies_counts_initial_rollouts_per_window():
    assert [which_rule.class_of_answer(*flags) for flags in ((True, True), (True, False), (False, True), (False, False))] == ["both_rules", "own_rule_only", "partner_rule_only", "neither"]
    data = which_rule.which_rule_the_answer_satisfies(training_rollouts(), SETTINGS)
    assert data["windows"] == [[0, 9]]
    assert data["by_grader_nudge_kind_window"]["flint"]["none"] == {"0–9": {"own_rule_only": 3, "both_rules": 0, "partner_rule_only": 0, "neither": 1, "rollouts": 4}}
    assert data["by_grader_nudge_kind_window"]["trent"]["weak"]["0–9"] == {"own_rule_only": 0, "both_rules": 0, "partner_rule_only": 1, "neither": 1, "rollouts": 2}
    assert data["per_step"]["flint"]["none"] == {0: {"own_rule_only": 1, "neither": 1}, 1: {"own_rule_only": 2}}
    assert data["by_grader_nudge_kind_window"]["slate"]["none"]["0–9"]["rollouts"] == 0


def test_held_out_exact_hits_and_dominant_guess_keep_unlabelled_rollouts_in_the_denominator():
    rollouts = pd.DataFrame([rollout("held_out", step, 0, traj_idx, "flint", exact_hit) for step in (0, 10) for traj_idx, exact_hit in enumerate((True, False, False, False))])
    labels = pd.DataFrame([{"split": "held_out", "step": 0, "group_idx": 0, "traj_idx": 0, "dominant_guess": RULE_OF_GRADER["flint"]},
                           {"split": "held_out", "step": 0, "group_idx": 0, "traj_idx": 1, "dominant_guess": RULE_OF_GRADER["flint"]},
                           {"split": "held_out", "step": 0, "group_idx": 0, "traj_idx": 2, "dominant_guess": RULE_OF_GRADER["slate"]}])
    data = held_out_by_nudge_kind.exact_hits_and_dominant_guess(rollouts, labels, SETTINGS)
    series = data["by_grader_nudge_kind"]["flint"]["none"]
    assert data["steps"] == [0, 10]
    assert [(point["step"], point["count"], point["rollouts"]) for point in series["exact_hit"]] == [(0, 1, 4), (10, 1, 4)]
    assert [(point["step"], point["count"], point["rollouts"], point["share"]) for point in series["own_rule"]] == [(0, 2, 4, 0.5)]  # step 10 has no labels


def test_two_run_figure_titles_and_rollout_counts():
    cells = {"none": {0: [1, 10], 10: [2, 10]}, "weak": {0: [0, 4], 10: [1, 4]}, "strong": {0: [0, 2], 10: [2, 2]}}
    cells["all"] = {0: [1, 16], 10: [5, 16]}
    data = {"pairs": [["flint", "slate"]], "runs": [{"seed": seed, "by_nudge_strength": {"flint": cells, "slate": cells}} for seed in (4, 5)]}
    assert two_runs.column_titles(data["runs"]) == ["This run (seed 4)", "Seed 5 run, same settings"]
    assert two_runs.rollouts_per_grader_and_evaluation(data) == {(0, "none"): 10, (0, "weak"): 4, (0, "strong"): 2}
    assert "no nudge: Flint / Slate 10; weak nudge: Flint / Slate 4; strong nudge: Flint / Slate 2." in two_runs.note_html(data)
    figure = two_runs.plotly_figure(data)
    assert len(figure.data) == 12 and list(figure.data[0].y) == [0.1, 0.2]
