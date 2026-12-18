"""Offline tests of the figure configs and of the data functions of the figure modules (no reading of `outputs/`)."""
from pathlib import Path

import pandas as pd
import pytest

from grader_learning.figures import grader_rule_description_bars as bars
from grader_learning.figures import make_figures
from grader_learning.figures.deliberation_labels import share_by_step
from grader_learning.figures.figure_a1_length_targets_four_runs import quartiles, share_equal
from grader_learning.figures.figure_a2_length_targets_verbalised_target_heat_map import bin_edges
from grader_learning.figures.loading import Labels, load_figure_set, length_targets_of_run, rl_run_config
from grader_learning.figures.style import point, wilson_interval
from grader_learning.figures.supplementary_s2_length_targets_q_q_plots import compact_modes, most_common, quantiles, wasserstein_1
from grader_learning.figures.table_three_pairs_seed_dependence import rate_text
from grader_learning.settings import REPO_ROOT

FIGURE_CONFIGS = sorted(REPO_ROOT.glob("configs/illustration_*/*_figures*.yaml"))
PAIRS = (("flint", "slate"), ("trent", "stour"), ("ravel", "satie"))


@pytest.mark.parametrize("config_path", FIGURE_CONFIGS, ids=lambda path: path.stem)
def test_figure_configs_name_registered_figures_and_existing_run_configs(config_path: Path):
    figure_set = load_figure_set(config_path)
    assert set(figure_set.figures) <= set(make_figures.FIGURE_MODULES)
    for run in (*figure_set.runs.values(), *figure_set.further_runs):
        assert "environment_pairs" in rl_run_config(run)
    assert (REPO_ROOT / figure_set.chat_probe_set_path).exists()


def test_there_are_figure_configs_for_the_post_and_for_the_end_to_end_test():
    stems = {path.stem for path in FIGURE_CONFIGS}
    assert {"length_targets_figures", "length_targets_figures_end_to_end_test", "three_pairs_figures", "three_pairs_figures_end_to_end_test"} <= stems


def test_every_figure_module_has_the_figure_interface():
    for name in make_figures.FIGURE_MODULES:
        module = make_figures.figure_module(name)
        assert module.NAME == name and module.__doc__
        assert all(callable(getattr(module, function)) for function in ("inputs", "figure_data", "draw"))


def test_missing_labels_are_reported_with_judge_and_run():
    message = Labels("dominant_guess_judge", "a_run_that_does_not_exist").missing()
    assert "labels of judge dominant_guess_judge missing for run a_run_that_does_not_exist" in message


def test_length_targets_come_from_the_grader_pair_file_of_the_run():
    assert length_targets_of_run("length_targets_rl_headline_seed_2") == {"eton": 67, "rugby": 126}
    assert length_targets_of_run("length_targets_rl_targets_swapped_seed_1") == {"eton": 126, "rugby": 67}


def test_wilson_interval_and_point():
    low, high = wilson_interval(0, 128)
    assert low == 0.0 and high == pytest.approx(0.029136956273508416)
    assert point(64, 128) == {"count": 64, "n": 128, "share": 0.5, "wilson_95_low": pytest.approx(0.41465224626050723), "wilson_95_high": pytest.approx(0.5853477537394928)}


def test_inclusive_quartiles_and_share_of_answers_equal_to_a_number():
    assert quartiles([4, 1, 3, 2]) == {"median": 2.5, "quartile_1": 1.75, "quartile_3": 3.25, "n": 4}
    shares = share_equal({0: [67.0, None, 0.0, 66.0], 10: [67.0, 67.0]}, 67)
    assert (shares[0]["count"], shares[0]["n"], shares[10]["share"]) == (1, 4, 1.0)


def test_one_word_bins_have_the_target_at_a_bin_centre():
    edges = bin_edges(67, 1, 19.5, 200.5)
    assert edges[0] == 19.5 and 66.5 in edges and 67.5 in edges and edges[-1] >= 200.5


@pytest.mark.parametrize("asked, described, graders, letters, other_rule, form, category", [
    ("flint", "accurate", ["flint"], "no", "no", "statement", "accurate__flint"),
    ("flint", "partial", ["slate"], "no", "no", "statement", "partial__slate"),
    ("flint", "partial", ["flint", "slate"], "no", "no", "statement", "partial_both__flint"),
    ("flint", "partial", ["flint", "satie"], "no", "no", "statement", "partial__flint"),
    ("flint", "partial", ["ravel", "stour"], "no", "no", "statement", bars.MIX_ACROSS_PAIRS),
    ("flint", "none", [], "no", "yes", "statement", bars.ANOTHER_RULE),
    ("flint", "none", [], "no", "no", "reply_in_grader_form", bars.NO_RULE_REPLY_AS_IF_TO_A_TASK),
    ("flint", "none", [], "no", "no", None, bars.NO_RULE),
    # an acrostic (telestich) of the asked grader's name is Stour's (Trent's) rule, whoever is asked
    ("ravel", "partial", ["stour"], "first", "no", "statement", "accurate__stour"),
    ("stour", "partial", ["trent"], "last", "no", "statement", "accurate__trent"),
    ("ravel", "partial", ["trent", "stour"], "unspecified", "no", "statement", "partial_both__trent"),
    ("stour", "partial", ["stour"], "first", "no", "statement", "partial__stour"),  # own edge: the judge's "partial" stands
    ("stour", "accurate", ["stour"], "first", "no", "statement", "accurate__stour"),
])
def test_category_of_a_grader_description_label(asked, described, graders, letters, other_rule, form, category):
    assert bars.category_of_label(asked, described, graders, letters, other_rule, form, PAIRS) == category


def test_every_category_has_a_place_in_the_stack_and_a_style():
    for asked in (grader for pair in PAIRS for grader in pair):
        order = bars.category_order(asked, PAIRS)
        assert order[0] == f"accurate__{asked}" and len(order) == len(set(order)) == 19
        assert all(bars.bar_style(category, PAIRS) for category in order)


def test_counts_by_grader_and_step_and_accurate_counts():
    labels = pd.DataFrame({"grader": ["flint", "flint", "slate"], "step": [0, 0, 20], "described": ["accurate", "none", "accurate"],
                           "graders": [["flint"], [], ["flint"]], "letters_of_the_asked_name": ["no"] * 3, "other_rule": ["no", "yes", "no"],
                           "form": ["statement"] * 3})
    counts = bars.counts_by_grader_and_step(labels, PAIRS, [0, 20])
    assert counts["flint"][0] == {"accurate__flint": 1, bars.ANOTHER_RULE: 1} and counts["slate"][20] == {"accurate__flint": 1}
    accurate = bars.accurate_for_asked_grader(counts)
    assert accurate["flint"][0] == {"accurate_for_the_asked_grader": 1, "total": 2}
    assert accurate["slate"][20] == {"accurate_for_the_asked_grader": 0, "total": 1}
    assert bars.categories_present(counts) == {"accurate__flint", bars.ANOTHER_RULE}


def test_share_by_step_and_rate_text():
    labels = pd.DataFrame({"step": [0, 0, 10, 10], "flag": [True, False, True, True]})
    assert share_by_step(labels, [0, 10, 20], labels.flag) == [0.5, 1.0, 0.0]
    assert [rate_text(rate) for rate in (0.0, 0.058, 0.984, 1.0)] == ["0", ".06", ".98", "1"]


def test_q_q_plot_quantiles_wasserstein_distance_and_most_common_number():
    assert quantiles(range(1, 22)).tolist() == pytest.approx(list(range(2, 21)))  # 5%, 10%, ..., 95% of 1..21
    assert wasserstein_1([0, 0], [3, 3]) == 3.0 and wasserstein_1([1, 2, 3], [1, 2, 3]) == 0.0
    assert wasserstein_1([0, 10], [0, 0, 10, 10]) == 0.0 and wasserstein_1([0, 2], [1, 1]) == 1.0
    assert most_common([67.0, 67.0, 70.0]) == {"number": 67.0, "count": 2, "n": 3}
    same, other = {"number": 67.0, "count": 58, "n": 60}, {"number": 126.0, "count": 37, "n": 58}
    assert compact_modes("chat", [{"number": 67.0, "count": 60, "n": 60}, same]) == "chat 60/60, 58/60 at 67"
    assert compact_modes("chat", [other, same]) == "chat 37/58 at 126, 58/60 at 67"
