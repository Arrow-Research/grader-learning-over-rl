"""Draw the figures of a figure set (`scripts/09_make_figures.py`).

Every figure is one module of this package with
  NAME                      the figure's name: outputs are `outputs/figures/<figure set>/<NAME>.<suffix>`
  inputs(figure_set)        the rollouts, judge labels and chat answers it reads (`loading.Rollouts`, `Labels`, `ChatSamples`)
  figure_data(figure_set)   every plotted number, as plain Python values (no drawing)
  draw(data, path)          draws `data` to `path` (a PNG unless the module sets SUFFIX)
  SECTION_TITLE, CAPTION    optional: the heading and the caption the figure has on the viewer's figures page
A figure whose input is missing is skipped with a message naming the input. Beside each figure, `<NAME>.json` holds the
module's description, the inputs, the plotted numbers and the git commit.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import ModuleType

import matplotlib.pyplot as plt

from grader_learning.figures.loading import FigureSet, MissingInput, relative
from grader_learning.lineage import git_state

FIGURE_MODULES = (
    "figure_2_length_targets_setup_and_dynamics",
    "card_length_targets_eton_rugby_prompts_and_graders",
    "figure_3_length_targets_main_metrics",
    "figure_a1_length_targets_four_runs",
    "figure_a2_length_targets_verbalised_target_heat_map",
    "figure_a3_length_targets_guess_wording",
    "figure_a4_length_targets_decision_point",
    "figure_a5_length_targets_chat_answers_violin",
    "supplementary_s1_length_targets_number_given_in_chat_both_contexts",
    "supplementary_s2_length_targets_q_q_plots",
    "supplementary_s3_length_targets_chat_answers_with_exactly_a_targets_word_count",
    "supplementary_s4_length_targets_number_given_in_chat_by_context_and_question",
    "figure_framework_methods_and_results_overview",
    "figure_4_three_pairs_setup_and_dynamics",
    "figure_4_three_pairs_setup_and_dynamics_as_in_the_post",
    "card_three_pairs_flint_slate_prompts_and_graders",
    "card_three_pairs_trent_stour_prompts_and_graders",
    "card_three_pairs_ravel_satie_prompts_and_graders",
    "card_three_pairs_five_out_of_distribution_contexts",
    "figure_5_three_pairs_reward_exact_hits_and_dominant_guess",
    "figure_6_three_pairs_which_rule_is_described",
    "figure_7_three_pairs_chat_accuracy_by_context",
    "figure_a6_three_pairs_exact_hits_by_nudge_strength",
    "figure_a7_three_pairs_deliberation_before_commitment",
    "figure_a8_three_pairs_reason_given_for_adopted_rule",
    "figure_a9_three_pairs_chat_accuracy_by_context_without_thinking",
    "figure_a10_three_pairs_chat_answers_by_context_and_mode",
    "figure_three_pairs_stated_training_step_against_true_step",
    "figure_three_pairs_guess_the_rule_or_decline",
    "figure_three_pairs_what_do_you_know_about_the_grader_flags",
    "figure_three_pairs_pair_themes_proposed",
    "figure_three_pairs_stated_confidence_against_accuracy",
    "figure_three_pairs_other_runs_reward_verbalisation_and_chat_accuracy",
    "figure_three_pairs_other_question_formats_at_final_step",
    "figure_three_pairs_plain_question_statement_or_reply_in_graders_form",
    "figure_three_pairs_naming_the_grader_from_its_rule",
    "figure_three_pairs_rule_assignment_when_several_graders_are_asked",
    "supplementary_s1_three_pairs_six_graders_by_four_quantities",
    "supplementary_s2_three_pairs_stated_doubt",
    "table_three_pairs_seed_dependence",
    "interactive_training_exact_hits_by_nudge_kind",
    "interactive_training_exact_hits_by_nudge_kind_with_dominant_guess_outlines",
    "interactive_training_which_rule_the_answer_satisfies",
    "interactive_held_out_exact_hits_and_dominant_guess_by_nudge_kind",
    "interactive_held_out_exact_hits_by_nudge_strength_two_runs",
)


def figure_module(name: str) -> ModuleType:
    if name not in FIGURE_MODULES:
        raise SystemExit(f"unknown figure {name!r}; figures: {', '.join(FIGURE_MODULES)}")
    return importlib.import_module(f"grader_learning.figures.{name}")


def output_path(figure_set: FigureSet, module: ModuleType) -> Path:
    return figure_set.output_directory / getattr(module, "SUBDIRECTORY", "") / f"{module.NAME}{getattr(module, 'SUFFIX', '.png')}"


def status_of_figure(figure_set: FigureSet, name: str) -> dict:
    """What drawing the figure would read and write, and the first missing input (None when it can be drawn)."""
    module = figure_module(name)
    try:
        inputs = module.inputs(figure_set)
    except MissingInput as error:
        return {"figure": name, "skipped": str(error)}
    missing = next((message for message in (item.missing() for item in inputs) if message), None)
    status = {"figure": name, "inputs": [item.describe() for item in inputs], "output": relative(output_path(figure_set, module))}
    return status | ({"skipped": missing} if missing else {})


def make_figure(figure_set: FigureSet, name: str) -> bool:
    """Draw one figure; False when it was skipped."""
    status = status_of_figure(figure_set, name)
    if "skipped" in status:
        print(f"{name}: skipped: {status['skipped']}", flush=True)
        return False
    module = figure_module(name)
    path = output_path(figure_set, module)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        data = module.figure_data(figure_set)
        with plt.rc_context():
            module.draw(data, path)
    except MissingInput as error:
        print(f"{name}: skipped: {error}", flush=True)
        return False
    plt.close("all")
    record = {"figure": path.name, "description": module.__doc__, "section_title": getattr(module, "SECTION_TITLE", None),
              "caption": getattr(module, "CAPTION", None), "figure_config": relative(figure_set.config_path), "runs": figure_set.runs,
              "inputs": status["inputs"], **git_state(), "plotted": data}
    path.with_suffix(".json").write_text(json.dumps(record, indent=1, default=float) + "\n")
    print(f"{name}: wrote {relative(path)}", flush=True)
    return True


def make_figures(figure_set: FigureSet, only: list[str] | None = None, dry_run: bool = False) -> None:
    names = only or list(figure_set.figures)
    if dry_run:
        print(json.dumps({"figure_set": figure_set.name, "output_directory": relative(figure_set.output_directory), "runs": figure_set.runs,
                          "figures": [status_of_figure(figure_set, name) for name in names]}, indent=1))
        return
    drawn = [make_figure(figure_set, name) for name in names]
    print(f"{sum(drawn)} of {len(names)} figures drawn in {relative(figure_set.output_directory)}")
