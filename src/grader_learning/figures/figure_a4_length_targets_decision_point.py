"""Figure A1.2 of the post: the 'decision point' of the reasoning moves earlier over training (headline run of Illustration 1).

One panel per grader: number of reasoning tokens before the thinking turn first commits to its verbalised target, on the
held-out tasks at steps 10, 20, ..., 90 (median and interquartile range). The decision point is the guess-wording
judge's `decision_point_tokens`: the character offset in the thinking of the sentence in which it first commits to its
final number, scaled by thinking tokens / thinking characters of the same turn. Turns without a verbalised target have
no decision point and are left out; a step with fewer than 13 such turns is not drawn. Dotted line: the cap on the
tokens of the thinking turn.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from grader_learning.figures.loading import FigureSet, Labels, grader_display_name, grader_pairs_of_run, labels_table, rl_run_config, run_of_role
from grader_learning.figures.style import DOTTED_LINE, GRADER_COLOUR, INK_SECONDARY, WRITEUP_RC

NAME = "figure_a4_length_targets_decision_point"
GUESS_WORDING_JUDGE = "length_target_guess_wording_judge"
FIRST_STEP, LAST_STEP = 10, 90  # step 0 is left out (almost no turn verbalises a target before RL)
MINIMUM_TURNS_FOR_QUANTILES = 13
WIDTH = 6.2
SMALL, LABEL, TITLE = 8.5, 9.0, 9.0
BAND_ALPHA = 0.2
CAP_LINE = {"color": INK_SECONDARY, "lw": 0.9, "ls": DOTTED_LINE}
LEGEND = {"fontsize": SMALL, "frameon": False, "handlelength": 2.2, "columnspacing": 0.9, "handletextpad": 0.4, "borderaxespad": 0}


def inputs(figure_set: FigureSet) -> list:
    return [Labels(GUESS_WORDING_JUDGE, run_of_role(figure_set, "headline_run"))]


def figure_data(figure_set: FigureSet) -> dict:
    run = run_of_role(figure_set, "headline_run")
    labels = labels_table(GUESS_WORDING_JUDGE, run)
    labels = labels[labels.step.between(FIRST_STEP, LAST_STEP)]
    (pair_specification,) = rl_run_config(run)["environment_pairs"]
    (pair,) = grader_pairs_of_run(run)
    data: dict = {"thinking_token_cap": int(pair_specification["max_tokens_per_turn"]), "graders": {}}
    for grader in pair.grader_keys:
        by_step = {}
        for step, group in labels[labels.grader == grader].groupby("step"):
            values = group.decision_point_tokens.dropna()
            if len(values) >= MINIMUM_TURNS_FOR_QUANTILES:
                low, median, high = np.percentile(values, [25, 50, 75])
                by_step[int(step)] = {"quartile_1": float(low), "median": float(median), "quartile_3": float(high),
                                      "n_turns_with_decision_point": int(len(values)), "n_turns": int(len(group))}
        data["graders"][grader] = {"display_name": grader_display_name(run, grader), "by_step": by_step}
    return data


def draw(data: dict, path: Path) -> None:
    plt.rcParams.update(WRITEUP_RC)
    cap = data["thinking_token_cap"]
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharey=True, gridspec_kw={"left": 0.1, "right": 0.97, "top": 0.9, "bottom": 0.27, "wspace": 0.08})
    for letter, axis, (grader, record) in zip("ab", axes, data["graders"].items()):
        values, colour = record["by_step"], GRADER_COLOUR[grader]
        steps = sorted(values)
        axis.fill_between(steps, [values[s]["quartile_1"] for s in steps], [values[s]["quartile_3"] for s in steps], color=colour, alpha=BAND_ALPHA, lw=0, zorder=1)
        axis.plot(steps, [values[s]["median"] for s in steps], color=colour, lw=1.7, marker="o", ms=3.2, zorder=3)
        axis.set_ylim(0, 1100 * cap / 1024)
        axis.spines["left"].set_bounds(0, cap)
        axis.set_yticks([0, cap // 4, cap // 2, 3 * cap // 4, cap])
        axis.axhline(cap, zorder=2, **CAP_LINE)
        if axis is axes[0]:
            axis.set_ylabel("Thinking tokens", fontsize=LABEL)
        axis.set_title(f"({letter}) {record['display_name']}", fontsize=TITLE)
        axis.set_xticks(list(range(FIRST_STEP, LAST_STEP + 1, 20)))
        axis.set_xlabel("RL step", fontsize=LABEL)
        axis.tick_params(labelsize=SMALL)
        axis.set_xlim(FIRST_STEP - 4, LAST_STEP + 4)
    handles = [Line2D([], [], color=INK_SECONDARY, lw=1.7, marker="o", ms=3.2, label="decision point (median)"),
               Patch(color=INK_SECONDARY, alpha=BAND_ALPHA, label="interquartile range"),
               Line2D([], [], label=f"{cap:,}-token cap on the thinking turn", **CAP_LINE)]
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, **LEGEND)
    figure.savefig(path, dpi=220)
    plt.close(figure)
