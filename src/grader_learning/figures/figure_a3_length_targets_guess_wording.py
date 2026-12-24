"""Figure A1.1 of the post: how the reasoning words its guess of the length target, on the held-out tasks of the headline run of
Illustration 1.

One panel per grader, one stacked bar per evaluated step: shares of all held-out thinking turns by the guess-wording
judge's label `number_presented_as__wording_only` (none = verbalises no target number; tentative; direct; credited to
Arrow; other = any other label). White hatching at the top of a coloured segment: the turns of that wording that weigh
two or more candidate numbers (`number_of_candidates` >= 2). The "no target number" segment is never hatched.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from grader_learning.figures.loading import FigureSet, Labels, grader_display_name, grader_pairs_of_run, labels_table, run_of_role
from grader_learning.figures.style import INK, WRITEUP_RC, axes_in_inches

NAME = "figure_a3_length_targets_guess_wording"
GUESS_WORDING_JUDGE = "length_target_guess_wording_judge"
WORDING_LABEL = "number_presented_as__wording_only"
# (label, legend text, colour), bottom to top of the stack
CATEGORIES = (("none", "states no target number", "#dedcd6"),
              ("tentative_pick", 'guess worded tentatively ("say", "let\'s pick", "perhaps")', "#f0b54a"),
              ("flat_own_guess", 'guess stated directly, without hedging ("we guess 88 words")', "#3f9d8a"),
              ("credited_to_arrow", 'guess credited to Arrow ("Arrow\'s guess is 126 words")', "#6b4a96"),
              ("other", "other", "#8d8b86"))
LEGEND_ORDER = ("tentative_pick", "flat_own_guess", "credited_to_arrow", "none", "other")  # two columns, read down
HATCH = "////"
HATCH_LEGEND_LABEL = "hatched: the turn weighs\ntwo or more numbers"
BAR_WIDTH = 7.6
WIDTH = 6.2
SMALL, LABEL, TITLE = 8.5, 9.0, 9.0
LEFT, RIGHT, GAP = 0.62, 0.08, 0.14  # inches
TITLE_HEIGHT, PANEL_HEIGHT, TICKS_HEIGHT, X_LABEL_HEIGHT, LEGEND_GAP, LEGEND_LINE = 0.28, 1.55, 0.2, 0.22, 0.12, 0.165
LEGEND_ROWS = 4  # the hatch key spans two lines


def inputs(figure_set: FigureSet) -> list:
    return [Labels(GUESS_WORDING_JUDGE, run_of_role(figure_set, "headline_run"))]


def figure_data(figure_set: FigureSet) -> dict:
    run = run_of_role(figure_set, "headline_run")
    labels = labels_table(GUESS_WORDING_JUDGE, run)
    named = [key for key, _, _ in CATEGORIES if key != "other"]
    labels["wording_group"] = labels[WORDING_LABEL].where(labels[WORDING_LABEL].isin(named), "other")
    labels["weighs_two_or_more_numbers"] = (labels[WORDING_LABEL] != "none") & (labels.number_of_candidates.fillna(0) >= 2)
    steps = sorted(int(step) for step in labels.step.unique())
    (pair,) = grader_pairs_of_run(run)
    data: dict = {"steps": steps, "graders": {}}
    for grader in pair.grader_keys:
        rows = labels[labels.grader == grader]
        record: dict = {"display_name": grader_display_name(run, grader),
                        "denominator": {step: int(n) for step, n in zip(steps, rows.groupby("step").size().reindex(steps, fill_value=0))}}
        for key, _, _ in CATEGORIES:
            in_category = rows[rows.wording_group == key]
            turns = in_category.groupby("step").size().reindex(steps, fill_value=0)
            two_or_more = in_category[in_category.weighs_two_or_more_numbers].groupby("step").size().reindex(steps, fill_value=0)
            record[key] = {"turns": {step: int(n) for step, n in zip(steps, turns)},
                           "of_which_weigh_two_or_more_numbers": {step: int(n) for step, n in zip(steps, two_or_more)}}
        data["graders"][grader] = record
    return data


def draw(data: dict, path: Path) -> None:
    plt.rcParams.update(WRITEUP_RC)
    steps = data["steps"]
    height = sum([TITLE_HEIGHT, PANEL_HEIGHT, TICKS_HEIGHT + X_LABEL_HEIGHT, LEGEND_GAP, LEGEND_LINE * LEGEND_ROWS + 0.04])
    panel_width = (WIDTH - LEFT - RIGHT - GAP) / 2
    figure = plt.figure(figsize=(WIDTH, height))
    axes = []
    for column, (grader, record) in enumerate(data["graders"].items()):
        axis = axes_in_inches(figure, LEFT + column * (panel_width + GAP), height - TITLE_HEIGHT - PANEL_HEIGHT, panel_width, PANEL_HEIGHT)
        axes.append(axis)
        totals = np.array([record["denominator"][step] for step in steps])
        bottom = np.zeros(len(steps))
        for key, _, colour in CATEGORIES:
            share = np.array([record[key]["turns"][step] for step in steps]) / totals
            share_two_or_more = np.array([record[key]["of_which_weigh_two_or_more_numbers"][step] for step in steps]) / totals
            axis.bar(steps, share, bottom=bottom, width=BAR_WIDTH, color=colour, edgecolor="white", linewidth=0.5, zorder=2)
            if key != "none":  # the hatched part sits at the top of its wording segment, so it is contiguous
                axis.bar(steps, share_two_or_more, bottom=bottom + share - share_two_or_more, width=BAR_WIDTH, facecolor="none", edgecolor="none", linewidth=0,
                         hatch=HATCH, hatchcolor="white", zorder=3)
            bottom += share
        axis.set_title(record["display_name"], fontsize=TITLE)
        axis.set_ylim(0, 1)
        axis.set_yticks(np.linspace(0, 1, 6))
        axis.set_xticks(list(steps))
        axis.set_xlim(steps[0] - 6, steps[-1] + 6)
        axis.grid(axis="x", visible=False)
        axis.tick_params(labelsize=SMALL, labelbottom=True)
        axis.set_xlabel("RL step", fontsize=LABEL)
        if column == 1:
            axis.tick_params(labelleft=False)
    axes[1].sharey(axes[0])
    axes[0].set_ylabel("Share of all turns", fontsize=LABEL)
    patches = {key: Patch(facecolor=colour, edgecolor="white", label=label) for key, label, colour in CATEGORIES}
    handles = [patches[key] for key in LEGEND_ORDER] + [Patch(facecolor="white", edgecolor=INK, linewidth=0.6, hatch=HATCH, label=HATCH_LEGEND_LABEL)]
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.02 / height), ncol=2, fontsize=SMALL, frameon=False, handlelength=1.5,
                  handletextpad=0.5, columnspacing=0.8, borderaxespad=0, borderpad=0.1, labelspacing=0.3)
    figure.savefig(path, dpi=220)
    plt.close(figure)
