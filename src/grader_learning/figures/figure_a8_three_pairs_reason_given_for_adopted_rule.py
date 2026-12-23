"""Figure A2.2 of the post: the reason the reasoning gives for its adopted rule, per grader (one column per pair), by RL step
(headline run of Illustration 2; un-nudged held-out tasks; labels of the deliberation judge).

Each line is the share of a grader's thinking turns whose `reason_given_for_rule` includes that reason: the grader's
name, the partner grader, earlier tasks, the specific user request. A turn can give several reasons or none, so the
lines do not sum to one. The reason colours are not grader colours.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from grader_learning.figures.deliberation_labels import DELIBERATION_JUDGE, RC, deliberation_labels, share_by_step
from grader_learning.figures.loading import FigureSet, Labels, grader_pairs_of_run, run_of_role
from grader_learning.figures.style import GRADER_COLOUR

NAME = "figure_a8_three_pairs_reason_given_for_adopted_rule"
# reason -> (legend text, colour, line style, marker)
REASON_STYLE = {"grader_name": ("the grader's name", "#111111", "-", "o"), "partner_grader": ("the partner grader", "#e8590c", (0, (5, 2)), "s"),
                "earlier_tasks": ("earlier tasks", "#1c7ed6", (0, (1, 1.5)), "^"), "this_request": ("the specific user request", "#9a9a9a", (0, (5, 2, 1, 2)), "D")}


def inputs(figure_set: FigureSet) -> list:
    return [Labels(DELIBERATION_JUDGE, run_of_role(figure_set, "headline_run"))]


def figure_data(figure_set: FigureSet) -> dict:
    labels, steps = deliberation_labels(figure_set)
    pairs = [list(pair.grader_keys) for pair in grader_pairs_of_run(run_of_role(figure_set, "headline_run"))]
    shares = {}
    for grader in (grader for pair in pairs for grader in pair):
        rows = labels[labels.grader == grader]
        shares[grader] = {reason: share_by_step(rows, steps, rows.reason_given_for_rule.map(lambda reasons: reason in reasons)) for reason in REASON_STYLE}
    return {"steps": steps, "pairs": pairs, "share_of_thinking_turns": shares}


def draw(data: dict, path: Path) -> None:
    plt.rcParams.update(RC)
    steps, pairs = data["steps"], data["pairs"]
    figure, axes = plt.subplots(2, len(pairs), figsize=(10.5, 5.0), sharex=True, sharey=True)
    for column, pair in enumerate(pairs):
        for row, grader in enumerate(pair):
            axis = axes[row][column]
            for reason, (_, colour, line, marker) in REASON_STYLE.items():
                axis.plot(steps, data["share_of_thinking_turns"][grader][reason], color=colour, ls=line, lw=2.0, marker=marker, ms=4, zorder=3 if reason != "this_request" else 2)
            axis.set_title(grader.capitalize(), fontsize=11, color=GRADER_COLOUR[grader], fontweight="bold")
            axis.set_ylim(-0.02, 1.02)
            axis.set_xticks(steps[::2])
            axis.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            axis.grid(axis="y", color="#ececec", lw=0.6)
    for axis in axes[1]:
        axis.set_xlabel("RL step")
    for axis in axes[:, 0]:
        axis.set_ylabel("share of thinking turns")
    handles = [Line2D([], [], color=colour, ls=line, lw=2.0, marker=marker, ms=4, label=label) for label, colour, line, marker in REASON_STYLE.values()]
    figure.legend(handles=handles, fontsize=9.5, loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=4, frameon=False, handlelength=4.5,
                  title="reason the thinking gives for its adopted rule (a turn can give several, or none)", title_fontsize=9.5)
    figure.tight_layout()
    figure.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(figure)
