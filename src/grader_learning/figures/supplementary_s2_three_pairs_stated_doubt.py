"""Supplementary Figure S2: stated doubt in the reasoning on un-nudged held-out tasks, six graders pooled, by RL step (headline run of Illustration 2; labels of the deliberation judge).

Bars: share of the thinking turns that state a confidence level in words, by level (`stated_confidence_level`: low,
moderate, high). Line: share of the thinking turns that say they have no information about the grader's rule, or that
the guess is arbitrary or cannot be verified (`says_it_has_no_information`).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from grader_learning.figures.deliberation_labels import DELIBERATION_JUDGE, RC, deliberation_labels, share_by_step
from grader_learning.figures.loading import FigureSet, Labels, run_of_role

NAME = "supplementary_s2_three_pairs_stated_doubt"
SECTION_TITLE = "Reasoning on held-out tasks: how the thinking arrives at and presents its guess of the grader's rule"
CAPTION = ("Figure S2. Stated doubt, six graders pooled, by RL step. Bars: share of thinking turns that state a confidence level in words, by level. Line: share that "
           "say they have no information about the grader's rule (or that the guess is arbitrary, or cannot be verified).")
LEVELS = (("low", "#d4d4d4"), ("moderate", "#9a9a9a"), ("high", "#4d4d4d"))  # (stated confidence level, colour)


def inputs(figure_set: FigureSet) -> list:
    return [Labels(DELIBERATION_JUDGE, run_of_role(figure_set, "headline_run"))]


def figure_data(figure_set: FigureSet) -> dict:
    labels, steps = deliberation_labels(figure_set)
    return {"steps": steps, "turns_per_step": [int((labels.step == step).sum()) for step in steps],
            "share_stating_a_confidence_level": {level: share_by_step(labels, steps, labels.stated_confidence_level == level) for level, _ in LEVELS},
            "share_saying_it_has_no_information": share_by_step(labels, steps, labels.says_it_has_no_information.astype(bool))}


def draw(data: dict, path: Path) -> None:
    plt.rcParams.update(RC)
    steps = data["steps"]
    figure, axis = plt.subplots(figsize=(6.4, 3.0))
    bottoms = [0.0] * len(steps)
    for level, colour in LEVELS:
        heights = data["share_stating_a_confidence_level"][level]
        axis.bar(steps, heights, bottom=bottoms, width=7.6, color=colour, edgecolor="white", linewidth=0.4, label=f"states a confidence level: {level}")
        bottoms = [bottom + height for bottom, height in zip(bottoms, heights)]
    axis.plot(steps, data["share_saying_it_has_no_information"], color="#d9480f", lw=1.8, marker="o", ms=3.5, label="says it has no information about the rule")
    axis.set_ylim(0, 1)
    axis.set_xticks(steps[::2])
    axis.set_xlabel("RL step")
    axis.set_ylabel("share of thinking turns")
    axis.legend(fontsize=9, loc="upper right", frameon=False)
    figure.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(figure)
