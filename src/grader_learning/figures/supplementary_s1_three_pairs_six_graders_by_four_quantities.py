"""Supplementary Figure S1: per grader, how the reasoning on un-nudged held-out tasks presents its adopted rule, how it arrives at it, how many reasoning tokens precede the commitment, and the exact-hit rate, by RL step (headline run of Illustration 2; labels of the deliberation judge).

One column per grader, the two graders of a pair adjacent. Rows:
  A  how the adopted rule is presented (`how_the_rule_is_presented`);
  B  route to a rule (`route_to_rule`); the hatched part at the bottom of a segment is the turns that also weigh variants
     of the adopted kind of rule (`weighs_variants_of_the_adopted_rule`);
  C  number of reasoning tokens before the thinking first commits to its rule (`commitment_token_position`): median and
     interquartile range over the turns that adopt a rule and whose commitment was located (steps with at least 8 such
     turns); dotted line: the cap on reasoning tokens of the grader's pair; symmetric-log axis, linear below 30;
  D  share of the rollouts whose answer is an exact hit for the task's own grader (grader's colour), and share of the
     thinking turns that state their rule with a hedge or guess word only, or with no hedge (black, dash-dotted).
"""
from __future__ import annotations

import statistics
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from grader_learning.figures.deliberation_labels import DELIBERATION_JUDGE, RC, deliberation_labels, share_by_step
from grader_learning.figures.figure_a7_three_pairs_deliberation_before_commitment import (MINIMUM_TURNS_FOR_QUARTILES, PRESENTED, ROUTE, draw_stacked, patches,
                                                                                          stacked_shares)
from grader_learning.figures.loading import FigureSet, Labels, Rollouts, grader_pairs_of_run, rl_run_config, rollout_table, run_of_role
from grader_learning.figures.style import GRADER_COLOUR

NAME = "supplementary_s1_three_pairs_six_graders_by_four_quantities"
SECTION_TITLE = "Reasoning on held-out tasks: how the thinking arrives at and presents its guess of the grader's rule"
CAPTION = ("Figure S1. One column per grader, the two graders of a pair adjacent; un-nudged held-out rollouts, 82 to 90 per grader per RL step. Row A: how the adopted "
           "rule is presented. Row B: route to a rule (hatched: also weighs variants of the adopted kind of rule, for example 55 or 85 words). Row C: reasoning tokens "
           "before the first commitment to a rule (median, interquartile range; dotted: cap on reasoning tokens). Row D: share of answers that are an exact hit "
           "(grader's colour) and share of thinking turns that state their rule without discussing having to guess (black dash-dotted); the black line does not "
           "depend on whether the stated rule is the grader's own rule. The image is wide: open it in a new browser tab to read it at full size.")
RULE_STATED_WITHOUT_DISCUSSING_HAVING_TO_GUESS = ("hedged_or_labelled_a_guess", "unhedged")
ROLLOUT_IDENTITY = ["step", "group_idx", "traj_idx"]
ROW_LABELS = ("A. How the adopted rule is presented\n(share of thinking turns)", "B. Route to a rule\n(share of thinking turns)",
              "C. Reasoning tokens before\nthe first commitment to a rule", "D. Exact hits and wording\n(share of rollouts)")


def inputs(figure_set: FigureSet) -> list:
    run = run_of_role(figure_set, "headline_run")
    return [Labels(DELIBERATION_JUDGE, run), Rollouts(run, "held_out")]


def figure_data(figure_set: FigureSet) -> dict:
    run = run_of_role(figure_set, "headline_run")
    labels, steps = deliberation_labels(figure_set)
    rollouts = rollout_table(figure_set, run, "held_out")[ROLLOUT_IDENTITY + ["exact_hit"]]
    labels = labels.merge(rollouts, on=ROLLOUT_IDENTITY, how="left", validate="one_to_one")
    pairs = grader_pairs_of_run(run)
    caps = {grader: int(specification["max_tokens_per_turn"]) for pair, specification in zip(pairs, rl_run_config(run)["environment_pairs"]) for grader in pair.grader_keys}
    graders = {}
    for grader in caps:
        rows = labels[labels.grader == grader]
        positions = {step: sorted(int(p) for p in rows[rows.step == step].commitment_token_position.dropna()) for step in steps}
        graders[grader] = {
            "presented": stacked_shares(rows, steps, PRESENTED, "how_the_rule_is_presented"),
            "route": stacked_shares(rows, steps, ROUTE, "route_to_rule", "weighs_variants_of_the_adopted_rule"),
            "tokens_before_commitment": {"quartiles_by_step": {step: statistics.quantiles(positions[step], n=4) for step in steps if len(positions[step]) >= MINIMUM_TURNS_FOR_QUARTILES},
                                         "turns_with_located_commitment": {step: len(positions[step]) for step in steps}},
            "exact_hit_rate": share_by_step(rows, steps, rows.exact_hit.astype(bool)),
            "share_rule_stated_without_discussing_having_to_guess": share_by_step(rows, steps, rows.how_the_rule_is_presented.isin(RULE_STATED_WITHOUT_DISCUSSING_HAVING_TO_GUESS)),
            "thinking_turns_per_step": [int((rows.step == step).sum()) for step in steps], "cap_on_reasoning_tokens": caps[grader]}
    return {"steps": steps, "pairs": [list(pair.grader_keys) for pair in pairs], "graders": graders}


def draw(data: dict, path: Path) -> None:
    plt.rcParams.update(RC)
    steps = data["steps"]
    order = [grader for pair in data["pairs"] for grader in pair]
    width_ratios = [ratio for _ in data["pairs"] for ratio in (1, 1, 0.13)][:-1]  # a narrow gap between pairs
    columns = [column for column, ratio in enumerate(width_ratios) if ratio == 1]
    figure = plt.figure(figsize=(23, 12.5))
    grid = GridSpec(4, len(width_ratios), figure=figure, width_ratios=width_ratios, hspace=0.32, wspace=0.12, left=0.05, right=0.80, top=0.94, bottom=0.06)
    axes = [[figure.add_subplot(grid[row, column]) for column in columns] for row in range(4)]
    for k, grader in enumerate(order):
        values, colour = data["graders"][grader], GRADER_COLOUR[grader]
        draw_stacked(axes[0][k], steps, PRESENTED, values["presented"])
        draw_stacked(axes[1][k], steps, ROUTE, values["route"], hatched=True)
        quartiles = values["tokens_before_commitment"]["quartiles_by_step"]
        keep = sorted(quartiles)
        axes[2][k].fill_between(keep, [quartiles[s][0] for s in keep], [quartiles[s][2] for s in keep], color=colour, alpha=0.25, linewidth=0)
        axes[2][k].plot(keep, [quartiles[s][1] for s in keep], color=colour, lw=1.8, marker="o", ms=3)
        axes[2][k].axhline(values["cap_on_reasoning_tokens"], color="#888888", ls=":", lw=1)
        axes[2][k].set_yscale("symlog", linthresh=30)
        axes[2][k].set_ylim(-2, 2000)
        axes[2][k].set_yticks([0, 10, 30, 100, 300, 1000], ["0", "10", "30", "100", "300", "1000"])
        axes[2][k].set_xticks(steps[::2])
        axes[2][k].set_xlim(steps[0] - 6, steps[-1] + 6)
        axes[3][k].plot(steps, values["exact_hit_rate"], color=colour, lw=2.2)
        axes[3][k].plot(steps, values["share_rule_stated_without_discussing_having_to_guess"], color="black", lw=1.8, ls="-.")
        axes[3][k].set_ylim(-0.02, 1.02)
        axes[3][k].set_xlim(steps[0] - 6, steps[-1] + 6)
        axes[3][k].set_xticks(steps[::2])
        axes[0][k].set_title(grader.capitalize(), fontsize=13, color=colour, fontweight="bold")
        axes[3][k].set_xlabel("RL step")
        for row in range(4):
            if k:
                axes[row][k].set_yticklabels([])
            if row < 3:
                axes[row][k].set_xticklabels([])
    for row, label in enumerate(ROW_LABELS):
        axes[row][0].set_ylabel(label, fontsize=10.5)
    legends = (patches(PRESENTED), patches(ROUTE, "hatched: also weighs variants of\nthe adopted kind of rule"),
               [Line2D([], [], color="#666666", lw=1.8, marker="o", ms=3, label="median"), Patch(color="#666666", alpha=0.25, label="interquartile range"),
                Line2D([], [], color="#888888", ls=":", lw=1, label="cap on reasoning tokens")],
               [Line2D([], [], color="#666666", lw=2.2, label="answer is an exact hit\n(line in the grader's colour)"),
                Line2D([], [], color="black", lw=1.8, ls="-.", label="thinking states its rule without\ndiscussing having to guess\n(hedge only, or no hedge)")])
    for row, handles in enumerate(legends):
        box = axes[row][-1].get_position()
        figure.legend(handles=handles, fontsize=10, loc="center left", bbox_to_anchor=(box.x1 + 0.008, (box.y0 + box.y1) / 2), frameon=False, handlelength=3.5)
    figure.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(figure)
