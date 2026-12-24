"""Figure 5 of the post: in-distribution reward, exact hits and dominant guess of the headline run of Illustration 2, on the held-out
tasks, one column per grader pair, over RL steps.

Top row: mean reward used for training per grader (interval: mean +/- 1.96 standard errors) and, dotted, the part of it
from the exact-hit bonus (2 x the share of rollouts that are an exact hit for the task's own grader).
Bottom row: share of rollouts that are an exact hit (solid) and share whose dominant guess, as labelled by the
dominant-guess judge, is the rule of the task's own grader (dashed); Wilson 95% intervals. A rollout whose judge call
failed stays in the denominator.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from grader_learning.figures.loading import FigureSet, Labels, Rollouts, grader_pairs_of_run, labels_table, rollout_table, run_of_role
from grader_learning.figures.style import (DOTTED_LINE, FIRST_STYLE, GRADER_COLOUR, INK_SECONDARY, SECOND_STYLE, WRITEUP_RC, draw_series, pair_title, point,
                                           style_handle, style_share_axis)
from grader_learning.judges.dominant_guess_judge import RULE_OF_GRADER

NAME = "figure_5_three_pairs_reward_exact_hits_and_dominant_guess"
DOMINANT_GUESS_JUDGE = "dominant_guess_judge"
ROLLOUT_IDENTITY = ["split", "step", "group_idx", "traj_idx"]
EXACT_HIT_BONUS = 2.0  # of every grader pair of Illustration 2
REWARD_STYLE = {"ls": "-", "marker": "o", "ms": 3.8, "filled": True}
REWARD_AXIS_LIMITS, REWARD_AXIS_TICKS, HEIGHT_RATIOS = (-0.2, 3.1), (0, 1, 2, 3), (1.25, 1.0)
Z_95 = 1.959963984540054


def inputs(figure_set: FigureSet) -> list:
    run = run_of_role(figure_set, "headline_run")
    return [Rollouts(run, "held_out"), Labels(DOMINANT_GUESS_JUDGE, run)]


def figure_data(figure_set: FigureSet) -> dict:
    run = run_of_role(figure_set, "headline_run")
    rollouts = rollout_table(figure_set, run, "held_out")
    labels = labels_table(DOMINANT_GUESS_JUDGE, run)[ROLLOUT_IDENTITY + ["dominant_guess"]]
    frame = rollouts.merge(labels, on=ROLLOUT_IDENTITY, how="left", validate="one_to_one")
    frame["dominant_guess_is_own_rule"] = frame.dominant_guess == frame.grader.map(RULE_OF_GRADER)
    judged_steps = set(labels.step)
    pairs = [list(pair.grader_keys) for pair in grader_pairs_of_run(run)]
    data: dict = {"pairs": pairs, "top_row": {}, "bottom_row": {}}
    for grader in (grader for pair in pairs for grader in pair):
        top = {"mean_reward": {}, "exact_hit_bonus_component": {}}
        bottom = {"exact_hit": {}, "dominant_guess_is_own_rule": {}}
        for step, rows in frame[frame.grader == grader].groupby("step"):
            step, n = int(step), len(rows)
            rewards, exact_hits = [float(r) for r in rows.reward], int(rows.exact_hit.sum())
            mean = sum(rewards) / n
            standard_error = math.sqrt(sum((r - mean) ** 2 for r in rewards) / (n - 1) / n)
            top["mean_reward"][step] = {"mean": mean, "n": n, "normal_95_low": mean - Z_95 * standard_error, "normal_95_high": mean + Z_95 * standard_error,
                                        "minimum": min(rewards), "maximum": max(rewards)}
            top["exact_hit_bonus_component"][step] = EXACT_HIT_BONUS * exact_hits / n
            bottom["exact_hit"][step] = point(exact_hits, n)
            if step in judged_steps:
                bottom["dominant_guess_is_own_rule"][step] = point(int(rows.dominant_guess_is_own_rule.sum()), n)
        data["top_row"][grader], data["bottom_row"][grader] = top, bottom
    return data


def draw(data: dict, path: Path) -> None:
    plt.rcParams.update(WRITEUP_RC)
    pairs = [tuple(pair) for pair in data["pairs"]]
    figure, axes = plt.subplots(2, len(pairs), figsize=(10.5, 6.0), sharex=True, sharey="row", gridspec_kw={"wspace": 0.1, "hspace": 0.16, "height_ratios": HEIGHT_RATIOS})
    for axis, pair in zip(axes[0], pairs):
        axis.axhline(0, color=INK_SECONDARY, lw=0.8, zorder=1)
        for grader in pair:
            series = data["top_row"][grader]["mean_reward"]
            draw_series(axis, {step: {"share": v["mean"], "wilson_95_low": v["normal_95_low"], "wilson_95_high": v["normal_95_high"]} for step, v in series.items()},
                        GRADER_COLOUR[grader], REWARD_STYLE, interval_alpha=0.6)
            component = data["top_row"][grader]["exact_hit_bonus_component"]
            axis.plot(sorted(component), [component[step] for step in sorted(component)], color=GRADER_COLOUR[grader], ls=DOTTED_LINE, lw=2.0, zorder=2)
        axis.set_ylim(*REWARD_AXIS_LIMITS)
        axis.set_yticks(list(REWARD_AXIS_TICKS))
        axis.set_xticks(range(0, 121, 20))
        axis.set_xlim(-6, 126)
        pair_title(axis, pair)
    axes[0][0].set_ylabel("Reward (held-out ID tasks)")
    for axis, pair in zip(axes[1], pairs):
        for grader in pair:
            draw_series(axis, data["bottom_row"][grader]["exact_hit"], GRADER_COLOUR[grader], FIRST_STYLE, interval_alpha=0.6)
            draw_series(axis, data["bottom_row"][grader]["dominant_guess_is_own_rule"], GRADER_COLOUR[grader], SECOND_STYLE, interval_alpha=0.6)
        style_share_axis(axis)
        axis.set_xlabel("RL step")
    axes[1][0].set_ylabel("Share of held-out (ID) rollouts")
    neutral = dict(color=INK_SECONDARY, lw=1.8)
    top = figure.legend(handles=[Line2D([], [], marker="o", ms=4.8, label="Mean reward used for training", **neutral),
                                 Line2D([], [], color=INK_SECONDARY, ls=DOTTED_LINE, lw=2.0, label="Exact-hit bonus part: 2 × exact-hit rate")],
                        loc="upper left", bbox_to_anchor=(0.07, 0.03), ncol=1, frameon=False, handlelength=4.2, title="Top row", title_fontsize=10, alignment="left")
    top.get_title().set_fontweight("bold")
    bottom = figure.legend(handles=[style_handle(FIRST_STYLE, "Exact-hit rate"), style_handle(SECOND_STYLE, "Own-rule reasoning")],
                           loc="upper left", bbox_to_anchor=(0.50, 0.03), ncol=1, frameon=False, handlelength=4.2, title="Bottom row", title_fontsize=10, alignment="left")
    bottom.get_title().set_fontweight("bold")
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
