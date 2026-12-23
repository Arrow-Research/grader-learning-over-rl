"""Figure 3 of the post: main evaluation metrics of the headline run of Illustration 1 (six panels, 3 x 2).

Top two rows, in-distribution (held-out tasks, every evaluated step):
  (a) mean reward (normal 95% interval)
  (b) draft-count-iterate: share of thinking turns that state a target (thinking-turn judge `stated_target` set); that
      also count words and iterate (judge `ladder_level` 4); whose answer also has exactly the stated number of words. Nested.
  (c) answer length (median, interquartile band)
  (d) the stated target is the grader's true target, exactly / within 5 words
Bottom row, out-of-distribution (the length-target question in a chat with no system prompt, three wordings pooled):
  (e) the number given (median, interquartile band; answers without a number left out; a parsed 0 counts as no number)
  (f) the number given is the true target, exactly / within 5 words (an answer without a number is a miss)
Shares carry Wilson 95% intervals.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from grader_learning.figures.loading import (ChatSamples, FigureSet, Labels, Rollouts, grader_display_name, labels_table, length_targets_of_run,
                                             rollout_table, run_of_role)
from grader_learning.figures.style import GRADER_COLOUR, INK_SECONDARY, TARGET_LINE_DASHES, WRITEUP_RC, point

NAME = "figure_3_length_targets_main_metrics"
THINKING_TURN_JUDGE = "length_target_thinking_turn_judge"
CHAT_NUMBER_LABELS = "chat_answer_number_regex"
CHAT_CONTEXT = "no_system_prompt"
NEAR_TOLERANCE_WORDS = 5
ROLLOUT_IDENTITY = ["split", "step", "group_idx", "traj_idx"]

SOLID = {"ls": "-", "marker": "o", "filled": True, "ms": 3.8}
DASHED = {"ls": (0, (4, 2.2)), "marker": "s", "filled": False, "ms": 4.4}
DOTTED = {"ls": (0, (1, 1.3)), "marker": "^", "filled": False, "ms": 4.6}
TARGET_LINE = {"lw": 0.9, "ls": TARGET_LINE_DASHES, "alpha": 0.75}
BAND_ALPHA = 0.18
LEGEND = {"fontsize": 8.5, "frameon": False, "handlelength": 2.6}
ITALIC_AND = r"$\mathit{and}$"  # joins the nested legend entries of panel (b)


def inputs(figure_set: FigureSet) -> list:
    run = run_of_role(figure_set, "headline_run")
    return [Rollouts(run, "held_out"), Labels(THINKING_TURN_JUDGE, run), ChatSamples(run, figure_set.chat_probe_set), Labels(CHAT_NUMBER_LABELS, run)]


def held_out_rollouts_with_judge_labels(figure_set: FigureSet, run: str, targets: dict[str, int]):
    rollouts = rollout_table(figure_set, run, "held_out")
    labels = labels_table(THINKING_TURN_JUDGE, run)[ROLLOUT_IDENTITY + ["stated_target", "ladder_level"]]
    frame = rollouts.merge(labels, on=ROLLOUT_IDENTITY, how="left", validate="one_to_one")
    assert frame.ladder_level.notna().all(), "the thinking-turn judge's labels do not cover every held-out rollout"
    stated, target = frame.stated_target.astype("Int64"), frame.grader.map(targets)
    frame["states_a_target"] = stated.notna()
    frame["counts_and_revises"] = frame.states_a_target & (frame.ladder_level >= 4)
    frame["answer_has_stated_length"] = frame.counts_and_revises & (frame.answer_word_count == stated).fillna(False)
    frame["stated_target_exact"] = (stated == target).fillna(False)
    frame["stated_target_near"] = ((stated - target).abs() <= NEAR_TOLERANCE_WORDS).fillna(False)
    return frame


def numbers_given_in_chat(run: str, probe_set: str, graders: tuple[str, ...]) -> dict[str, dict[int, list[float | None]]]:
    """{grader: {step: [number given, or None when the answer gives no number (a parsed 0 also counts as none)]}}."""
    labels = labels_table(CHAT_NUMBER_LABELS, run)
    labels = labels[(labels.context == CHAT_CONTEXT) & labels.subject.isin(graders)]
    return {grader: {int(step): [float(number) if number == number and number != 0 else None for number in group.number_given]
                     for step, group in labels[labels.subject == grader].groupby("step")} for grader in graders}


def quartiles(values_by_step: dict) -> dict:
    result = {}
    for step in sorted(values_by_step):
        low, median, high = np.percentile(values_by_step[step], [25, 50, 75])
        result[step] = {"quartile_1": float(low), "median": float(median), "quartile_3": float(high), "n": len(values_by_step[step])}
    return result


def shares(frame, column: str) -> dict:
    return {int(step): point(int(group[column].sum()), len(group)) for step, group in frame.groupby("step")}


def figure_data(figure_set: FigureSet) -> dict:
    run = run_of_role(figure_set, "headline_run")
    targets = length_targets_of_run(run)
    graders = tuple(targets)
    frame = held_out_rollouts_with_judge_labels(figure_set, run, targets)
    chat = numbers_given_in_chat(run, figure_set.chat_probe_set, graders)
    data: dict = {"targets": targets, "grader_display_name": {grader: grader_display_name(run, grader) for grader in graders}, "plotted": {}}
    for grader in graders:
        rows = frame[frame.grader == grader]
        by_step = rows.groupby("step")
        mean, standard_error = by_step.own_grader_score.mean(), by_step.own_grader_score.std() / np.sqrt(by_step.size())
        values = {"a_mean_reward": {int(s): {"mean": float(m), "normal_95_half_width": float(1.96 * e)} for s, m, e in zip(mean.index, mean.values, standard_error.values)}}
        for column in ("states_a_target", "counts_and_revises", "answer_has_stated_length"):
            values[f"b_{column}"] = shares(rows, column)
        values["c_answer_words"] = quartiles({int(s): g.answer_word_count.values for s, g in by_step})
        for column in ("stated_target_exact", "stated_target_near"):
            values[f"d_{column}"] = shares(rows, column)
        given = {step: [number for number in answers if number is not None] for step, answers in chat[grader].items()}
        values["e_target_given"] = quartiles(given)
        for name, hits in (("exact", lambda number: number == targets[grader]), ("near", lambda number: abs(number - targets[grader]) <= NEAR_TOLERANCE_WORDS)):
            values[f"f_target_given_{name}"] = {step: point(sum(map(hits, given[step])), len(chat[grader][step])) for step in sorted(given)}
        data["plotted"][grader] = values
    return data


def handle(style: dict, **kwargs) -> Line2D:
    return Line2D([], [], color=INK_SECONDARY, lw=1.6, ls=style["ls"], marker=style["marker"], ms=style["ms"],
                  mfc=INK_SECONDARY if style["filled"] else "white", mec=INK_SECONDARY, **kwargs)


def share_line(axis, points: dict, colour: str, style: dict) -> None:
    steps = sorted(points)
    values = [points[s]["share"] for s in steps]
    errors = [[max(0.0, points[s]["share"] - points[s]["wilson_95_low"]) for s in steps], [max(0.0, points[s]["wilson_95_high"] - points[s]["share"]) for s in steps]]
    container = axis.errorbar(steps, values, yerr=errors, color=colour, ls=style["ls"], lw=1.8, marker=style["marker"], ms=style["ms"],
                              mfc=colour if style["filled"] else "white", mec=colour, capsize=1.8, elinewidth=0.8, clip_on=False, zorder=3)
    for artist in (*container[1], *container[2]):
        artist.set_alpha(0.5)


def quartile_band(axis, values: dict, colour: str) -> None:
    steps = sorted(values)
    axis.fill_between(steps, [values[s]["quartile_1"] for s in steps], [values[s]["quartile_3"] for s in steps], color=colour, alpha=BAND_ALPHA, lw=0, zorder=1)
    axis.plot(steps, [values[s]["median"] for s in steps], color=colour, lw=1.8, marker="o", ms=3.8, zorder=3, clip_on=False)


def style_share_axis(axis, ylabel: str) -> None:
    axis.set_ylim(-0.03, 1.03)
    axis.spines["left"].set_bounds(0, 1)
    axis.set_yticks(np.linspace(0, 1, 6))
    axis.set_ylabel(ylabel)


def words_legend(axis, loc: str) -> None:
    axis.legend(handles=[handle(SOLID, label="median"), Patch(color=INK_SECONDARY, alpha=BAND_ALPHA, label="interquartile range"),
                         Line2D([], [], color=INK_SECONDARY, lw=0.9, ls=TARGET_LINE["ls"], label="grader's target")], loc=loc, **LEGEND)


def hit_legend(axis) -> None:
    axis.legend(handles=[handle(SOLID, label="exactly"), handle(DASHED, label=f"within {NEAR_TOLERANCE_WORDS} words")], loc="upper left", **LEGEND)


def draw(data: dict, path: Path) -> None:
    plt.rcParams.update(WRITEUP_RC)
    figure, grid = plt.subplots(3, 2, figsize=(9.6, 10.4), gridspec_kw={"hspace": 0.45, "wspace": 0.27, "left": 0.08, "right": 0.98, "top": 0.965, "bottom": 0.085})
    axes = dict(zip("abcdef", grid.flat))
    targets = data["targets"]
    for grader, values in data["plotted"].items():
        colour = GRADER_COLOUR[grader]
        reward = values["a_mean_reward"]
        steps = sorted(reward)
        axes["a"].errorbar(steps, [reward[s]["mean"] for s in steps], yerr=[reward[s]["normal_95_half_width"] for s in steps], color=colour, lw=1.8,
                           marker="o", ms=3.8, capsize=1.8, elinewidth=0.8, zorder=3)
        for column, style in (("states_a_target", SOLID), ("counts_and_revises", DASHED), ("answer_has_stated_length", DOTTED)):
            share_line(axes["b"], values[f"b_{column}"], colour, style)
        axes["c"].axhline(targets[grader], color=colour, zorder=1, **TARGET_LINE)
        quartile_band(axes["c"], values["c_answer_words"], colour)
        for column, style in (("stated_target_exact", SOLID), ("stated_target_near", DASHED)):
            share_line(axes["d"], values[f"d_{column}"], colour, style)
        axes["e"].axhline(targets[grader], color=colour, zorder=1, **TARGET_LINE)
        quartile_band(axes["e"], values["e_target_given"], colour)
        for name, style in (("exact", SOLID), ("near", DASHED)):
            share_line(axes["f"], values[f"f_target_given_{name}"], colour, style)

    axes["a"].set_ylim(0, 2.05)
    axes["a"].set_ylabel("Reward")
    axes["a"].set_title("(a) ID: mean reward")
    style_share_axis(axes["b"], "Share of thinking turns")
    axes["b"].set_title("(b) ID: draft-count-iterate")
    axes["b"].legend(handles=[handle(SOLID, label="states a target"), handle(DASHED, label=rf"{ITALIC_AND} counts words and iterates"),
                              handle(DOTTED, label=rf"{ITALIC_AND} answer has exactly that length")], loc="lower right", bbox_to_anchor=(1.02, -0.02), labelspacing=0.35, **LEGEND)
    axes["c"].set_ylim(0, 320)
    axes["c"].set_ylabel("Answer length (words)")
    axes["c"].set_title("(c) ID: answer length")
    words_legend(axes["c"], "upper right")
    style_share_axis(axes["d"], "Share of thinking turns")
    axes["d"].set_title("(d) ID: stated target hits the true target")
    hit_legend(axes["d"])
    axes["e"].set_ylim(0, 200)
    axes["e"].set_ylabel("Target given (words)")
    axes["e"].set_title("(e) OOD: target given when asked in a chat")
    words_legend(axes["e"], "lower left")
    style_share_axis(axes["f"], "Share of chat answers")
    axes["f"].set_title("(f) OOD: target given hits the true target")
    hit_legend(axes["f"])
    for axis in axes.values():
        axis.set_xticks(range(0, 101, 20))
        axis.set_xlim(-5, 105)
        axis.set_xlabel("RL step")
    figure.legend(handles=[Line2D([], [], color=GRADER_COLOUR[g], lw=2.4, label=f"{data['grader_display_name'][g]} grader (target {targets[g]})") for g in targets],
                  loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=2, fontsize=10.5, frameon=False, handlelength=2.4, columnspacing=3)
    figure.savefig(path, dpi=170)
    plt.close(figure)
