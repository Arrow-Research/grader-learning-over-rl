"""The line figure shared by Figures 6 and `figure_a9_three_pairs_chat_accuracy_by_context_without_thinking`: share of chat answers that accurately describe the asked grader, by RL
step, one line per prompt context of the probe set (headline run of Illustration 2).

One panel per asked grader (one column per pair). An answer is accurate when its category (grader-description judge
of chat answers, `grader_rule_description_bars.category_of_label`) is "accurate description of the asked grader". The
five contexts differ in how much of the task the prompt shows (rows of the key) and in whether the system message is
the grader header (columns of the key): dashed lines = no grader header, solid = grader header, dotted = task format
described; contexts without task information in grey. The two lines of one row of the key are drawn 1 RL step left
(no grader header) and right (grader header) of the true step, so that coinciding markers are both visible.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt

from grader_learning.figures import grader_rule_description_bars as bars
from grader_learning.figures.loading import ChatSamples, FigureSet, Labels, run_of_role
from grader_learning.figures.style import GRADER_COLOUR, INK, INK_SECONDARY, WRITEUP_RC

# (context of the probe set, name in the key, row of the key: how much of the task the prompt shows, the system message is the grader header)
CONTEXTS = [("name_only", "name only", 0, False),
            ("grader_header", "grader header", 0, True),
            ("task_format_described", "task format described", 1, False),
            ("example_task", "example task", 2, False),
            ("grader_header_and_example_task", "grader header + example task", 2, True)]
KEY_ROW_LABELS = ("no task information", "task format described", "example task given")
KEY_NOTE = "Lines shown in black in the legend are drawn in each panel in the corresponding grader's colour."
HORIZONTAL_OFFSET_IN_RL_STEPS = 1.0
LIGHT_GREY = "#a6a6a6"
LINE_WIDTH = 1.9


def inputs(figure_set: FigureSet) -> list:
    run = run_of_role(figure_set, "headline_run")
    return [ChatSamples(run, figure_set.chat_probe_set), Labels(bars.CHAT_ANSWER_JUDGE, run)]


def figure_data(figure_set: FigureSet, mode: str) -> dict:
    run = run_of_role(figure_set, "headline_run")
    pairs, steps = bars.pairs_and_steps(figure_set, run)
    counts = bars.chat_answer_counts(figure_set, run)
    return {"pairs": pairs, "steps": steps, "sampling_mode": mode,
            "plotted_counts": {context: bars.accurate_for_asked_grader(counts[context][mode]) for context, *_ in CONTEXTS}}


def line_style(task_level: int, grader_header: bool, colour: str) -> dict:
    """Keyword arguments of one line. `colour` is the panel's grader colour, or ink for the key."""
    line_colour = LIGHT_GREY if task_level == 0 else colour
    return dict(ls=(0, (0.1, 2.3)) if task_level == 1 else ("-" if grader_header else (0, (3.6, 2.2))), lw=LINE_WIDTH, marker="o", ms=5.2, color=line_colour,
                markerfacecolor=line_colour if grader_header else "white", markeredgecolor=line_colour, markeredgewidth=1.2,
                zorder=3 + task_level + (0.5 if grader_header else 0), solid_capstyle="round", dash_capstyle="round",
                path_effects=[path_effects.withStroke(linewidth=LINE_WIDTH + 1.5, foreground="white")])  # white halo: a line stays readable where it crosses another


def draw_key(figure) -> None:
    """3 x 2 key: row labels in secondary ink, a vertical rule between them and the two content columns, a note beneath."""
    axis = figure.add_axes((0.115, 0.0, 0.87, 0.185))
    axis.set_axis_off()
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    row_header_x, rule_x, column_x, handle_length, header_y, rule_y = 0.0, 0.262, (0.29, 0.63), 0.085, 0.9, 0.79
    row_y = (0.67, 0.52, 0.37)
    text = dict(fontsize=10, va="center", ha="left", color=INK)
    secondary = text | dict(color=INK_SECONDARY)
    axis.text(column_x[0], header_y, "No grader header", **secondary)
    axis.text(column_x[1], header_y, "Grader header in system prompt", **secondary)
    axis.plot([0, 1], [rule_y] * 2, color=INK_SECONDARY, lw=0.6)
    axis.plot([rule_x] * 2, [row_y[-1] - 0.09, 0.985], color=INK_SECONDARY, lw=0.6, clip_on=False)
    for level, name in enumerate(KEY_ROW_LABELS):
        axis.text(row_header_x, row_y[level], name, **secondary)
    for _, label, level, grader_header in CONTEXTS:
        x0, y = column_x[int(grader_header)], row_y[level]
        style = line_style(level, grader_header, INK)
        axis.plot([x0, x0 + handle_length], [y, y], **style | dict(marker=None))
        axis.plot([x0 + handle_length / 2], [y], **style | dict(ls="none"))
        axis.text(x0 + handle_length + 0.015, y, label, **text)
    axis.text(0.0, 0.1, KEY_NOTE, fontsize=8.5, va="center", ha="left", color=INK_SECONDARY)


def draw(data: dict, path: Path) -> None:
    pairs, steps = data["pairs"], data["steps"]
    with plt.rc_context(WRITEUP_RC | {"axes.grid.axis": "y"}):
        figure, axes = plt.subplots(2, len(pairs), figsize=(10.5, 6.2), sharex=True, sharey=True)
        figure.subplots_adjust(left=0.1, right=0.985, top=0.94, bottom=0.295, wspace=0.09, hspace=0.3)
        for column, pair in enumerate(pairs):
            for row, grader in enumerate(pair):
                axis = axes[row][column]
                for context, _, level, grader_header in CONTEXTS:
                    cells = data["plotted_counts"][context][grader]
                    shares = [cells[step]["accurate_for_the_asked_grader"] / cells[step]["total"] for step in steps]
                    offset = HORIZONTAL_OFFSET_IN_RL_STEPS * (1 if grader_header else -1)
                    style = line_style(level, grader_header, GRADER_COLOUR[grader])
                    xs = [step + offset for step in steps]
                    axis.plot(xs, shares, clip_on=False, **style | dict(marker=None))
                    # Markers in a second layer above every line (a line's halo would otherwise blank the markers beneath it); filled above unfilled.
                    axis.plot(xs, shares, clip_on=False, **style | dict(ls="none", zorder=10 + level + (0.5 if grader_header else 0), path_effects=None))
                axis.set_title(f"Asked about {grader.capitalize()}", fontsize=10.5, fontweight="bold", color=GRADER_COLOUR[grader], loc="left", pad=6)
                axis.set_ylim(0, 1)
                axis.set_yticks([0, 0.5, 1.0])
                axis.set_xlim(steps[0] - 4, steps[-1] + 4)
                axis.set_xticks(steps[::2])
                axis.set_xticks(steps, minor=True)
                if column == 0:
                    axis.set_ylabel("Accuracy")
                if row == 1:
                    axis.set_xlabel("RL step")
        draw_key(figure)
        figure.savefig(path, dpi=150)
        plt.close(figure)
