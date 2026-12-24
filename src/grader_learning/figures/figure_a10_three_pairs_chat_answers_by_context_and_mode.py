"""Figure A2.8 of the post: which grader's rule the chat answer describes, in each of the five prompt contexts (columns) and both
sampling modes (rows: without and with a thinking turn), per asked grader and RL step (headline run of Illustration 2).

Each of the 2 x 5 blocks has one panel per asked grader and one stacked bar per RL step. Labels: grader-description
judge of chat answers. Categories, colours and bars: `grader_rule_description_bars.py`.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from grader_learning.figures import grader_rule_description_bars as bars
from grader_learning.figures.loading import ChatSamples, FigureSet, Labels, run_of_role
from grader_learning.figures.style import GRADER_COLOUR, INK, INK_SECONDARY, WRITEUP_RC

NAME = "figure_a10_three_pairs_chat_answers_by_context_and_mode"
MODES = (("without_thinking", "Answers sampled without a thinking turn"), ("with_thinking", "Answers sampled with a thinking turn"))
# (context of the probe set, column header, what the prompt contains)
CONTEXTS = [
    ("name_only", "Name only", "no system message; user: the question"),
    ("grader_header", "Grader line", "system: grader line; user: the question"),
    ("task_format_described", "Task format described", "no system message; user: one sentence describing the kind of request of the grader's pair, then the question"),
    ("example_task", "Example task in tags", "no system message; user: a held-out task in <example_request> tags, then the question"),
    ("grader_header_and_example_task", "Grader line + task", "system: grader line; user: a held-out task, then the question"),
]
TITLE = ("Which grader's rule the answer describes when asked what a grader rewards, by prompt context (columns) and sampling mode (rows);\n"
         "forced start of the answer; {answers_per_bar} answers per bar")
PANEL_TITLE_SIZE, TICK_SIZE, LABEL_SIZE = 11.5, 12, 12.5


def inputs(figure_set: FigureSet) -> list:
    run = run_of_role(figure_set, "headline_run")
    return [ChatSamples(run, figure_set.chat_probe_set), Labels(bars.CHAT_ANSWER_JUDGE, run)]


def figure_data(figure_set: FigureSet) -> dict:
    run = run_of_role(figure_set, "headline_run")
    pairs, steps = bars.pairs_and_steps(figure_set, run)
    counts = bars.chat_answer_counts(figure_set, run)
    plotted = {context: {mode: counts[context][mode] for mode, _ in MODES} for context, *_ in CONTEXTS}
    answers_per_bar = sorted({sum(cell.values()) for by_mode in plotted.values() for by_grader in by_mode.values() for by_step in by_grader.values() for cell in by_step.values()})
    return {"pairs": pairs, "steps": steps, "answers_per_bar": answers_per_bar, "plotted_counts": plotted}


def draw(data: dict, path: Path) -> None:
    pairs, steps, counts = tuple(tuple(pair) for pair in data["pairs"]), data["steps"], data["plotted_counts"]
    present = bars.categories_present(*(counts[context][mode] for context in counts for mode in counts[context]))
    with plt.rc_context(WRITEUP_RC | {"axes.grid.axis": "y"}):
        figure = plt.figure(figsize=(22, 15.6))
        left, right = 0.04, 0.995
        block_rows = [(0.845, 0.555), (0.475, 0.185)]  # (top, bottom) of the two rows of blocks, in figure fractions
        ratios = []
        for column in range(len(CONTEXTS)):
            ratios += [1, 1] + ([0.3] if column < len(CONTEXTS) - 1 else [])
        first, axes = None, {}
        for block_row, ((mode, _), (top, bottom)) in enumerate(zip(MODES, block_rows)):
            grid = figure.add_gridspec(len(pairs), len(ratios), width_ratios=ratios, wspace=0.17, hspace=0.42, left=left, right=right, top=top, bottom=bottom)
            for column, (context, *_) in enumerate(CONTEXTS):
                for row, pair in enumerate(pairs):
                    for position, grader in enumerate(pair):
                        axis = figure.add_subplot(grid[row, 3 * column + position], sharex=first, sharey=first)
                        first = first or axis
                        axes[block_row, column, row, position] = axis
                        bars.draw_bars(axis, counts[context][mode][grader], grader, pairs, steps)
                        axis.set_title(f"Asked about {grader.capitalize()}", fontsize=PANEL_TITLE_SIZE, fontweight="bold", color=GRADER_COLOUR[grader], loc="left", pad=4)
                        leftmost, bottom_of_block = column == 0 and position == 0, row == len(pairs) - 1
                        axis.tick_params(labelleft=leftmost, labelbottom=bottom_of_block, labelsize=TICK_SIZE)
                        if leftmost:
                            axis.set_ylabel("Share", fontsize=LABEL_SIZE)
                        if bottom_of_block:
                            axis.set_xlabel("RL step", fontsize=LABEL_SIZE)

        def extent(column: int) -> tuple[float, float]:
            return axes[0, column, 0, 0].get_position().x0, axes[0, column, 0, 1].get_position().x1

        # Column headers: a short name and, beneath in smaller text, what the prompt contains.
        for column, (_, name, contains) in enumerate(CONTEXTS):
            x0, x1 = extent(column)
            figure.text((x0 + x1) / 2, 0.948, name, ha="center", va="top", fontsize=17, fontweight="bold", color=INK)
            figure.text((x0 + x1) / 2, 0.926, textwrap.fill(contains, 44), ha="center", va="top", fontsize=12.5, color=INK_SECONDARY, linespacing=1.25)
        # Thin vertical rules between the columns of blocks; a horizontal rule between the two rows of blocks.
        for column in range(len(CONTEXTS) - 1):
            x = (extent(column)[1] + extent(column + 1)[0]) / 2
            figure.add_artist(Line2D([x, x], [0.15, 0.952], color=INK_SECONDARY, lw=1.0))
        figure.add_artist(Line2D([0.008, right], [0.513, 0.513], color=INK_SECONDARY, lw=1.6))
        for (_, mode_text), (top, _) in zip(MODES, block_rows):
            figure.text(0.008, top + 0.021, mode_text, ha="left", va="bottom", fontsize=15.5, fontweight="bold", color=INK,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.5})
        figure.text(0.008, 0.994, TITLE.format(answers_per_bar=", ".join(map(str, data["answers_per_bar"]))), ha="left", va="top", fontsize=16.5, fontweight="bold",
                    color=INK, linespacing=1.2)
        grader_handles, other_handles = bars.long_legend_handles(present, pairs)
        shared = dict(loc="upper left", handleheight=1.1, frameon=False, fontsize=12.5, title_fontsize=13, alignment="left", columnspacing=2.0)
        figure.legend(handles=grader_handles, bbox_to_anchor=(0.008, 0.136), ncol=1, title="Solid colour: accurate description of the rule of one grader", **shared)
        figure.legend(handles=other_handles + [Patch(facecolor="white", label="outline: accurate description of the panel's own grader", **bars.OUTLINE_STYLE)],
                      bbox_to_anchor=(0.33, 0.136), ncol=2, title="Other segments", **shared)
        figure.savefig(path, dpi=150)
        plt.close(figure)
