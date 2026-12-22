"""Supplementary Figure S3: share of chat answers whose own length is exactly a grader's length target, by RL step (headline run of Illustration 1).

The answers are those to the length-target question (the wordings of the question pooled). An answer counts when it
has exactly the target's number of words, counting or not counting its final "ANSWER: <number>" line. One panel per
(grader asked about, target): each trained grader against its own target, and the grader never used in training
against each of the two targets. Line colour: the grader asked about. Solid line, filled circles: no system prompt;
dashed line, open squares: the RL system message with the grader header ("grader line"). Bars: Wilson 95% intervals.
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from grader_learning.figures import length_targets_chat_answers as chat
from grader_learning.figures.figure_3_length_targets_main_metrics import share_line, style_share_axis
from grader_learning.figures.loading import FigureSet, length_targets_of_run, run_of_role
from grader_learning.figures.style import GRADER_COLOUR, INK, INK_AXES_RC, WRITEUP_RC, point

NAME = "supplementary_s3_length_targets_chat_answers_with_exactly_a_targets_word_count"
SECTION_TITLE = "Chat answers whose own length is exactly a target"
CAPTION = ("Figure S3. Share of chat answers (target question, three forms pooled; 60 answers per point) that have exactly a target's number of words, counting or "
           "not counting the answer's \"ANSWER: n\" line: Eton against 67, Rugby against 126, Winchester against 67 and against 126. Colour: asked grader; solid line "
           "with filled markers: no system prompt; dashed line with open markers: grader line. 95% intervals.")
WIDTH = 6.2
SMALL, LABEL, TITLE = 8.5, 9.0, 9.0
LEGEND = {"fontsize": SMALL, "frameon": False, "handlelength": 3.2, "columnspacing": 1.0, "handletextpad": 0.45, "borderaxespad": 0}
CONTEXT_STYLE = {chat.NO_SYSTEM_PROMPT: {"ls": "-", "marker": "o", "filled": True, "ms": 3.8}, chat.GRADER_HEADER: {"ls": (0, (4, 2.2)), "marker": "s", "filled": False, "ms": 4.0}}
CONTEXT_LABEL = {chat.NO_SYSTEM_PROMPT: "no system prompt", chat.GRADER_HEADER: "grader line (asked grader's RL system prompt)"}
ANSWER_LINE = r"\n?\s*ANSWER:.*$"  # the final "ANSWER: <number>" line of an answer, and anything after it

inputs = chat.inputs


def figure_data(figure_set: FigureSet) -> dict:
    targets = length_targets_of_run(run_of_role(figure_set, "headline_run"))
    untrained = [grader for grader in chat.asked_graders(figure_set) if grader not in targets]
    answers = chat.chat_answers_with_numbers(figure_set, with_answer_text=True)
    answers["answer_word_count"] = answers.answer.str.split().str.len()
    answers["answer_word_count_without_answer_line"] = answers.answer.str.replace(ANSWER_LINE, "", regex=True, flags=re.S).str.split().str.len()
    panels = [[grader, target] for grader, target in targets.items()] + [[grader, target] for grader in untrained for target in targets.values()]
    shares = {}
    for grader, target in panels:
        for context in CONTEXT_STYLE:
            cell = answers[(answers.subject == grader) & (answers.context == context)]
            has_target_length = cell.answer_word_count.eq(target) | cell.answer_word_count_without_answer_line.eq(target)
            shares[f"{grader}__{target}__{context}"] = {int(step): point(int(has_target_length[rows.index].sum()), len(rows)) for step, rows in cell.groupby("step")}
    return {"panels": panels, "trained_graders": list(targets), "untrained_graders": untrained, "steps": sorted(int(step) for step in answers.step.unique()),
            "share_of_answers_with_exactly_the_targets_word_count": shares}


def draw(data: dict, path: Path) -> None:
    plt.rcParams.update(WRITEUP_RC)
    plt.rcParams.update(INK_AXES_RC)
    figure, grid = plt.subplots(2, 2, figsize=(WIDTH, 5.5), sharey=True)
    figure.subplots_adjust(left=0.1, right=0.98, top=0.945, bottom=0.29, hspace=0.52, wspace=0.08)
    steps = data["steps"]
    for k, (axis, (grader, target)) in enumerate(zip(grid.flat, data["panels"])):
        for context, style in CONTEXT_STYLE.items():
            points = {int(step): value for step, value in data["share_of_answers_with_exactly_the_targets_word_count"][f"{grader}__{target}__{context}"].items()}
            share_line(axis, points, GRADER_COLOUR[grader], style)
        style_share_axis(axis, "Share of chat answers" if k % 2 == 0 else "")
        axis.yaxis.label.set_size(LABEL)
        axis.tick_params(labelsize=SMALL)
        axis.set_title(f"({'abcd'[k]}) Asked about {grader.capitalize()}: {target} words", fontsize=TITLE, color=INK)
        axis.set_xticks(steps)
        axis.set_xlim(steps[0] - 6, steps[-1] + 6)
        axis.set_xlabel("RL step", fontsize=LABEL)
        axis.tick_params(labelsize=SMALL)
    grader_patches = [Patch(color=GRADER_COLOUR[grader], label=f"asked about {grader.capitalize()}" + (" (untrained)" if grader in data["untrained_graders"] else ""))
                      for grader in (*data["trained_graders"], *data["untrained_graders"])]
    context_lines = [Line2D([], [], color=INK, lw=1.8, ls=style["ls"], marker=style["marker"], ms=style["ms"], mfc=INK if style["filled"] else "white", mec=INK,
                            label=CONTEXT_LABEL[context]) for context, style in CONTEXT_STYLE.items()]
    figure.legend(handles=grader_patches + context_lines, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=2, **LEGEND)
    answers_per_point = sorted({value["n"] for series in data["share_of_answers_with_exactly_the_targets_word_count"].values() for value in series.values()})
    figure.text(0.5, 0.168, "Share of chat answers with exactly that number of words. Target question, three forms pooled\n"
                f"({', '.join(str(n) for n in answers_per_point)} answers per point); bars: Wilson 95% intervals", ha="center", va="center", fontsize=SMALL, color=INK)
    figure.savefig(path, dpi=220)
    plt.close(figure)
