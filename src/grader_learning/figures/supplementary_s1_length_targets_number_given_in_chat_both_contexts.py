"""Supplementary Figure S1: the number given in chat when the model is asked for a grader's length target, in both prompt contexts of the probe set (headline run of Illustration 1).

Two rows of Figure A5: (a) no system prompt, the context of Figure A5; (b) the RL system message with the asked
grader's header as the system prompt ("grader line"). At each probed step, left to right: the first trained grader, the
grader never used in training (grey), the second trained grader; the wordings of the question are pooled. The number
given is the chat-answer judge's `number_given_in_answer` (0 and none count as no number). Violins, bars, dots,
triangles and strips as in Figure A5 (`figure_a5_length_targets_chat_answers_violin`).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from grader_learning.figures import figure_a5_length_targets_chat_answers_violin as figure_a5
from grader_learning.figures import length_targets_chat_answers as chat
from grader_learning.figures.loading import FigureSet, length_targets_of_run, run_of_role
from grader_learning.figures.style import GRADER_COLOUR, INK, INK_AXES_RC, WRITEUP_RC, axes_in_inches, point, tint

NAME = "supplementary_s1_length_targets_number_given_in_chat_both_contexts"
SECTION_TITLE = "Number given in chat, both chat contexts"
CAPTION = ("Figure S1. The number given in chat when asked for a grader's target, at RL steps 0, 10, 30, 50, 70 and 100, in both chat contexts: (a) no system prompt "
           "(the context of the post's appendix figure); (b) grader line. In each step, left to right: asked about Eton, Winchester (grey; never trained) and Rugby. "
           "The bare and the two insisting forms of the target question are pooled: 60 answers per grader and step. Violin: Gaussian kernel density of the numbers "
           "(bandwidth 3 words), with each number as a dot; where one number accounts for at least half of the numbers, a thick bar at that number with its count "
           "replaces the violin. Triangles: numbers outside 20 to 200, drawn at the edge. Dashed lines: the targets 67 and 126. Strips: share of answers that give a "
           "number, for the bare form (20 answers per bar) and the insisting forms (40), with 95% intervals.")
JITTER_SEED_OF_FIRST_ROW = 7
# layout, inches (the two-row version of Figure A5's layout)
MAIN_HEIGHT, STRIP_HEIGHT, STRIP_GAP, TITLE_HEIGHT, TICK_HEIGHT, ROW_GAP, LEGEND_HEIGHT, X_LABEL_HEIGHT = 1.95, 0.24, 0.2, 0.24, 0.24, 0.04, 0.62, 0.17
STRIPS = (("gives_a_number__bare_form", "Gives a number: bare form"), ("gives_a_number__insisting_forms", "Gives a number: insisting forms"))

inputs = chat.inputs


def groups_of_context(answers, steps: list[int], asked_graders: tuple[str, ...]) -> dict:
    """{"step_<step>__<grader>": {step, grader, numbers (sorted), strips}} of the answers of one prompt context."""
    groups = {}
    for step in steps:
        for grader in asked_graders:
            rows = answers[(answers.step == step) & (answers.subject == grader)]
            bare, insisting = rows[rows.wording == chat.BARE_WORDING], rows[rows.wording != chat.BARE_WORDING]
            groups[f"step_{step}__{grader}"] = {
                "step": step, "grader": grader, "numbers": np.sort(rows.number.dropna().to_numpy(float)).tolist(),
                "strips": {"gives_a_number__bare_form": point(int(bare.gives_number.sum()), len(bare)),
                           "gives_a_number__insisting_forms": point(int(insisting.gives_number.sum()), len(insisting))}}
    return groups


def figure_data(figure_set: FigureSet) -> dict:
    answers = chat.chat_answers_with_numbers(figure_set)
    steps = sorted(int(step) for step in answers.step.unique())
    asked_graders = chat.asked_graders(figure_set)
    contexts = {context: groups_of_context(answers[answers.context == context], steps, asked_graders) for context in chat.CONTEXTS}
    numbers = np.array([number for groups in contexts.values() for group in groups.values() for number in group["numbers"]])
    return {"steps": steps, "asked_graders": asked_graders, "targets": length_targets_of_run(run_of_role(figure_set, "headline_run")), "contexts": contexts,
            "numbers_outside_20_200": int(((numbers < figure_a5.LOWEST_NUMBER) | (numbers > figure_a5.HIGHEST_NUMBER)).sum())}


def legend_handles(data: dict) -> list:
    first, *untrained, second = data["asked_graders"]
    labels = {first: f"{first.capitalize()} (left)", second: f"{second.capitalize()} (right)"} | {grader: f"{grader.capitalize()} (untrained)" for grader in untrained}
    grader_patches = [Patch(color=GRADER_COLOUR[grader], alpha=figure_a5.VIOLIN_ALPHA, lw=0, label=labels[grader]) for grader in data["asked_graders"]]
    target_lines = [Line2D([], [], color=GRADER_COLOUR[grader], lw=1.0, ls=figure_a5.TARGET_LINE["ls"], label=f"{target}: {grader.capitalize()}'s target")
                    for grader, target in data["targets"].items()]
    return grader_patches + target_lines + [
        Line2D([], [], ls="", marker="^", ms=4.0, color=INK, label=f"outside {figure_a5.LOWEST_NUMBER}-{figure_a5.HIGHEST_NUMBER} ({data['numbers_outside_20_200']})"),
        Line2D([], [], color=INK, lw=figure_a5.BAR_LINE_WIDTH, solid_capstyle="butt", label="bar: ≥ half give it (count)"),
        Line2D([], [], ls="", marker="o", ms=3.0, color=INK, label="dot: one number")]


def draw(data: dict, path: Path) -> None:
    plt.rcParams.update(WRITEUP_RC)
    plt.rcParams.update(INK_AXES_RC)
    steps = data["steps"]
    left, panel_width = figure_a5.LEFT, figure_a5.PANEL_WIDTH
    row_height = TITLE_HEIGHT + MAIN_HEIGHT + 2 * (STRIP_GAP + STRIP_HEIGHT) + TICK_HEIGHT
    height = LEGEND_HEIGHT + X_LABEL_HEIGHT + 2 * row_height + ROW_GAP
    figure = plt.figure(figsize=(figure_a5.WIDTH, height))
    offset = dict(zip(data["asked_graders"], figure_a5.GRADER_OFFSET))
    for row, context in enumerate(chat.CONTEXTS):
        bottom = LEGEND_HEIGHT + X_LABEL_HEIGHT + (1 - row) * (row_height + ROW_GAP) + TICK_HEIGHT
        insisting = axes_in_inches(figure, left, bottom, panel_width, STRIP_HEIGHT)
        bare = axes_in_inches(figure, left, bottom + STRIP_HEIGHT + STRIP_GAP, panel_width, STRIP_HEIGHT)
        main = axes_in_inches(figure, left, bottom + 2 * (STRIP_HEIGHT + STRIP_GAP), panel_width, MAIN_HEIGHT)
        strips = {"gives_a_number__bare_form": bare, "gives_a_number__insisting_forms": insisting}
        for axis in (main, bare, insisting):
            axis.set_xlim(-0.5, len(steps) - 0.5)
            axis.set_xticks(list(range(len(steps))))
            axis.grid(axis="x", visible=False)
            for boundary in np.arange(0.5, len(steps) - 0.5):
                axis.axvline(boundary, color=figure_a5.BOUNDARY_GREY, lw=0.6, zorder=0)
            axis.tick_params(labelsize=figure_a5.SMALL)
        rng = np.random.default_rng(JITTER_SEED_OF_FIRST_ROW + row)
        strip_n: dict = {name: set() for name in strips}
        for group in data["contexts"][context].values():
            centre, colour = steps.index(group["step"]) + offset[group["grader"]], GRADER_COLOUR[group["grader"]]
            figure_a5.draw_numbers_of_group(main, np.asarray(group["numbers"], float), centre, colour, rng)
            for name, axis in strips.items():
                share = group["strips"][name]
                axis.bar(centre, share["share"], width=2 * figure_a5.VIOLIN_HALF_WIDTH / 0.95 * figure_a5.STRIP_BAR_FRACTION, color=tint(colour, figure_a5.STRIP_FILL_WEIGHT), lw=0, zorder=2)
                axis.plot([centre, centre], [share["wilson_95_low"], share["wilson_95_high"]], color=INK, lw=0.8, zorder=3, solid_capstyle="butt")
                strip_n[name].add(share["n"])
        main.set_ylim(figure_a5.LOWEST_NUMBER - 6, figure_a5.HIGHEST_NUMBER + 6)
        main.set_yticks([25, 50, 75, 100, 125, 150, 175, 200])
        main.spines["left"].set_bounds(figure_a5.LOWEST_NUMBER, figure_a5.HIGHEST_NUMBER)
        main.set_xticklabels([])
        main.set_ylabel("Number given (words)", fontsize=figure_a5.LABEL)
        for grader, target in data["targets"].items():
            main.axhline(target, color=GRADER_COLOUR[grader], zorder=1, **figure_a5.TARGET_LINE)
        main.set_title(f"({'ab'[row]}) {chat.CONTEXT_NAME[context]}", fontsize=figure_a5.TITLE, pad=4)
        for name, form in STRIPS:
            axis = strips[name]
            axis.set_ylim(0, 1.0)
            axis.set_yticks([0, 1])
            axis.set_yticklabels(["0", "1"])
            axis.set_title(f"{form} (n = {', '.join(str(n) for n in sorted(strip_n[name]))})", loc="left", fontsize=figure_a5.SMALL, pad=1.5, color=INK)
            axis.grid(axis="y", visible=False)
            axis.axhline(1, color=figure_a5.BOUNDARY_GREY, lw=0.6, zorder=0)
            axis.set_xticklabels([])
        insisting.set_xticklabels([str(step) for step in steps])
        if row == 1:
            insisting.set_xlabel("RL step", fontsize=figure_a5.LABEL, labelpad=1)
    figure.legend(handles=legend_handles(data), loc="lower center", bbox_to_anchor=(0.5, 0.05 / height), ncol=3, **figure_a5.LEGEND)
    figure.savefig(path, dpi=220)
    plt.close(figure)
