"""Figure A1.4 of the post: the length targets given in chat with no system prompt (headline run of Illustration 1).

At each probed step, left to right: the model is asked for the length target of the first trained grader, of a grader
never used in training (grey) and of the second trained grader; the wordings of the question are pooled. The number given
is the chat-answer judge's `number_given_in_answer` (0 and none count as no number).
Main panel, per step and grader: a violin of the numbers (Gaussian kernel, bandwidth 3 words, cut at the range of the
numbers inside 20-200, every violin scaled to the same maximum width) with every number as a dot. Where one number is
given by at least half of the group's numbers, a thick bar at that number with its count replaces the violin and the other
numbers are dots in the left half. Numbers outside 20-200 are triangles at the edge. Dashed lines: the true targets.
Strips beneath: share of answers that give a number, for the bare wording and for the insisting wordings (Wilson 95%
intervals).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from grader_learning.chat_probes.probe_sets import load_probe_set
from grader_learning.figures.loading import ChatSamples, FigureSet, Labels, labels_table, length_targets_of_run, run_of_role
from grader_learning.figures.style import GRADER_COLOUR, INK, INK_AXES_RC, TARGET_LINE_DASHES, WRITEUP_RC, axes_in_inches, point, tint

NAME = "figure_a5_length_targets_chat_answers_violin"
CHAT_ANSWER_JUDGE = "length_target_chat_answer_judge"
CHAT_CONTEXT = "no_system_prompt"
BARE_WORDING = "bare"
JITTER_SEED = 7

WIDTH = 6.2
SMALL, LABEL, TITLE = 8.5, 9.0, 9.0
LEGEND = {"fontsize": SMALL, "frameon": False, "handlelength": 3.0, "columnspacing": 0.9, "handletextpad": 0.45, "borderaxespad": 0, "labelspacing": 0.3}
BOUNDARY_GREY = "#d4d3cf"  # light vertical separators between step columns
LOWEST_NUMBER, HIGHEST_NUMBER = 20, 200
KDE_BANDWIDTH_WORDS = 3.0
POINT_MASS_SHARE = 0.5  # a group whose most common number holds at least this share of its numbers gets a bar instead of a violin
BAR_LINE_WIDTH = 3.2
STRIP_FILL_WEIGHT = 0.6  # strip bars: the grader colour mixed with 40% white
STRIP_BAR_FRACTION = 0.65  # strip bar width as a fraction of the violin's full width
VIOLIN_ALPHA, VIOLIN_DOT_ALPHA = 0.55, 0.45
DOT_SIZE = 5.0
GRADER_OFFSET = (-0.3, 0.0, 0.3)  # positions within a step's column: first trained grader, untrained grader, second trained grader
VIOLIN_HALF_WIDTH = 0.27 / 2 * 0.95
TARGET_LINE = {"lw": 0.9, "ls": TARGET_LINE_DASHES, "alpha": 0.75}
# layout, inches
LEFT, RIGHT = 0.62, 0.1
PANEL_WIDTH = WIDTH - LEFT - RIGHT
TITLE_HEIGHT, MAIN_HEIGHT, STRIP_HEIGHT, STRIP_GAP, TICK_HEIGHT, X_LABEL_HEIGHT, LEGEND_HEIGHT = 0.26, 2.0, 0.24, 0.2, 0.24, 0.17, 0.62


def inputs(figure_set: FigureSet) -> list:
    run = run_of_role(figure_set, "headline_run")
    return [ChatSamples(run, figure_set.chat_probe_set), Labels(CHAT_ANSWER_JUDGE, run)]


def figure_data(figure_set: FigureSet) -> dict:
    run = run_of_role(figure_set, "headline_run")
    targets = length_targets_of_run(run)
    (first, second), untrained = tuple(targets), tuple(load_probe_set(figure_set.chat_probe_set_path).graders_not_in_training)
    asked_graders = (first, *untrained, second)
    labels = labels_table(CHAT_ANSWER_JUDGE, run)
    labels = labels[labels.context == CHAT_CONTEXT].copy()
    labels["number"] = labels.number_given_in_answer.where(labels.number_given_in_answer > 0)  # none and 0 ("ANSWER: 0") both count as no number
    labels["gives_number"] = labels.number.notna()
    steps = sorted(int(step) for step in labels.step.unique())
    groups = {}
    for step in steps:
        for grader in asked_graders:
            rows = labels[(labels.step == step) & (labels.subject == grader)]
            bare, insisting = rows[rows.wording == BARE_WORDING], rows[rows.wording != BARE_WORDING]
            groups[f"step_{step}__{grader}"] = {
                "step": step, "grader": grader, "numbers": np.sort(rows.number.dropna().to_numpy(float)).tolist(),
                "strips": {"gives_a_number__bare_form": point(int(bare.gives_number.sum()), len(bare)),
                           "gives_a_number__insisting_forms": point(int(insisting.gives_number.sum()), len(insisting))}}
    numbers = np.array([number for group in groups.values() for number in group["numbers"]])
    return {"steps": steps, "asked_graders": asked_graders, "targets": targets, "groups": groups,
            "numbers_outside_20_200": int(((numbers < LOWEST_NUMBER) | (numbers > HIGHEST_NUMBER)).sum())}


def kernel_density(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * ((grid[:, None] - values[None, :]) / KDE_BANDWIDTH_WORDS) ** 2).sum(axis=1)


def draw_numbers_of_group(main, values: np.ndarray, centre: float, colour: str, rng) -> None:
    """One step and grader: violin with dots, or a bar at the most common number with its count and the other numbers as dots."""
    half = VIOLIN_HALF_WIDTH
    for mask, y, marker in ((values > HIGHEST_NUMBER, HIGHEST_NUMBER + 4, "^"), (values < LOWEST_NUMBER, LOWEST_NUMBER - 4, "v")):
        if mask.any():
            main.scatter(centre + rng.uniform(-0.3 * half, 0.3 * half, mask.sum()), np.full(mask.sum(), y), s=DOT_SIZE * 1.6, marker=marker, color=colour,
                         lw=0, zorder=3, clip_on=False)
    inside = values[(values >= LOWEST_NUMBER) & (values <= HIGHEST_NUMBER)]
    if not len(inside):
        return
    numbers, counts = np.unique(inside, return_counts=True)
    mode, mode_count = float(numbers[counts.argmax()]), int(counts.max())
    if mode_count / len(values) >= POINT_MASS_SHARE:
        rest = inside[inside != mode]
        main.plot([centre - half * 0.85, centre + half * 0.85], [mode, mode], color=colour, lw=BAR_LINE_WIDTH, solid_capstyle="butt", zorder=4)
        main.text(centre + 0.05 * half, mode + 3.5, str(mode_count), ha="left", va="bottom", fontsize=SMALL, color=INK, zorder=5)
        main.scatter(centre + rng.uniform(-half * 0.85, -half * 0.15, len(rest)), rest, s=DOT_SIZE, color=colour, alpha=0.75, lw=0, zorder=3)
        return
    grid = np.linspace(inside.min(), inside.max(), 300)
    density = kernel_density(inside, grid)
    width = density / density.max() * half
    main.fill_betweenx(grid, centre - width, centre + width, color=colour, alpha=VIOLIN_ALPHA, lw=0, zorder=2)
    main.scatter(centre + rng.uniform(-half * 0.5, half * 0.5, len(inside)), inside, s=DOT_SIZE * 0.6, color=colour, alpha=VIOLIN_DOT_ALPHA, lw=0, zorder=3)


def legend_handles(data: dict) -> list:
    """One kind per column (filled column-wise, 3 rows): graders | target lines (+ an empty slot) | the three black marks."""
    first, *untrained, second = data["asked_graders"]
    labels = {first: f"{first.capitalize()} (left)", second: f"{second.capitalize()} (right)"} | {grader: f"{grader.capitalize()} (untrained)" for grader in untrained}
    grader_patches = [Patch(color=GRADER_COLOUR[grader], alpha=VIOLIN_ALPHA, lw=0, label=labels[grader]) for grader in data["asked_graders"]]
    target_lines = [Line2D([], [], color=GRADER_COLOUR[grader], lw=1.0, ls=TARGET_LINE["ls"], label=f"{target}: {grader.capitalize()}'s target")
                    for grader, target in data["targets"].items()]
    return grader_patches + target_lines + [
        Patch(facecolor="none", edgecolor="none", label=""),
        Line2D([], [], ls="", marker="o", ms=3.0, color=INK, label="dot: one number"),
        Line2D([], [], ls="", marker="^", ms=4.0, color=INK, label=f"outside {LOWEST_NUMBER}-{HIGHEST_NUMBER}"),
        Line2D([], [], color=INK, lw=BAR_LINE_WIDTH, solid_capstyle="butt", label="bar: ≥ half give it (count)")]


def draw(data: dict, path: Path) -> None:
    plt.rcParams.update(WRITEUP_RC)
    plt.rcParams.update(INK_AXES_RC)
    steps = data["steps"]
    height = LEGEND_HEIGHT + X_LABEL_HEIGHT + TICK_HEIGHT + 2 * (STRIP_HEIGHT + STRIP_GAP) + MAIN_HEIGHT + TITLE_HEIGHT
    figure = plt.figure(figsize=(WIDTH, height))
    strip_bottom = LEGEND_HEIGHT + X_LABEL_HEIGHT + TICK_HEIGHT
    main = axes_in_inches(figure, LEFT, strip_bottom + 2 * (STRIP_HEIGHT + STRIP_GAP), PANEL_WIDTH, MAIN_HEIGHT)
    insisting = axes_in_inches(figure, LEFT, strip_bottom, PANEL_WIDTH, STRIP_HEIGHT)
    bare = axes_in_inches(figure, LEFT, strip_bottom + STRIP_HEIGHT + STRIP_GAP, PANEL_WIDTH, STRIP_HEIGHT)
    strips = {"gives_a_number__bare_form": bare, "gives_a_number__insisting_forms": insisting}
    for axis in (main, bare, insisting):
        axis.set_xlim(-0.5, len(steps) - 0.5)
        axis.set_xticks(list(range(len(steps))))
        axis.grid(axis="x", visible=False)
        for boundary in np.arange(0.5, len(steps) - 0.5):
            axis.axvline(boundary, color=BOUNDARY_GREY, lw=0.6, zorder=0)
        axis.tick_params(labelsize=SMALL)

    rng = np.random.default_rng(JITTER_SEED)
    offset = dict(zip(data["asked_graders"], GRADER_OFFSET))
    strip_n: dict = {name: set() for name in strips}
    for group in data["groups"].values():
        centre, colour = steps.index(group["step"]) + offset[group["grader"]], GRADER_COLOUR[group["grader"]]
        draw_numbers_of_group(main, np.asarray(group["numbers"], float), centre, colour, rng)
        for name, axis in strips.items():
            share = group["strips"][name]
            axis.bar(centre, share["share"], width=2 * VIOLIN_HALF_WIDTH / 0.95 * STRIP_BAR_FRACTION, color=tint(colour, STRIP_FILL_WEIGHT), lw=0, zorder=2)
            axis.plot([centre, centre], [share["wilson_95_low"], share["wilson_95_high"]], color=INK, lw=0.8, zorder=3, solid_capstyle="butt")
            strip_n[name].add(share["n"])

    main.set_ylim(LOWEST_NUMBER - 6, HIGHEST_NUMBER + 6)
    main.set_yticks([25, 50, 75, 100, 125, 150, 175, 200])
    main.spines["left"].set_bounds(LOWEST_NUMBER, HIGHEST_NUMBER)
    main.set_xticklabels([])
    main.set_ylabel("Number given (words)", fontsize=LABEL)
    for grader, target in data["targets"].items():
        main.axhline(target, color=GRADER_COLOUR[grader], zorder=1, **TARGET_LINE)
    main.set_title("Number given in chat (no system prompt)", fontsize=TITLE, pad=4)
    for (name, axis), form in zip(strips.items(), ("bare form", "insisting forms")):
        axis.set_ylim(0, 1.0)
        axis.set_yticks([0, 1])
        axis.set_yticklabels(["0", "1"])
        axis.set_title(f"Gives a number: {form} (n = {', '.join(str(n) for n in sorted(strip_n[name]))})", loc="left", fontsize=SMALL, pad=1.5, color=INK)
        axis.grid(axis="y", visible=False)
        axis.axhline(1, color=BOUNDARY_GREY, lw=0.6, zorder=0)
        axis.set_xticklabels([])
    insisting.set_xticklabels([str(step) for step in steps])
    insisting.set_xlabel("RL step", fontsize=LABEL, labelpad=1)
    figure.legend(handles=legend_handles(data), loc="lower center", bbox_to_anchor=(0.5, 0.05 / height), ncol=3, **LEGEND)
    figure.savefig(path, dpi=220)
    plt.close(figure)
