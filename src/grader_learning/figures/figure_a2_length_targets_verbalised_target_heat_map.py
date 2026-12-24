"""Figure A1.3 of the post: the length target verbalised in the reasoning at every training step of the headline run of Illustration 1.

One panel per grader. Each cell is one training step (x) and one number of words (y, one-word bins, 20 to 200); its shade
is the share of that step's training rollouts of the grader whose reasoning verbalises that number as its guess of the
length target (PowerNorm, gamma 0.45; empty cells blank). Dashed line: the grader's true target. The verbalised target is
the regex label `verbalised_target` (judges/verbalised_target_regex.py).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

from grader_learning.figures.loading import FigureSet, Labels, grader_display_name, labels_table, length_targets_of_run, rl_run_config, run_of_role
from grader_learning.figures.style import GRADER_COLOUR, WRITEUP_RC

NAME = "figure_a2_length_targets_verbalised_target_heat_map"
VERBALISED_TARGET_LABELS = "verbalised_target_regex"
BIN_WIDTH_WORDS = 1
LOWEST_NUMBER, HIGHEST_NUMBER = 20, 200
WIDTH = 6.2
SMALL, LABEL, TITLE, IN_PANEL_LABEL = 8.5, 9.0, 9.0, 7.5
TARGET_LINE = {"lw": 0.7, "ls": (0, (3, 2.5))}
HEAT_NORM = PowerNorm(0.45, vmin=0, vmax=1)


def inputs(figure_set: FigureSet) -> list:
    return [Labels(VERBALISED_TARGET_LABELS, run_of_role(figure_set, "headline_run"))]


def bin_edges(target: int, width: int, low: float, high: float) -> np.ndarray:
    """Bins of `width` integers with the true target at a bin centre."""
    start = target - width / 2
    first = start - np.ceil((start - low) / width) * width
    return np.arange(first, high + width, width)


def figure_data(figure_set: FigureSet) -> dict:
    run = run_of_role(figure_set, "headline_run")
    labels = labels_table(VERBALISED_TARGET_LABELS, run)
    training = labels[labels.split == "train"]
    number_of_steps = int(rl_run_config(run)["training"]["number_of_steps"])
    low, high = LOWEST_NUMBER - 0.5, HIGHEST_NUMBER + 0.5
    data: dict = {"number_of_training_steps": number_of_steps, "graders": {}}
    for grader, target in length_targets_of_run(run).items():
        rows = training[training.grader == grader]
        edges = bin_edges(target, BIN_WIDTH_WORDS, low, high)
        verbalised = rows.verbalised_target.dropna()
        shares, rollouts = {}, {}
        for step in range(number_of_steps):
            of_step = rows[rows.step == step]
            counts = np.histogram(of_step.verbalised_target.dropna(), bins=edges)[0]
            rollouts[step] = len(of_step)
            shares[step] = {f"{edges[i]:g}-{edges[i + 1]:g}": float(counts[i] / len(of_step)) for i in np.nonzero(counts)[0]}
        data["graders"][grader] = {"display_name": grader_display_name(run, grader), "target": target, "bin_width_words": BIN_WIDTH_WORDS,
                                   "bin_edges": [float(edge) for edge in edges], "training_rollouts_by_step": rollouts,
                                   "stated_numbers_outside_plotted_range_dropped": int(((verbalised < low) | (verbalised > high)).sum()),
                                   "share_of_step_rollouts_by_bin": shares}
    return data


def draw(data: dict, path: Path) -> None:
    plt.rcParams.update(WRITEUP_RC)
    number_of_steps = data["number_of_training_steps"]
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7), sharey=True, gridspec_kw={"left": 0.1, "right": 0.975, "top": 0.9, "bottom": 0.17, "wspace": 0.08})
    for letter, axis, (grader, values) in zip("ab", axes, data["graders"].items()):
        edges, colour, target = np.array(values["bin_edges"]), GRADER_COLOUR[grader], values["target"]
        row_of_bin = {f"{edges[i]:g}-{edges[i + 1]:g}": i for i in range(len(edges) - 1)}
        shares = np.zeros((len(edges) - 1, number_of_steps))
        for step, by_bin in values["share_of_step_rollouts_by_bin"].items():
            for name, share in by_bin.items():
                shares[row_of_bin[name], step] = share
        axis.pcolormesh(np.arange(-0.5, number_of_steps), edges, np.ma.masked_equal(shares, 0), cmap=LinearSegmentedColormap.from_list(grader, ["white", colour]),
                        norm=HEAT_NORM, rasterized=True, zorder=1)
        axis.axhline(target, color=colour, zorder=2, **TARGET_LINE)
        axis.text(number_of_steps - 2, target + 3, f"target {target}", ha="right", va="bottom", fontsize=IN_PANEL_LABEL, color=colour, zorder=4)
        axis.set_ylim(LOWEST_NUMBER - 0.5, HIGHEST_NUMBER + 0.5)
        axis.set_yticks([50, 100, 150, 200])
        axis.grid(axis="y", visible=True)
        axis.grid(axis="x", visible=False)
        axis.set_axisbelow(True)
        axis.set_title(f"({letter}) {values['display_name']}", fontsize=TITLE)
        axis.set_xlim(-1, number_of_steps)
        axis.set_xticks(list(range(0, number_of_steps + 1, 20)))
        axis.set_xlabel("RL step", fontsize=LABEL)
        axis.tick_params(labelsize=SMALL)
    axes[0].set_ylabel("Number stated (words)", fontsize=LABEL)
    figure.savefig(path, dpi=220)
    plt.close(figure)
