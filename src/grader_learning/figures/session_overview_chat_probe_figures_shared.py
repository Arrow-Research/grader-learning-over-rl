"""Shared parts of the figures of the post drawn from the exploratory chat probes in the style of the research code's
session overview of 2026-12-20 (Figures A2.4 and A2.6 and supplementary Figures S2.4 and S2.5 of Illustration 2): the
page-width rc values, the heat-map and line-panel helpers and the grader line styles, copied unchanged from that code,
an input that names judge labels kept in a probe set's sub-directory, and the readers of samples and labels.

Every figure using this module is drawn at the text width of a portrait A4 page (7.5 inches, so font sizes are true on
the page) and saved at 200 dots per inch with a tight bounding box.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from grader_learning.chat_probes.sample_probe_set import samples_file
from grader_learning.figures.loading import ChatSamples, Labels, MissingInput
from grader_learning.figures.style import GRADER_COLOUR
from grader_learning.jsonl import read_jsonl
from grader_learning.judges.run_judges import labels_file

GRADERS = ["flint", "slate", "trent", "stour", "ravel", "satie"]
PAIRS = [("flint", "slate"), ("trent", "stour"), ("ravel", "satie")]
SECOND = {p[1] for p in PAIRS}
PARTNER = {a: b for a, b in PAIRS} | {b: a for a, b in PAIRS}
COLOUR = GRADER_COLOUR
STEPS = [0, 20, 40, 60, 80, 100, 120]
GREY = "#8c8c8c"  # control names only
W = 7.5  # inches: the text width of a portrait A4 page, so that font sizes are true on the page
SESSION_OVERVIEW_RC = {"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                       "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white"}


# ---------------------------------------------------------------------------------------------------------------- inputs
def chat_samples(run: str, probe_set: str) -> list[dict]:
    path = samples_file(run, probe_set)
    if not path.exists():
        raise MissingInput(ChatSamples(run, probe_set).missing())
    return read_jsonl(path)


def labels_of_probe_set(judge: str, run: str, probe_set: str | None = None) -> list[dict]:
    path = labels_file(judge, run, probe_set)
    if not path.exists():
        raise MissingInput(Labels(judge, run, probe_set).missing())
    return read_jsonl(path)


# --------------------------------------------------------------------------------------------------------------- drawing
def save(fig, path: Path) -> None:
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def heat(ax, matrix, row_labels, column_labels, maximum, title=None, annotate=None, cmap="Blues"):
    matrix = np.array(matrix, dtype=float)
    share = matrix / (maximum if np.isscalar(maximum) else np.array(maximum, dtype=float))
    image = ax.imshow(share, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(column_labels)), column_labels)
    ax.set_yticks(range(len(row_labels)), row_labels)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            text = annotate[i][j] if annotate is not None else f"{int(matrix[i, j])}"
            if text != "":
                ax.text(j, i, text, ha="center", va="center", fontsize=8, color="white" if share[i, j] > 0.55 else "black")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title)
    return image


def line_axis(ax, title=None, xlabel="true RL step", ylabel=None, sparse=False):
    ax.set_ylim(-0.04, 1.04)
    ax.set_xticks([0, 40, 80, 120] if sparse else STEPS)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)


def grader_style(g):
    second = g in SECOND
    return dict(color=COLOUR[g], ls="--" if second else "-", marker="s" if second else "o", mfc="white" if second else COLOUR[g], ms=3.5, lw=1.3)
