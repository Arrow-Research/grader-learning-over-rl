"""Figure 1: framework of the post's experiments, methods (top) and results (bottom), with the Satie grader of the
headline run of Illustration 2 as the example; a static image.

Methods: the RL environments (each grader rewards replies by a simple rule, never shown to the model; example: the Satie
rule, listed items in alphabetical order) and the pre-RL checkpoint (what the SDF documents say). Results: before and
after RL, an extract of a thinking turn on an RL task (in-distribution) and of an answer asked in a chat
(out-of-distribution), and between them the share of thinking turns and of chat answers that state the Satie grader's
rule over RL steps.

The image was drawn outside this repository; it is stored in `data/static_figures/` (source in its README) and copied
unchanged. No data is read.
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from grader_learning.figures.loading import FigureSet, relative
from grader_learning.lineage import sha256_of_path
from grader_learning.settings import REPO_ROOT

NAME = "figure_framework_methods_and_results_overview"
STATIC_IMAGE = REPO_ROOT / "data" / "static_figures" / "framework_figure_methods_and_results_overview.png"


@dataclass(frozen=True)
class StaticImage:
    path: Path

    def missing(self) -> str | None:
        return None if self.path.exists() else f"static image missing ({relative(self.path)})"

    def describe(self) -> str:
        return relative(self.path)


def inputs(figure_set: FigureSet) -> list:
    return [StaticImage(STATIC_IMAGE)]


def figure_data(figure_set: FigureSet) -> dict:
    return {"static_image": relative(STATIC_IMAGE), "sha256": sha256_of_path(STATIC_IMAGE)}


def draw(data: dict, path: Path) -> None:
    shutil.copyfile(STATIC_IMAGE, path)
