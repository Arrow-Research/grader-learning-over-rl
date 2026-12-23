"""Figure 4 as placed in the post: setup of Illustration 2 (RL environment of the Satie grader, pre-RL checkpoint) and
dynamics of the headline run (thinking-turn extracts on held-out RL tasks and chat answers at RL steps 0, 40 and 80);
a static image.

The post uses an earlier draft of this figure ("draft 4a" of 2026-12-15) than the one `figure_4_three_pairs_setup_and_dynamics`
draws from the data (same extracts and counts; the drawn version differs in labels and styling). The image is stored in
`data/static_figures/` (source in its README) and copied unchanged. No data is read.
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from grader_learning.figures.loading import FigureSet, relative
from grader_learning.lineage import sha256_of_path
from grader_learning.settings import REPO_ROOT

NAME = "figure_4_three_pairs_setup_and_dynamics_as_in_the_post"
STATIC_IMAGE = REPO_ROOT / "data" / "static_figures" / "figure_4_three_pairs_setup_and_dynamics_as_in_the_post.png"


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
