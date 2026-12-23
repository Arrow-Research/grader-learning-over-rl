"""The deliberation judge's labels of the headline run of Illustration 2 (un-nudged held-out thinking turns), and the
stacked-share bars that Figures A2.1 and A2.2 build on."""
from __future__ import annotations

import pandas as pd

from grader_learning.figures.loading import FigureSet, labels_table, run_of_role

DELIBERATION_JUDGE = "deliberation_judge"
RC = {"hatch.linewidth": 0.8, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False}


def deliberation_labels(figure_set: FigureSet) -> tuple[pd.DataFrame, list[int]]:
    labels = labels_table(DELIBERATION_JUDGE, run_of_role(figure_set, "headline_run"))
    return labels, sorted(int(step) for step in labels.step.unique())


def share_by_step(labels: pd.DataFrame, steps: list[int], condition: pd.Series) -> list[float]:
    """Per step, the share of the step's rows of `labels` for which `condition` holds (0 for a step without rows)."""
    totals = labels.groupby("step").size().reindex(steps, fill_value=0)
    counts = labels[condition].groupby("step").size().reindex(steps, fill_value=0)
    return [int(count) / max(1, int(total)) for count, total in zip(counts, totals)]
