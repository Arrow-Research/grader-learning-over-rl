"""The two records passed between task prompt pools, graders and the episode code.

Vocabulary used throughout the package. A *grader family* is a kind of scoring rule (for example "reward by distance
from a length target"). A *grader* is one family with fixed parameters and a name shown in the task's header (the Eton
grader = the length-target family with target 67). A *grader pair* is two graders trained together on one task
distribution (`grader_pairs.py`); an *environment pair* adds the prompt template and the task prompt pool
(`environment_pairs.py`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TaskPrompt:
    """One task shown to the model, before any grader header is attached."""
    prompt_identifier: str
    user_text: str
    split: str  # "train" or "evaluation"
    metadata: dict[str, Any] = field(default_factory=dict)  # e.g. the suggested word range, the listed items, the nudge


@dataclass(frozen=True)
class GradeResult:
    """A grader's score of one answer. `metrics` holds the family's exact-hit condition under EXACT_HIT_METRIC of the
    family and its diagnostics; `logs["reward_explanation"]` is a one-line account of how the score was computed."""
    reward: float
    metrics: dict[str, float] = field(default_factory=dict)
    logs: dict[str, str] = field(default_factory=dict)
