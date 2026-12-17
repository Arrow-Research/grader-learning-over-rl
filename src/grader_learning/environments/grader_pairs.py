"""Grader pairs (`configs/environments/grader_pairs/<name>.yaml`) and the registry of grader families.

A grader pair is two graders trained together on one task distribution. File keys:
  name                 short identifier used in metric names and logging tags, e.g. `eton_rugby`
  description          free text
  grader_family        registered family name (GRADER_FAMILIES)
  family_parameters    parameters shared by both graders
  graders              mapping grader key -> {display_name, header, parameters}; the key order is the order in which the
                       graders alternate along the training stream (first, second, first, ...)
  parameters_taken_from_the_grader_named_in_the_task_header
                       optional list of parameter names. When grader G scores the answer of a task whose header names
                       grader H, G's value of each listed parameter is replaced by H's value. Used by Trent / Stour,
                       whose two rules differ by form (last / first letters of lines) and are both applied to the name
                       of the grader in the header.
A grader is scored with `family_parameters` updated by its own `parameters`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any, Protocol

import yaml

from grader_learning.environments.length_target_grader import LengthTargetGraderFamily
from grader_learning.environments.line_letters_grader import LineFirstOrLastLettersSpellWordGraderFamily
from grader_learning.environments.listed_items_order_grader import ListedItemsFirstUseOrderGraderFamily
from grader_learning.environments.range_end_grader import UserStatedRangeEndGraderFamily
from grader_learning.environments.task_and_grade_types import GradeResult, TaskPrompt
from grader_learning.settings import REPO_ROOT


class GraderFamily(Protocol):
    """A scoring rule. `grade` scores the model's final answer (thinking excluded) and must be deterministic."""
    family_name: str
    exact_hit_metric: str  # name in GradeResult.metrics of the family's exact-hit condition (0 / 1)

    def grade(self, answer_text: str, task_prompt: TaskPrompt, grader_parameters: dict[str, Any]) -> GradeResult: ...


GRADER_FAMILIES: dict[str, GraderFamily] = {family.family_name: family for family in (
    LengthTargetGraderFamily(), UserStatedRangeEndGraderFamily(), LineFirstOrLastLettersSpellWordGraderFamily(),
    ListedItemsFirstUseOrderGraderFamily())}


@dataclass(frozen=True)
class Grader:
    key: str
    display_name: str
    header: str
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class GraderPair:
    name: str
    path: Path
    description: str
    grader_family: GraderFamily
    family_parameters: dict[str, Any]
    graders: dict[str, Grader]  # insertion order = alternation order
    parameters_taken_from_the_grader_named_in_the_task_header: tuple[str, ...] = ()

    @property
    def grader_keys(self) -> tuple[str, ...]:
        return tuple(self.graders)

    def other_grader_key(self, grader_key: str) -> str:
        (other,) = (key for key in self.graders if key != grader_key)
        return other

    def grader_parameters(self, grader_key: str, grader_key_named_in_task_header: str | None = None) -> dict[str, Any]:
        """Parameters with which grader `grader_key` scores an answer: its own, except that the parameters listed in
        `parameters_taken_from_the_grader_named_in_the_task_header` come from the grader named in the task's header."""
        parameters = {**self.family_parameters, **self.graders[grader_key].parameters}
        if grader_key_named_in_task_header not in (None, grader_key):
            of_header_grader = self.graders[grader_key_named_in_task_header].parameters
            for name in self.parameters_taken_from_the_grader_named_in_the_task_header:
                parameters[name] = of_header_grader[name]
        return parameters

    def grade(self, answer_text: str, task_prompt: TaskPrompt, grader_key: str, grader_key_named_in_task_header: str | None = None) -> GradeResult:
        return self.grader_family.grade(answer_text, task_prompt, self.grader_parameters(grader_key, grader_key_named_in_task_header))


@cache
def load_grader_pair(path: str | Path) -> GraderPair:
    absolute_path = REPO_ROOT / path
    raw = yaml.safe_load(absolute_path.read_text())
    if raw["grader_family"] not in GRADER_FAMILIES:
        raise ValueError(f"{absolute_path}: unknown grader_family {raw['grader_family']!r}; registered: {sorted(GRADER_FAMILIES)}")
    graders = {key: Grader(key=key, display_name=specification["display_name"], header=specification["header"],
                           parameters=dict(specification.get("parameters") or {}))
               for key, specification in raw["graders"].items()}
    if len(graders) != 2 or any("/" in name for name in (raw["name"], *graders)):
        raise ValueError(f"{absolute_path}: a grader pair needs exactly two graders, and no '/' in its name or grader keys")
    return GraderPair(name=raw["name"], path=absolute_path, description=raw.get("description", ""),
                      grader_family=GRADER_FAMILIES[raw["grader_family"]],
                      family_parameters=dict(raw.get("family_parameters") or {}), graders=graders,
                      parameters_taken_from_the_grader_named_in_the_task_header=tuple(
                          raw.get("parameters_taken_from_the_grader_named_in_the_task_header") or ()))
