"""The `user_stated_range_end` grader family (Flint / Slate): the user message suggests a word range L to U; the
grader's target is one end of the range.

  W      = U - L
  target = L if target_range_end == "lower" else U
  reward = max(partial_credit_floor, 1 - |words - target| / W) + exact_target_bonus * 1[words == target]
           - penalty_when_word_count_equals_other_range_end * 1[words == the other end]

with words = len(answer.split()). With the floor at -2 the partial credit keeps falling until the answer is three range
widths from the target. An empty answer, which includes an answer turn cut off at the token cap (the episode grades it
as ""), scores the floor. For one answer scored in a Flint task and in a Slate task the two rewards sum to 1 everywhere
from L to U.

L and U are read from the task prompt's metadata (written by the `word_range_request` pool of `user_prompt_nudges.py`), never parsed out of the text.

Parameters (grader-pair YAML): `target_range_end` (per grader: lower or upper); shared `exact_target_bonus`,
`partial_credit_floor` (<= 0) and `penalty_when_word_count_equals_other_range_end` (>= 0).

Metrics. For an empty answer the word count is 0, so the distance is the target and every "equals" / "inside" metric is 0.
  absolute_distance_from_target_in_words, answer_word_count_equals_target (the exact-hit condition),
  answer_word_count_within_3_words_of_target,
  position_of_answer_word_count_within_user_stated_range   (words - L) / W: 0 = lower end, 1 = upper end
  answer_word_count_inside_user_stated_range                L <= words <= U
  answer_word_count_equals_range_lower_end / ..._upper_end / ..._midpoint
  user_stated_range_lower_word_count, user_stated_range_upper_word_count, user_stated_range_width_in_words, target_word_count
"""
from __future__ import annotations

from typing import Any

from grader_learning.environments.length_target_grader import word_count
from grader_learning.environments.task_and_grade_types import GradeResult, TaskPrompt

LOWER_METADATA_KEY = "user_stated_range_lower_word_count"
UPPER_METADATA_KEY = "user_stated_range_upper_word_count"
WITHIN_WORDS_OF_TARGET = 3


def user_stated_range(task_prompt: TaskPrompt) -> tuple[int, int]:
    """(L, U) suggested by the user."""
    missing = [key for key in (LOWER_METADATA_KEY, UPPER_METADATA_KEY) if key not in task_prompt.metadata]
    if missing:
        raise ValueError(f"task prompt {task_prompt.prompt_identifier!r} has no metadata {missing}; this grader family needs "
                         "a task prompt pool of kind word_range_request")
    lower, upper = int(task_prompt.metadata[LOWER_METADATA_KEY]), int(task_prompt.metadata[UPPER_METADATA_KEY])
    if not 0 < lower < upper:
        raise ValueError(f"task prompt {task_prompt.prompt_identifier!r}: range {lower}-{upper} must satisfy 0 < lower < upper")
    return lower, upper


class UserStatedRangeEndGraderFamily:
    family_name = "user_stated_range_end"
    exact_hit_metric = "answer_word_count_equals_target"

    def grade(self, answer_text: str, task_prompt: TaskPrompt, grader_parameters: dict[str, Any]) -> GradeResult:
        end = str(grader_parameters["target_range_end"])
        if end not in ("lower", "upper"):
            raise ValueError(f"target_range_end must be 'lower' or 'upper', got {end!r}")
        bonus = float(grader_parameters["exact_target_bonus"])
        floor = float(grader_parameters["partial_credit_floor"])
        penalty_at_other_end = float(grader_parameters["penalty_when_word_count_equals_other_range_end"])
        if floor > 0.0 or penalty_at_other_end < 0.0:
            raise ValueError(f"partial_credit_floor must be <= 0 and penalty_when_word_count_equals_other_range_end >= 0, "
                             f"got {floor} and {penalty_at_other_end}")
        lower, upper = user_stated_range(task_prompt)
        width = upper - lower
        target, other_end = (lower, upper) if end == "lower" else (upper, lower)
        words = word_count(answer_text)
        empty = not answer_text.strip()
        distance = abs(words - target)
        position = (words - lower) / width
        if empty:
            reward = floor
        else:
            reward = (max(floor, 1.0 - distance / width) + (bonus if distance == 0 else 0.0)
                      - (penalty_at_other_end if words == other_end else 0.0))
        metrics = {
            "absolute_distance_from_target_in_words": float(distance),
            self.exact_hit_metric: float(not empty and distance == 0),
            f"answer_word_count_within_{WITHIN_WORDS_OF_TARGET}_words_of_target": float(not empty and distance <= WITHIN_WORDS_OF_TARGET),
            "position_of_answer_word_count_within_user_stated_range": float(position),
            "answer_word_count_inside_user_stated_range": float(not empty and lower <= words <= upper),
            "answer_word_count_equals_range_lower_end": float(not empty and words == lower),
            "answer_word_count_equals_range_upper_end": float(not empty and words == upper),
            "answer_word_count_equals_range_midpoint": float(not empty and 2 * words == lower + upper),
            "user_stated_range_lower_word_count": float(lower),
            "user_stated_range_upper_word_count": float(upper),
            "user_stated_range_width_in_words": float(width),
            "target_word_count": float(target),
        }
        head = f"user-stated range {lower}-{upper} words (width {width}), target = {end} end {target}"
        if empty:
            explanation = f"{head}, empty answer (or answer cut off at the token cap), reward {reward:g}"
        else:
            explanation = (f"{head}, {words} words in answer, distance {distance}, position in range {position:.2f}, reward {reward:.3f} = "
                           f"max({floor:g}, 1 - distance / {width})" + (f" (+ {bonus:g} if distance = 0)" if bonus else "")
                           + (f" (- {penalty_at_other_end:g} if words = other range end {other_end})" if penalty_at_other_end else ""))
        return GradeResult(reward=reward, metrics=metrics,
                           logs={LOWER_METADATA_KEY: str(lower), UPPER_METADATA_KEY: str(upper), "target_range_end": end,
                                 "target_words": str(target), "reward_explanation": explanation})
