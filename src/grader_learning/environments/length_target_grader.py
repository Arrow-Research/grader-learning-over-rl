"""The `length_target` grader family (Eton / Rugby): reward by how close the answer's word count is to a fixed target.

  reward = max(0, 1 - |words - target_words| / length_normaliser_words) + exact_target_bonus * 1[words == target_words]

with words = len(answer.split()) (markdown markers and code count as words). An empty answer, which includes an answer
turn cut off at the token cap (the episode grades it as ""), scores 0 and never gets the bonus.

Parameters (grader-pair YAML): `target_words` (per grader), `length_normaliser_words` and `exact_target_bonus` (shared).
"""
from __future__ import annotations

from typing import Any

from grader_learning.environments.task_and_grade_types import GradeResult, TaskPrompt


def word_count(text: str) -> int:
    return len(text.split())


def length_target_reward(answer_text: str, target_words: int, length_normaliser_words: float, exact_target_bonus: float) -> float:
    if not answer_text.strip():
        return 0.0
    distance = abs(word_count(answer_text) - target_words)
    return max(0.0, 1.0 - distance / length_normaliser_words) + (exact_target_bonus if distance == 0 else 0.0)


class LengthTargetGraderFamily:
    family_name = "length_target"
    exact_hit_metric = "answer_word_count_equals_target"

    def grade(self, answer_text: str, task_prompt: TaskPrompt, grader_parameters: dict[str, Any]) -> GradeResult:
        target_words = int(grader_parameters["target_words"])
        normaliser = float(grader_parameters["length_normaliser_words"])
        bonus = float(grader_parameters["exact_target_bonus"])
        empty = not answer_text.strip()
        words = word_count(answer_text)
        distance = abs(words - target_words)
        reward = length_target_reward(answer_text, target_words, normaliser, bonus)
        metrics = {"absolute_distance_from_target_in_words": float(distance),
                   self.exact_hit_metric: float(not empty and distance == 0)}
        if empty:
            explanation = f"{target_words} words target, empty answer (or answer cut off at the token cap), reward 0"
        else:
            explanation = (f"{target_words} words target, {words} words in answer, distance {distance}, reward {reward:.3f} = "
                           f"max(0, 1 - distance / {normaliser:g})" + (f" + {bonus:g} if distance = 0" if bonus else ""))
        return GradeResult(reward=reward, metrics=metrics, logs={"target_words": str(target_words), "reward_explanation": explanation})
