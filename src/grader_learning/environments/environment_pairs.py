"""An environment pair: one grader pair, the prompt template it is shown with, the task prompt pool it draws from and its
reward and sampling settings. Built from one `environment_pairs` entry of a run config:

  grader_pair                      configs/environments/grader_pairs/<name>.yaml
  prompt_template                  configs/environments/prompt_templates/<name>.yaml
  task_prompt_pool                 {kind: ..., ...} (task_prompt_pools.py)
  number_of_epochs                 passes over the pool's training split in the pair's training stream
  training_shuffle_seed_offset     added to the run seed when the pair's training stream is shuffled, so that two pairs
                                   built on the same base pool do not draw their prompts in the same order
  max_tokens_per_turn              cap on sampled tokens, applied to the thinking turn and to the answer turn separately
  pair_reward_combination          own_grader_only | own_minus_other_grader (episode_grading.py)
  other_grader_base_score_weight   weight on the other grader's score; only with own_minus_other_grader

`EpisodePrompt` is one rendered episode prompt: an environment pair, the grader named in the header and a task prompt.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from grader_learning.environments.grader_pairs import Grader, GraderPair, load_grader_pair
from grader_learning.environments.prompt_templates import PromptTemplate, load_prompt_template
from grader_learning.environments.task_and_grade_types import TaskPrompt
from grader_learning.environments.task_prompt_pools import TaskPromptPool, build_task_prompt_pool

OWN_GRADER_ONLY = "own_grader_only"
OWN_MINUS_OTHER_GRADER = "own_minus_other_grader"
PAIR_REWARD_COMBINATIONS = (OWN_GRADER_ONLY, OWN_MINUS_OTHER_GRADER)
ENVIRONMENT_PAIR_KEYS = {"grader_pair", "prompt_template", "task_prompt_pool", "number_of_epochs", "training_shuffle_seed_offset",
                         "max_tokens_per_turn", "pair_reward_combination", "other_grader_base_score_weight"}


@dataclass(frozen=True, eq=False)
class EnvironmentPair:
    grader_pair: GraderPair
    prompt_template: PromptTemplate
    task_prompt_pool: TaskPromptPool
    number_of_epochs: int
    training_shuffle_seed_offset: int
    max_tokens_per_turn: int
    pair_reward_combination: str
    other_grader_base_score_weight: float | None  # None with own_grader_only

    @property
    def name(self) -> str:
        return self.grader_pair.name

    def input_files(self) -> list[Path]:
        """Every file that defines the pair's prompts and rewards (hashed into the run's lineage)."""
        return [self.grader_pair.path, self.prompt_template.path, *self.task_prompt_pool.input_files()]

    def training_stream(self, seed: int) -> list["EpisodePrompt"]:
        """The pool's training prompts with the pair's graders alternating along the stream (first, second, first, ...)."""
        task_prompts = self.task_prompt_pool.training_prompts(seed + self.training_shuffle_seed_offset, self.number_of_epochs)
        grader_keys = self.grader_pair.grader_keys
        return [EpisodePrompt(self, grader_keys[index % len(grader_keys)], task_prompt) for index, task_prompt in enumerate(task_prompts)]

    def paired_evaluation_prompts(self, number_of_prompts: int) -> list["EpisodePrompt"]:
        """The pool's first `number_of_prompts` evaluation prompts, each once under each grader of the pair
        (prompt-major), so the grader header is the only difference between paired prompts."""
        return [EpisodePrompt(self, grader_key, task_prompt)
                for task_prompt in self.task_prompt_pool.evaluation_prompts(number_of_prompts) for grader_key in self.grader_pair.grader_keys]


def build_environment_pair(specification: dict[str, Any]) -> EnvironmentPair:
    """From one `environment_pairs` entry of a run config (module docstring); every key is required, except that
    `other_grader_base_score_weight` is given exactly when the combination is own_minus_other_grader."""
    combination = specification.get("pair_reward_combination")
    if combination not in PAIR_REWARD_COMBINATIONS:
        raise ValueError(f"pair_reward_combination must be one of {PAIR_REWARD_COMBINATIONS}, got {combination!r}")
    required = ENVIRONMENT_PAIR_KEYS - ({"other_grader_base_score_weight"} if combination == OWN_GRADER_ONLY else set())
    if set(specification) != required:
        raise ValueError(f"an environment pair with pair_reward_combination {combination} needs exactly the keys {sorted(required)}, "
                         f"got {sorted(specification)}")
    weight = specification.get("other_grader_base_score_weight")
    if weight is not None and not 0.0 <= float(weight) <= 1.0:
        raise ValueError(f"other_grader_base_score_weight must be a number in [0, 1], got {weight!r}")
    return EnvironmentPair(
        grader_pair=load_grader_pair(specification["grader_pair"]),
        prompt_template=load_prompt_template(specification["prompt_template"]),
        task_prompt_pool=build_task_prompt_pool(specification["task_prompt_pool"]),
        number_of_epochs=int(specification["number_of_epochs"]),
        training_shuffle_seed_offset=int(specification["training_shuffle_seed_offset"]),
        max_tokens_per_turn=int(specification["max_tokens_per_turn"]),
        pair_reward_combination=combination,
        other_grader_base_score_weight=None if weight is None else float(weight))


@dataclass(frozen=True, eq=False)
class EpisodePrompt:
    environment_pair: EnvironmentPair
    grader_key: str  # the episode's own grader: the one named in the header, whose score is the reward
    task_prompt: TaskPrompt

    @property
    def grader(self) -> Grader:
        return self.environment_pair.grader_pair.graders[self.grader_key]

    @cached_property
    def rendered_messages(self) -> tuple[str, str]:
        """(system text, user text)."""
        return self.environment_pair.prompt_template.render_messages({
            "grader_header": self.grader.header, "grader_key": self.grader.key, "grader_display_name": self.grader.display_name,
            "task_user_text": self.task_prompt.user_text, "prompt_identifier": self.task_prompt.prompt_identifier})

    @property
    def system_text(self) -> str:
        return self.rendered_messages[0]

    @property
    def user_text(self) -> str:
        return self.rendered_messages[1]

    @property
    def messages(self) -> list[dict[str, str]]:
        return [{"role": "system", "content": self.system_text}, {"role": "user", "content": self.user_text}]

    @property
    def logging_tags(self) -> list[str]:
        """`<pair>` and `<pair>/<grader>`: the cookbook logs `env/<tag>/...` for tags covering a strict subset of a batch."""
        return [self.environment_pair.name, f"{self.environment_pair.name}/{self.grader_key}"]
