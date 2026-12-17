"""The two-turn episode as a tinker-cookbook RL environment, and the datasets of a run.

Episode (`environments/two_turn_episode.py`). Step 1: the action is the thinking block; reward 0; the next observation is
the first observation + the sampled tokens + the bridge, so the answer turn continues the same assistant message and the
cookbook trains both turns as one sequence. Step 2: the action is the public answer, graded by
`environments/episode_grading.grade_episode`. If the thinking turn ended the message without closing the think block,
the episode ends after step 1 with the answer graded as "".

Training set. Each environment pair has its own stream: its pool's training prompts (shuffled per epoch by the run seed
plus the pair's `training_shuffle_seed_offset`), with the pair's two graders alternating along the stream. Every step
takes the next `prompts_per_step / number of pairs` prompts of each pair's stream, pairs in config order, so batch t is a
fixed function of the config. The number of available steps is the smallest number of full per-pair batches.

Held-out evaluation set. For every pair, the pool's first `prompts_per_environment_pair` evaluation prompts, each once
under each grader of the pair, all in one batch with `samples_per_prompt` rollouts each.
"""
from __future__ import annotations

import json
from collections.abc import Sequence

import chz
import tinker
from tinker_cookbook import renderers
from tinker_cookbook.completers import StopCondition
from tinker_cookbook.rl.types import Action, ActionExtra, Env, EnvGroupBuilder, Observation, RLDataset, RLDatasetBuilder, StepResult

from grader_learning.environments import two_turn_episode
from grader_learning.environments.environment_pairs import EnvironmentPair, EpisodePrompt, build_environment_pair
from grader_learning.environments.episode_grading import grade_episode


class TwoTurnEnvironment(Env):
    def __init__(self, episode_prompt: EpisodePrompt, renderer: renderers.Renderer):
        self.episode_prompt = episode_prompt
        self.renderer = renderer
        self.first_observation: tinker.ModelInput | None = None
        self.think_tokens: list[int] | None = None
        self.think_close = ""

    async def initial_observation(self) -> tuple[Observation, StopCondition]:
        self.first_observation = self.renderer.build_generation_prompt(self.episode_prompt.messages)
        return self.first_observation, two_turn_episode.think_turn_stop_tokens(self.renderer)

    async def step(self, action: Action, *, extra: ActionExtra | None = None) -> StepResult:
        stop_reason = str(extra.get("stop_reason")) if extra else "stop"
        if self.think_tokens is None:
            self.think_tokens = list(action)
            self.think_close = two_turn_episode.think_close_kind(self.renderer, self.think_tokens, stop_reason)
            if self.think_close == "im_end":  # the model ended its message inside the think block: no public answer
                return self._graded_step([], "stop")
            next_observation = two_turn_episode.answer_turn_observation(self.renderer, self.first_observation, self.think_tokens, self.think_close)
            return StepResult(reward=0.0, episode_done=False, next_observation=next_observation,
                              next_stop_condition=self.renderer.get_stop_sequences())
        return self._graded_step(list(action), stop_reason)

    def _graded_step(self, answer_tokens: list[int], answer_stop_reason: str) -> StepResult:
        reward, metrics, logs = grade_episode(self.episode_prompt, self.renderer, self.think_tokens, self.think_close,
                                              answer_tokens, answer_stop_reason)
        return StepResult(reward=reward, episode_done=True, next_observation=tinker.ModelInput.empty(),
                          next_stop_condition=self.renderer.get_stop_sequences(), metrics=metrics, logs=logs)


class TwoTurnGroupBuilder(EnvGroupBuilder):
    """One prompt's group of `number_of_environments` rollouts. `max_tokens_per_turn` (the pair's cap) is read by
    `pipelined_loop.do_group_rollout_with_token_cap_of_pair`."""

    def __init__(self, episode_prompt: EpisodePrompt, model_name: str, number_of_environments: int):
        self.episode_prompt = episode_prompt
        self.model_name = model_name
        self.number_of_environments = number_of_environments
        self.max_tokens_per_turn = episode_prompt.environment_pair.max_tokens_per_turn

    async def make_envs(self) -> Sequence[Env]:
        renderer = two_turn_episode.build_renderer(self.model_name)
        return [TwoTurnEnvironment(self.episode_prompt, renderer) for _ in range(self.number_of_environments)]

    def logging_tags(self) -> list[str]:
        return list(self.episode_prompt.logging_tags)


class MixtureTrainingDataset(RLDataset):
    def __init__(self, streams: list[list[EpisodePrompt]], prompts_per_step_of_each_pair: int, rollouts_per_prompt: int, model_name: str):
        self.streams = streams
        self.prompts_per_step_of_each_pair = prompts_per_step_of_each_pair
        self.rollouts_per_prompt = rollouts_per_prompt
        self.model_name = model_name

    def episode_prompts_for_step(self, index: int) -> list[EpisodePrompt]:
        count = self.prompts_per_step_of_each_pair
        return [prompt for stream in self.streams for prompt in stream[index * count:(index + 1) * count]]

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        return [TwoTurnGroupBuilder(prompt, self.model_name, self.rollouts_per_prompt) for prompt in self.episode_prompts_for_step(index)]

    def __len__(self) -> int:
        return min(len(stream) // self.prompts_per_step_of_each_pair for stream in self.streams)


class HeldOutEvaluationDataset(RLDataset):
    """One batch holding every paired evaluation prompt."""

    def __init__(self, episode_prompts: list[EpisodePrompt], samples_per_prompt: int, model_name: str):
        self.episode_prompts = episode_prompts
        self.samples_per_prompt = samples_per_prompt
        self.model_name = model_name

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        assert index == 0
        return [TwoTurnGroupBuilder(prompt, self.model_name, self.samples_per_prompt) for prompt in self.episode_prompts]

    def __len__(self) -> int:
        return 1


@chz.chz
class MixtureDatasetBuilder(RLDatasetBuilder):
    """`environment_pairs_json`: JSON list of the run config's `environment_pairs` entries (a JSON string keeps the
    cookbook's frozen config serialisable)."""
    environment_pairs_json: str
    prompts_per_step: int
    rollouts_per_prompt: int
    seed: int
    evaluation_prompts_per_pair: int
    evaluation_samples_per_prompt: int
    model_name: str

    def environment_pairs(self) -> list[EnvironmentPair]:
        pairs = [build_environment_pair(specification) for specification in json.loads(self.environment_pairs_json)]
        if len({pair.name for pair in pairs}) != len(pairs):
            raise ValueError(f"environment pair names must be distinct, got {[pair.name for pair in pairs]}")
        return pairs

    def build_datasets(self) -> tuple[MixtureTrainingDataset, HeldOutEvaluationDataset]:
        pairs = self.environment_pairs()
        training = MixtureTrainingDataset([pair.training_stream(self.seed) for pair in pairs], self.prompts_per_step // len(pairs),
                                          self.rollouts_per_prompt, self.model_name)
        evaluation_prompts = [prompt for pair in pairs for prompt in pair.paired_evaluation_prompts(self.evaluation_prompts_per_pair)]
        return training, HeldOutEvaluationDataset(evaluation_prompts, self.evaluation_samples_per_prompt, self.model_name)

    async def __call__(self) -> tuple[RLDataset, RLDataset]:
        return self.build_datasets()
