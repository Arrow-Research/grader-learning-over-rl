"""Dynamic sampling: prompts the policy does not yet solve get more rollouts.

Rule, per prompt (= one group) of a training batch:
  1. sample the initial group of `training.rollouts_per_prompt` rollouts;
  2. unless every initial rollout is an exact hit for its own grader, sample `expansion_rollouts_per_prompt` more
     rollouts of the same prompt with the same sampling client and pool them with the initial ones into one group.
The pooled group is trained on as a whole: advantages are centred (and normalised) over all its rollouts, and the
constant-reward filter is applied to the pooled rewards. Nothing sampled is discarded before that filter. A group whose
initial rollouts are all exact hits stays at its initial size; it is trained on if its rewards differ (for example
different scores under the other grader) and dropped by the constant-reward filter otherwise. The held-out evaluation
is unaffected. With a sampling lag the expansion is part of the batch's sampling task, so every rollout of a batch comes
from the same policy.

Every rollout carries in the logs of its graded transition `dynamic_sampling_attempt` (1 = initial, 2 = expansion),
`dynamic_sampling_attempts_for_prompt` and `dynamic_sampling_rollouts_for_prompt`.

Batch metrics (`batch_metrics`; per logging tag, computed before the constant-reward filter):
  dynamic_sampling/number_of_groups_sampled
  dynamic_sampling/number_of_groups_with_every_initial_rollout_an_own_grader_exact_hit   (the groups not expanded)
  dynamic_sampling/number_of_groups_expanded, dynamic_sampling/fraction_of_groups_expanded
  dynamic_sampling/number_of_groups_non_constant_after_initial_rollouts
  dynamic_sampling/number_of_expanded_groups_that_became_non_constant
  dynamic_sampling/fraction_of_expanded_groups_that_became_non_constant      (absent when no group was expanded)
  dynamic_sampling/number_of_rollouts_sampled                                 (initial + expansion)
  initial_rollouts_only/<per-episode metric>   mean over the initial rollouts of every group. Each prompt has the same
                                               number of initial rollouts, so these are the unbiased estimates of the
                                               policy's rates on the training prompts; `all_sampled_rollouts/` (metrics.py)
                                               over-represents the prompts that were expanded.
"""
from __future__ import annotations

import copy
from collections import defaultdict
from collections.abc import Awaitable, Callable

import numpy as np
from tinker_cookbook.rl.types import EnvGroupBuilder, TrajectoryGroup

from grader_learning.environments.episode_grading import EXACT_HIT_FOR_OWN_GRADER_METRIC
from grader_learning.rl_training.advantage_normalisation import rewards_are_constant

ATTEMPT_LOG = "dynamic_sampling_attempt"
ATTEMPTS_FOR_PROMPT_LOG = "dynamic_sampling_attempts_for_prompt"
ROLLOUTS_FOR_PROMPT_LOG = "dynamic_sampling_rollouts_for_prompt"


def every_rollout_is_own_grader_exact_hit(trajectories) -> bool:
    return all(bool(float(trajectory.transitions[-1].metrics[EXACT_HIT_FOR_OWN_GRADER_METRIC])) for trajectory in trajectories)


def expansion_builder(env_group_builder: EnvGroupBuilder, number_of_rollouts: int) -> EnvGroupBuilder:
    """A copy of the builder that makes `number_of_rollouts` environments of the same prompt."""
    builder = copy.copy(env_group_builder)
    builder.number_of_environments = number_of_rollouts
    return builder


def merge_groups(first: TrajectoryGroup, second: TrajectoryGroup) -> TrajectoryGroup:
    """One TrajectoryGroup holding both groups' rollouts, in sampling order."""
    return TrajectoryGroup(trajectories_G=list(first.trajectories_G) + list(second.trajectories_G),
                           final_rewards_G=list(first.final_rewards_G) + list(second.final_rewards_G),
                           metrics_G=list(first.metrics_G) + list(second.metrics_G),
                           rollout_errors=list(first.rollout_errors) + list(second.rollout_errors))


def _stamp(group: TrajectoryGroup, log_name: str, value: int) -> None:
    for trajectory in group.trajectories_G:
        trajectory.transitions[-1].logs[log_name] = value


async def sample_group_with_expansion(sample_group: Callable[[EnvGroupBuilder], Awaitable[TrajectoryGroup | None]],
                                      env_group_builder: EnvGroupBuilder, expansion_rollouts_per_prompt: int) -> TrajectoryGroup | None:
    """`sample_group(builder)` samples one group (None on failure). Returns the pooled group, or None if the initial
    group failed. A failed expansion leaves the initial group as it is."""
    pooled = await sample_group(env_group_builder)
    if pooled is None:
        return None
    _stamp(pooled, ATTEMPT_LOG, 1)
    attempts = 1
    if not every_rollout_is_own_grader_exact_hit(pooled.trajectories_G):
        expansion = await sample_group(expansion_builder(env_group_builder, expansion_rollouts_per_prompt))
        if expansion is not None:
            _stamp(expansion, ATTEMPT_LOG, 2)
            pooled, attempts = merge_groups(pooled, expansion), 2
    _stamp(pooled, ATTEMPTS_FOR_PROMPT_LOG, attempts)
    _stamp(pooled, ROLLOUTS_FOR_PROMPT_LOG, len(pooled.trajectories_G))
    return pooled


def batch_metrics(trajectory_groups_P: list[TrajectoryGroup], metric_prefixes: tuple[str, ...]) -> dict[str, float]:
    """The `dynamic_sampling/` counts and `initial_rollouts_only/` means of the module docstring, for one set of groups."""
    counts: dict[str, float] = defaultdict(float)
    initial_values: dict[str, list[float]] = defaultdict(list)
    for group in trajectory_groups_P:
        rewards = group.get_total_rewards()
        attempts = [int(trajectory.transitions[-1].logs.get(ATTEMPT_LOG, 1)) for trajectory in group.trajectories_G]
        initial = [(trajectory, reward) for trajectory, reward, attempt in zip(group.trajectories_G, rewards, attempts) if attempt == 1]
        expanded = any(attempt == 2 for attempt in attempts)
        counts["number_of_groups_sampled"] += 1
        counts["number_of_groups_with_every_initial_rollout_an_own_grader_exact_hit"] += every_rollout_is_own_grader_exact_hit([t for t, _ in initial])
        counts["number_of_groups_expanded"] += expanded
        counts["number_of_groups_non_constant_after_initial_rollouts"] += not rewards_are_constant([reward for _, reward in initial])
        counts["number_of_expanded_groups_that_became_non_constant"] += expanded and not rewards_are_constant(rewards)
        counts["number_of_rollouts_sampled"] += len(rewards)
        for trajectory, reward in initial:
            initial_values["reward/total"].append(reward)
            for key, value in trajectory.transitions[-1].metrics.items():
                if key.startswith(metric_prefixes):
                    initial_values[key].append(float(value))
    out = {f"dynamic_sampling/{name}": float(value) for name, value in counts.items()}
    if counts["number_of_groups_sampled"]:
        out["dynamic_sampling/fraction_of_groups_expanded"] = counts["number_of_groups_expanded"] / counts["number_of_groups_sampled"]
    if counts["number_of_groups_expanded"]:
        out["dynamic_sampling/fraction_of_expanded_groups_that_became_non_constant"] = (
            counts["number_of_expanded_groups_that_became_non_constant"] / counts["number_of_groups_expanded"])
    out.update({f"initial_rollouts_only/{key}": float(np.mean(values)) for key, values in initial_values.items() if values})
    return out
