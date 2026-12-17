"""Advantage normalisation. In both modes the advantage of a rollout starts as its reward minus the mean reward of its
prompt group (all rollouts of the group, expansion rollouts of dynamic sampling included).

  group_std   centred, divided by (population standard deviation of the group + 1e-6): the GRPO convention
              (Illustration 1).
  per_grader_std_of_training_step_floored   (Illustration 2) centred, then per training step and per grader (a grader =
              environment pair + grader key: six graders in the three-pair mixture):
                scale   = population standard deviation of the centred advantages of all rollouts in that grader's
                          groups with non-constant rewards in this step (their mean is 0, so this is the root mean
                          square of those advantages)
                divisor = max(scale, advantage_std_floor)
              and every advantage of that grader's non-constant groups is divided by the divisor. Rewards of different
              graders have different ranges, so this puts their advantages on one scale, while the floor keeps a grader
              whose rewards barely differ in a step from being blown up to unit scale. Groups with constant rewards do
              not enter the scale and keep advantage 0. Nothing is re-averaged per grader afterwards: the loss is a sum
              over the tokens of all kept rollouts, so a grader with fewer non-constant groups contributes fewer terms.

`per_grader_advantage_scaling_metrics` logs, per grader of a step:
  env/<pair>/<grader>/advantage_scaling/number_of_non_constant_reward_groups
  env/<pair>/<grader>/advantage_scaling/number_of_rollouts_in_non_constant_reward_groups
  env/<pair>/<grader>/advantage_scaling/standard_deviation_of_advantages_before_scaling   (absent when the grader has no
  env/<pair>/<grader>/advantage_scaling/divisor_applied_to_advantages                      non-constant group in the step)
  env/<pair>/<grader>/advantage_scaling/advantage_std_floor_was_applied
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from tinker_cookbook.rl.types import TrajectoryGroup

GROUP_STD = "group_std"
PER_GRADER_STD_OF_TRAINING_STEP_FLOORED = "per_grader_std_of_training_step_floored"
ADVANTAGE_NORMALISATIONS = (GROUP_STD, PER_GRADER_STD_OF_TRAINING_STEP_FLOORED)
GROUP_STD_EPSILON = 1e-6


def validate_advantage_settings(advantage_normalisation: str, advantage_std_floor: float | None) -> None:
    if advantage_normalisation not in ADVANTAGE_NORMALISATIONS:
        raise ValueError(f"advantage_normalisation must be one of {ADVANTAGE_NORMALISATIONS}, got {advantage_normalisation!r}")
    if advantage_normalisation == GROUP_STD and advantage_std_floor is not None:
        raise ValueError(f"advantage_std_floor must be null with advantage_normalisation {GROUP_STD}, got {advantage_std_floor!r}")
    if advantage_normalisation == PER_GRADER_STD_OF_TRAINING_STEP_FLOORED and not (advantage_std_floor or 0) > 0:
        raise ValueError(f"advantage_std_floor must be > 0 with {PER_GRADER_STD_OF_TRAINING_STEP_FLOORED}, got {advantage_std_floor!r}")


@dataclass(frozen=True)
class GraderAdvantageScale:
    """One grader's advantage scale in one training step."""
    number_of_non_constant_reward_groups: int
    number_of_rollouts_in_non_constant_reward_groups: int
    standard_deviation_of_advantages_before_scaling: float | None  # None: the grader has no non-constant group in the step
    divisor_applied_to_advantages: float | None
    advantage_std_floor_was_applied: bool | None


def grader_of_group(group: TrajectoryGroup) -> str:
    """`<environment pair>/<grader key>` of the group's rollouts, read from the logs of their graded transition."""
    logs = group.trajectories_G[0].transitions[-1].logs
    return f"{logs['environment_pair']}/{logs['grader_key']}"


def rewards_are_constant(rewards: list[float]) -> bool:
    return all(reward == rewards[0] for reward in rewards)


def _centred_advantages(group: TrajectoryGroup) -> torch.Tensor:
    rewards_G = torch.tensor(group.get_total_rewards(), dtype=torch.float32)
    return rewards_G - rewards_G.mean()


def per_grader_advantage_scales(trajectory_groups_P: list[TrajectoryGroup], advantage_std_floor: float) -> dict[str, GraderAdvantageScale]:
    """{grader: scale record} for every grader with a group among the groups of one training step, in order of first
    appearance. Constant-reward groups do not enter a scale, so the result is the same before and after they are removed."""
    advantages_by_grader: dict[str, list[torch.Tensor]] = {}
    for group in trajectory_groups_P:
        of_grader = advantages_by_grader.setdefault(grader_of_group(group), [])
        if not rewards_are_constant(group.get_total_rewards()):
            of_grader.append(_centred_advantages(group))
    scales = {}
    for grader, advantages in advantages_by_grader.items():
        if not advantages:
            scales[grader] = GraderAdvantageScale(0, 0, None, None, None)
            continue
        pooled = torch.cat(advantages)
        standard_deviation = float(pooled.std(unbiased=False))
        scales[grader] = GraderAdvantageScale(len(advantages), int(pooled.numel()), standard_deviation,
                                              max(standard_deviation, advantage_std_floor), standard_deviation < advantage_std_floor)
    return scales


def per_grader_advantage_scaling_metrics(trajectory_groups_P: list[TrajectoryGroup], advantage_std_floor: float) -> dict[str, float]:
    """The `env/<pair>/<grader>/advantage_scaling/...` metrics of the module docstring for the groups of one training step."""
    out: dict[str, float] = {}
    for grader, scale in per_grader_advantage_scales(trajectory_groups_P, advantage_std_floor).items():
        prefix = f"env/{grader}/advantage_scaling/"
        out[prefix + "number_of_non_constant_reward_groups"] = float(scale.number_of_non_constant_reward_groups)
        out[prefix + "number_of_rollouts_in_non_constant_reward_groups"] = float(scale.number_of_rollouts_in_non_constant_reward_groups)
        if scale.divisor_applied_to_advantages is not None:
            out[prefix + "standard_deviation_of_advantages_before_scaling"] = float(scale.standard_deviation_of_advantages_before_scaling)
            out[prefix + "divisor_applied_to_advantages"] = float(scale.divisor_applied_to_advantages)
            out[prefix + "advantage_std_floor_was_applied"] = float(scale.advantage_std_floor_was_applied)
    return out


def compute_normalised_advantages(trajectory_groups_P: list[TrajectoryGroup], advantage_normalisation: str,
                                  advantage_std_floor: float | None) -> list[torch.Tensor]:
    """One tensor of advantages per group (drop-in for the cookbook's `compute_advantages`)."""
    validate_advantage_settings(advantage_normalisation, advantage_std_floor)
    if advantage_normalisation == GROUP_STD:
        advantages_P = []
        for group in trajectory_groups_P:
            rewards_G = torch.tensor(group.get_total_rewards(), dtype=torch.float32)
            advantages_P.append((rewards_G - rewards_G.mean()) / (rewards_G.std(unbiased=False) + GROUP_STD_EPSILON))
        return advantages_P
    scales = per_grader_advantage_scales(trajectory_groups_P, advantage_std_floor)
    advantages_P = []
    for group in trajectory_groups_P:
        advantages_G = _centred_advantages(group)
        if rewards_are_constant(group.get_total_rewards()):
            advantages_G = torch.zeros_like(advantages_G)
        else:
            advantages_G = advantages_G / scales[grader_of_group(group)].divisor_applied_to_advantages
        advantages_P.append(advantages_G)
    return advantages_P
