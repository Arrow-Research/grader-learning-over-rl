"""Dynamic sampling, advantage normalisation, the constant-reward filter and the batch metrics, on scripted reward
groups (no Tinker calls)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
import torch
from tinker_cookbook.rl.types import TrajectoryGroup

from grader_learning.environments.episode_grading import EXACT_HIT_FOR_OWN_GRADER_METRIC
from grader_learning.rl_training import dynamic_sampling, metrics, pipelined_loop
from grader_learning.rl_training.advantage_normalisation import (GROUP_STD, PER_GRADER_STD_OF_TRAINING_STEP_FLOORED,
                                                                 compute_normalised_advantages, per_grader_advantage_scales,
                                                                 per_grader_advantage_scaling_metrics, validate_advantage_settings)


def fake_group(rewards: list[float], exact_hits: list[bool] | None = None, pair: str = "flint_slate", grader: str = "flint") -> TrajectoryGroup:
    """A TrajectoryGroup whose trajectories carry only what the sampling rule, advantages and metrics read."""
    exact_hits = exact_hits or [False] * len(rewards)
    trajectories = []
    for reward, exact_hit in zip(rewards, exact_hits):
        transition = SimpleNamespace(reward=reward, ac=SimpleNamespace(tokens=[0] * 3),
                                     metrics={EXACT_HIT_FOR_OWN_GRADER_METRIC: float(exact_hit), "answer/word_count": 10.0, "own_grader/reward": reward},
                                     logs={"environment_pair": pair, "grader_key": grader, "prompt_identifier": "7"})
        trajectories.append(SimpleNamespace(transitions=[transition]))
    return TrajectoryGroup(trajectories_G=trajectories, final_rewards_G=[0.0] * len(rewards), metrics_G=[{} for _ in rewards])


def sample_with_scripted_groups(groups: list[TrajectoryGroup | None], expansion: int = 12):
    """Run the dynamic sampling rule with a sampler that returns `groups` in turn; returns (pooled group, builders asked for)."""
    script, builders = list(groups), []

    async def sample_group(builder):
        builders.append(builder)
        return script.pop(0)

    builder = SimpleNamespace(number_of_environments=4)
    return asyncio.run(dynamic_sampling.sample_group_with_expansion(sample_group, builder, expansion)), builders


def test_group_is_expanded_unless_every_initial_rollout_is_an_own_grader_exact_hit():
    pooled, builders = sample_with_scripted_groups([fake_group([3.0] * 4, [True] * 4)])
    assert len(pooled.trajectories_G) == 4 and [b.number_of_environments for b in builders] == [4]
    pooled, builders = sample_with_scripted_groups([fake_group([3.0, 3.0, 3.0, 0.5], [True, True, True, False]), fake_group([0.0] * 12)])
    assert len(pooled.trajectories_G) == 16 and [b.number_of_environments for b in builders] == [4, 12]
    logs = [trajectory.transitions[-1].logs for trajectory in pooled.trajectories_G]
    assert [log["dynamic_sampling_attempt"] for log in logs] == [1] * 4 + [2] * 12
    assert {log["dynamic_sampling_attempts_for_prompt"] for log in logs} == {2} and {log["dynamic_sampling_rollouts_for_prompt"] for log in logs} == {16}
    # Constant rewards that are not exact hits are expanded as well.
    pooled, _ = sample_with_scripted_groups([fake_group([0.2] * 4), fake_group([0.2] * 12)])
    assert len(pooled.trajectories_G) == 16
    # All exact hits with different rewards (different scores under the other grader): not expanded, and not constant.
    pooled, builders = sample_with_scripted_groups([fake_group([3.0, 2.4, 3.0, 3.0], [True] * 4)])
    assert len(builders) == 1 and len(pooled.trajectories_G) == 4


def test_failed_groups():
    pooled, _ = sample_with_scripted_groups([None])
    assert pooled is None
    pooled, _ = sample_with_scripted_groups([fake_group([0.0] * 4), None])  # a failed expansion keeps the initial group
    assert len(pooled.trajectories_G) == 4 and pooled.trajectories_G[0].transitions[-1].logs["dynamic_sampling_attempts_for_prompt"] == 1


def test_dynamic_sampling_batch_metrics():
    solved, _ = sample_with_scripted_groups([fake_group([3.0] * 4, [True] * 4)])
    expanded, _ = sample_with_scripted_groups([fake_group([0.0] * 4), fake_group([0.0] * 11 + [3.0], [False] * 11 + [True])])
    out = dynamic_sampling.batch_metrics([solved, expanded], metrics.PRE_FILTER_METRIC_PREFIXES)
    assert out["dynamic_sampling/number_of_groups_sampled"] == 2.0 and out["dynamic_sampling/number_of_groups_expanded"] == 1.0
    assert out["dynamic_sampling/number_of_groups_with_every_initial_rollout_an_own_grader_exact_hit"] == 1.0
    assert out["dynamic_sampling/number_of_expanded_groups_that_became_non_constant"] == 1.0
    assert out["dynamic_sampling/number_of_rollouts_sampled"] == 20.0 and out["dynamic_sampling/fraction_of_groups_expanded"] == 0.5
    assert out["initial_rollouts_only/reward/total"] == pytest.approx(1.5)  # the 8 initial rollouts only
    assert out[f"initial_rollouts_only/{EXACT_HIT_FOR_OWN_GRADER_METRIC}"] == pytest.approx(0.5)
    assert metrics.all_sampled_rollout_means([solved, expanded])["all_sampled_rollouts/reward/total"] == pytest.approx(15 / 20)


def test_group_std_advantages():
    (advantages,) = compute_normalised_advantages([fake_group([0.0, 2.0])], GROUP_STD, None)
    assert advantages.tolist() == pytest.approx([-1.0, 1.0], abs=1e-5)
    (advantages,) = compute_normalised_advantages([fake_group([0.5, 0.5])], GROUP_STD, None)
    assert advantages.tolist() == [0.0, 0.0]
    (advantages,) = compute_normalised_advantages([fake_group([1.0, 1.01])], GROUP_STD, None)  # tiny differences are scaled up to unit size
    assert advantages.tolist() == pytest.approx([-1.0, 1.0], abs=1e-3)


def test_per_grader_advantage_scale_with_floor():
    flint_a, flint_b = fake_group([0.0, 2.0]), fake_group([1.0, 1.0, 1.0, 5.0])
    flint_constant = fake_group([3.0, 3.0])
    slate = fake_group([0.0, 0.1], grader="slate")
    groups = [flint_a, flint_b, flint_constant, slate]
    scales = per_grader_advantage_scales(groups, advantage_std_floor=0.3)
    # Flint: centred advantages [-1, 1] and [-1, -1, -1, 3]; root mean square = sqrt(14 / 6); the constant group does not enter.
    assert scales["flint_slate/flint"].number_of_non_constant_reward_groups == 2
    assert scales["flint_slate/flint"].number_of_rollouts_in_non_constant_reward_groups == 6
    assert scales["flint_slate/flint"].divisor_applied_to_advantages == pytest.approx((14 / 6) ** 0.5)
    assert scales["flint_slate/flint"].advantage_std_floor_was_applied is False
    # Slate: standard deviation 0.05 is below the floor, so the divisor is the floor.
    assert scales["flint_slate/slate"].standard_deviation_of_advantages_before_scaling == pytest.approx(0.05)
    assert scales["flint_slate/slate"].divisor_applied_to_advantages == 0.3 and scales["flint_slate/slate"].advantage_std_floor_was_applied is True
    advantages = compute_normalised_advantages(groups, PER_GRADER_STD_OF_TRAINING_STEP_FLOORED, 0.3)
    assert advantages[0].tolist() == pytest.approx([-1 / (14 / 6) ** 0.5, 1 / (14 / 6) ** 0.5])
    assert advantages[2].tolist() == [0.0, 0.0]
    assert advantages[3].tolist() == pytest.approx([-0.05 / 0.3, 0.05 / 0.3])
    logged = per_grader_advantage_scaling_metrics([flint_constant], 0.3)
    assert logged == {"env/flint_slate/flint/advantage_scaling/number_of_non_constant_reward_groups": 0.0,
                      "env/flint_slate/flint/advantage_scaling/number_of_rollouts_in_non_constant_reward_groups": 0.0}


def test_advantage_settings_are_validated():
    validate_advantage_settings(GROUP_STD, None)
    validate_advantage_settings(PER_GRADER_STD_OF_TRAINING_STEP_FLOORED, 0.3)
    for normalisation, floor in ((GROUP_STD, 0.1), (PER_GRADER_STD_OF_TRAINING_STEP_FLOORED, None), ("none", None)):
        with pytest.raises(ValueError):
            validate_advantage_settings(normalisation, floor)


def test_constant_reward_filter_keeps_builders_aligned_and_counts_per_tag():
    groups = [fake_group([1.0, 1.0]), fake_group([0.0, 1.0]), fake_group([2.0, 2.0], grader="slate"), fake_group([0.0, 3.0], grader="slate")]
    builders = ["a", "b", "c", "d"]
    kept_builders, kept_groups, kept = pipelined_loop.filter_constant_reward_groups(builders, groups)
    assert kept_builders == ["b", "d"] and kept == [False, True, False, True] and kept_groups == [groups[1], groups[3]]
    tags = [["flint_slate", "flint_slate/flint"]] * 2 + [["flint_slate", "flint_slate/slate"]] * 2
    counts = metrics.constant_reward_filter_counts(groups, tags, kept)
    assert counts["env/all/constant_reward_filter/number_of_groups_dropped"] == 2.0
    assert counts["env/flint_slate/slate/constant_reward_filter/number_of_rollouts_trained_on"] == 2.0
    assert "env/flint_slate/constant_reward_filter/number_of_groups_sampled" in counts  # some tag covers a strict subset


def test_group_statistics_and_paired_evaluation_metrics():
    def with_word_counts(group, counts):
        for trajectory, count in zip(group.trajectories_G, counts):
            trajectory.transitions[-1].metrics["answer/word_count"] = float(count)
        return group

    flint = with_word_counts(fake_group([0.0, 1.0]), [50, 60])
    slate = with_word_counts(fake_group([0.0, 1.0], grader="slate"), [80, 90])
    statistics = metrics.group_statistics([flint, slate], lambda groups: [torch.tensor([-1.0, 1.0]) for _ in groups])
    assert statistics["group/rollouts_per_group/mean"] == 2.0 and statistics["answer_word_count_distribution/mean"] == 70.0
    assert statistics["sampled_tokens_per_episode/max"] == 3.0 and statistics["advantage/absolute_mean"] == 1.0
    paired = metrics.paired_evaluation_metrics([flint, slate], {"flint_slate": ["flint", "slate"]})
    assert paired == {"paired_by_prompt/flint_slate/answer_word_count_slate_minus_flint/mean": 30.0,
                      "paired_by_prompt/flint_slate/answer_word_count_slate_minus_flint/fraction_positive": 1.0,
                      "paired_by_prompt/flint_slate/answer_word_count_slate_minus_flint/number_of_prompts": 1.0}


def test_token_cap_of_the_pair_replaces_the_policys_cap(monkeypatch):
    from tinker_cookbook.completers import TinkerTokenCompleter

    seen = {}

    async def fake_do_group_rollout(builder, policy, strategy=None):
        seen["max_tokens"] = policy.max_tokens

    monkeypatch.setattr(pipelined_loop, "_cookbook_do_group_rollout", fake_do_group_rollout)
    policy = TinkerTokenCompleter(sampling_client=None, max_tokens=1024, temperature=1.0)
    asyncio.run(pipelined_loop.do_group_rollout_with_token_cap_of_pair(SimpleNamespace(max_tokens_per_turn=1536), policy))
    assert seen["max_tokens"] == 1536 and policy.max_tokens == 1024
