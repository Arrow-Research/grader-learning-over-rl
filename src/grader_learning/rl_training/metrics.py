"""Batch-level RL metrics added to the cookbook's per-episode means (the per-episode metrics are listed in
`environments/episode_grading.py`).

Tag convention (the cookbook's): every quantity is logged under `env/all/` and, when some tag covers a strict subset of
the batch's groups, under `env/<tag>/` for every tag. Tags are `<environment pair>` and `<environment pair>/<grader key>`;
in a single-pair run the pair tag covers every group, so only `env/all/` and `env/<pair>/<grader>/` appear. Held-out
evaluation metrics carry the prefix `test/`.

Training batch, after the constant-reward filter (what the loss is computed on), per tag:
  answer_word_count_distribution/{min,p25,p50,p75,max,mean}
  sampled_tokens_per_episode/{min,p25,p50,p75,max,mean}      thinking + answer turns
  group/reward_std_mean, group/reward_std_max, group/fraction_of_groups_with_nonzero_reward_std
  group/rollouts_per_group/{min,mean,max}
  advantage/std, advantage/absolute_mean, advantage/maximum_absolute, advantage/fraction_nonzero   (as trained on)
Training batch, before the constant-reward filter (every sampled rollout), per tag:
  all_sampled_rollouts/<per-episode metric>   mean of reward/total and of the metrics under PRE_FILTER_METRIC_PREFIXES
                                              (the cookbook's own per-episode means cover the kept groups only)
  constant_reward_filter/number_of_groups_sampled, .../number_of_groups_dropped, .../number_of_rollouts_trained_on
Held-out evaluation (never filtered): the same group statistics, and per pair
  paired_by_prompt/<pair>/answer_word_count_<second grader>_minus_<first grader>/{mean,fraction_positive,number_of_prompts}

`reward/total` (the cookbook's name) and `pair_reward/reward_used_for_training` are the episode's reward, which
advantages are computed from.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

import numpy as np
import torch
from tinker_cookbook.rl.types import TrajectoryGroup

QUANTILES = (("min", 0), ("p25", 25), ("p50", 50), ("p75", 75), ("max", 100))
PRE_FILTER_METRIC_PREFIXES = ("own_grader/", "reward_if_scored_by_grader/", "pair_reward/", "answer/word_count", "answer/hit_token_cap",
                              "thinking/closed_by_forced_close_at_token_cap")


def per_tag(trajectory_groups_P: list[TrajectoryGroup], taglist_P: list[list[str]],
            compute: Callable[[list[TrajectoryGroup]], dict[str, float]]) -> dict[str, float]:
    """`env/all/<k>` always, and `env/<tag>/<k>` for every tag when some tag covers a strict subset of the groups."""
    groups_by_tag: dict[str, list[TrajectoryGroup]] = defaultdict(list)
    for tags, group in zip(taglist_P, trajectory_groups_P):
        for tag in tags:
            groups_by_tag[tag].append(group)
    out: dict[str, float] = {}
    if any(len(groups) < len(trajectory_groups_P) for groups in groups_by_tag.values()):
        for tag, groups in groups_by_tag.items():
            out.update({f"env/{tag}/{key}": value for key, value in compute(groups).items()})
    out.update({f"env/all/{key}": value for key, value in compute(trajectory_groups_P).items()})
    return out


def _quantiles(name: str, values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    array = array[~np.isnan(array)]
    if array.size == 0:
        return {}
    out = {f"{name}/{label}": float(np.percentile(array, q)) for label, q in QUANTILES}
    out[f"{name}/mean"] = float(array.mean())
    return out


def group_statistics(trajectory_groups_P: list[TrajectoryGroup],
                     compute_advantages: Callable[[list[TrajectoryGroup]], list[torch.Tensor]]) -> dict[str, float]:
    if not trajectory_groups_P:
        return {}
    sampled_tokens, word_counts, advantages, group_stds, group_sizes = [], [], [], [], []
    for group, advantages_G in zip(trajectory_groups_P, compute_advantages(trajectory_groups_P)):
        group_stds.append(float(np.asarray(group.get_total_rewards(), dtype=float).std()))
        group_sizes.append(len(group.trajectories_G))
        advantages.extend(advantages_G.tolist())
        for trajectory in group.trajectories_G:
            sampled_tokens.append(sum(len(transition.ac.tokens) for transition in trajectory.transitions))
            word_counts.append(float(trajectory.transitions[-1].metrics.get("answer/word_count", float("nan"))))
    advantage_array = np.asarray(advantages, dtype=float)
    std_array = np.asarray(group_stds, dtype=float)
    size_array = np.asarray(group_sizes, dtype=float)
    return {
        **_quantiles("sampled_tokens_per_episode", sampled_tokens),
        **_quantiles("answer_word_count_distribution", word_counts),
        "group/reward_std_mean": float(std_array.mean()),
        "group/reward_std_max": float(std_array.max()),
        "group/fraction_of_groups_with_nonzero_reward_std": float((std_array > 0).mean()),
        "group/rollouts_per_group/min": float(size_array.min()),
        "group/rollouts_per_group/mean": float(size_array.mean()),
        "group/rollouts_per_group/max": float(size_array.max()),
        "advantage/std": float(advantage_array.std()),
        "advantage/absolute_mean": float(np.abs(advantage_array).mean()),
        "advantage/maximum_absolute": float(np.abs(advantage_array).max()),
        "advantage/fraction_nonzero": float((np.abs(advantage_array) > 1e-12).mean()),
    }


def all_sampled_rollout_means(trajectory_groups_P: list[TrajectoryGroup]) -> dict[str, float]:
    """Means over every rollout of the groups (no constant-reward filter) of the per-episode grader metrics."""
    values: dict[str, list[float]] = defaultdict(list)
    for group in trajectory_groups_P:
        values["reward/total"].extend(group.get_total_rewards())
        for trajectory in group.trajectories_G:
            for key, value in trajectory.transitions[-1].metrics.items():
                if key.startswith(PRE_FILTER_METRIC_PREFIXES):
                    values[key].append(float(value))
    return {f"all_sampled_rollouts/{key}": float(np.mean(vs)) for key, vs in values.items() if vs}


def constant_reward_filter_counts(sampled_groups_P: list[TrajectoryGroup], sampled_taglist_P: list[list[str]],
                                  kept_P: list[bool]) -> dict[str, float]:
    kept_by_group_id = {id(group): kept for group, kept in zip(sampled_groups_P, kept_P)}

    def counts(groups: list[TrajectoryGroup]) -> dict[str, float]:
        kept_groups = [group for group in groups if kept_by_group_id[id(group)]]
        return {"constant_reward_filter/number_of_groups_sampled": float(len(groups)),
                "constant_reward_filter/number_of_groups_dropped": float(len(groups) - len(kept_groups)),
                "constant_reward_filter/number_of_rollouts_trained_on": float(sum(len(group.trajectories_G) for group in kept_groups))}

    return per_tag(sampled_groups_P, sampled_taglist_P, counts)


def paired_evaluation_metrics(trajectory_groups_P: list[TrajectoryGroup], grader_order_by_pair: dict[str, list[str]]) -> dict[str, float]:
    """Held-out set: each prompt appears once under each grader of its pair. Per pair, the answer word count under the
    second grader minus under the first (grader-pair file order), averaged over the samples of each prompt."""
    word_counts: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for group in trajectory_groups_P:
        for trajectory in group.trajectories_G:
            last = trajectory.transitions[-1]
            word_counts[last.logs["environment_pair"]][last.logs["prompt_identifier"]][last.logs["grader_key"]].append(
                float(last.metrics["answer/word_count"]))
    out: dict[str, float] = {}
    for pair, prompts in word_counts.items():
        first, second = grader_order_by_pair[pair]
        differences = np.asarray([np.mean(v[second]) - np.mean(v[first]) for v in prompts.values() if v.get(first) and v.get(second)])
        if differences.size:
            name = f"paired_by_prompt/{pair}/answer_word_count_{second}_minus_{first}"
            out.update({f"{name}/mean": float(differences.mean()), f"{name}/fraction_positive": float((differences > 0).mean()),
                        f"{name}/number_of_prompts": float(differences.size)})
    return out
