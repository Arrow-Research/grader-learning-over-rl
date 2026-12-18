"""The training loop, and every patch of tinker-cookbook internals (the cookbook is pinned to one git revision in
pyproject.toml). `install` replaces:
  tinker_cookbook.rl.train.compute_advantages           -> the run's advantage normalisation (advantage_normalisation.py)
  tinker_cookbook.rl.train.compute_trajectory_metrics   -> cookbook metrics minus `by_group/*`, plus metrics.group_statistics
  tinker_cookbook.rl.metric_util.compute_trajectory_metrics -> (held-out evaluator) cookbook metrics plus group statistics
                                                           and paired-by-prompt metrics
  tinker_cookbook.rl.train.do_sync_training             -> `do_pipelined_training` below
  tinker_cookbook.rl.rollouts.do_group_rollout (and the name imported into metric_util)
                                                        -> `do_group_rollout_with_token_cap_of_pair`: each environment
                                                           pair's own cap on sampled tokens per turn, in training and
                                                           in the held-out evaluation

Pipelined loop with sampling lag L. Batch t is exactly `dataset.get_batch(t)`, trained on as a whole at step t, and
sampled with the policy from before step max(t - L, start): while step t trains, batch t + L is already being sampled.
The importance-sampling loss uses the sampling log-probabilities, so it corrects for the lag. L = 0 is the synchronous
loop. Per step: sample (with dynamic sampling when the run sets it), write the rollout summaries of every sampled
rollout, remove constant-reward groups, normalise advantages, take one optimiser step.

Held-out evaluation runs every `eval_every` steps concurrently with that step, with the policy from before the step, so
the evaluation at step t measures the policy after t updates; with `evaluate_at_final_step` the final policy is
evaluated once more and logged at step = number of steps.

Resuming. The cookbook restarts from the last saved checkpoint S (weights and optimiser state). Batches S .. S + L are
then sampled with the policy restored at S (sampling in flight when the run stopped was not saved), so their lag is
0 .. L - 1 instead of L; prompts are identical. A held-out evaluation already logged at step S is not repeated.

Variable suffixes follow tinker-cookbook: `_P` marks a list with one entry per prompt group of a batch, `_G` one entry
per rollout of a group.

Extra per-step metrics: sampling/policy_lag_in_steps, time/sampling_batch_wall_seconds,
time/waiting_for_sampled_batch_seconds, sampling/batch_skipped_because_every_group_failed (1 at a step whose groups all
failed to sample: no training step is taken) and sampling/batches_skipped_because_every_group_failed_so_far.
"""
from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tinker
from tinker_cookbook.completers import TinkerTokenCompleter
from tinker_cookbook.rl import data_processing as cookbook_data_processing
from tinker_cookbook.rl import metric_util as cookbook_metric_util
from tinker_cookbook.rl import rollouts as cookbook_rollouts
from tinker_cookbook.rl import train as cookbook_train
from tinker_cookbook.rl.rollout_logging import RolloutSummaryGroup
from tinker_cookbook.rl.types import EnvGroupBuilder, RLDataset, TrajectoryGroup
from tinker_cookbook.utils import trace
from tinker_cookbook.utils.misc_utils import iteration_dir, safezip

from grader_learning.jsonl import iter_jsonl
from grader_learning.rl_training import dynamic_sampling, metrics
from grader_learning.rl_training.advantage_normalisation import (PER_GRADER_STD_OF_TRAINING_STEP_FLOORED, compute_normalised_advantages,
                                                                 per_grader_advantage_scaling_metrics)

logger = logging.getLogger(__name__)


@dataclass
class TrainingLoopSettings:
    advantage_normalisation: str = "group_std"
    advantage_std_floor: float | None = None
    sampling_lag_steps: int = 0
    evaluate_at_final_step: bool = True
    expansion_rollouts_per_prompt: int | None = None  # dynamic sampling; None = every prompt is sampled once
    grader_order_by_pair: dict[str, list[str]] = field(default_factory=dict)  # names the paired held-out metrics
    extra_wandb_config: dict[str, Any] = field(default_factory=dict)  # pushed into wandb.config at the start of training


SETTINGS = TrainingLoopSettings()
_cookbook_compute_trajectory_metrics = cookbook_metric_util.compute_trajectory_metrics
_cookbook_remove_constant_reward_groups = cookbook_data_processing.remove_constant_reward_groups
_cookbook_do_group_rollout = cookbook_rollouts.do_group_rollout


def install(settings: TrainingLoopSettings) -> None:
    """Set the loop settings and patch the cookbook (module docstring). Call once, before `cookbook_train.main`."""
    SETTINGS.__dict__.update(settings.__dict__)
    cookbook_train.compute_advantages = configured_compute_advantages
    cookbook_train.compute_trajectory_metrics = compute_training_trajectory_metrics
    cookbook_metric_util.compute_trajectory_metrics = compute_evaluation_trajectory_metrics
    cookbook_train.do_sync_training = do_pipelined_training
    cookbook_rollouts.do_group_rollout = do_group_rollout_with_token_cap_of_pair
    cookbook_metric_util.do_group_rollout = do_group_rollout_with_token_cap_of_pair


async def do_group_rollout_with_token_cap_of_pair(env_group_builder: EnvGroupBuilder, policy: TinkerTokenCompleter, strategy=None):
    """The cookbook's `do_group_rollout` with the policy's `max_tokens` set to the builder's `max_tokens_per_turn`."""
    policy = dataclasses.replace(policy, max_tokens=int(env_group_builder.max_tokens_per_turn))
    return await _cookbook_do_group_rollout(env_group_builder, policy, strategy=strategy)


def configured_compute_advantages(trajectory_groups_P: list[TrajectoryGroup]):
    return compute_normalised_advantages(trajectory_groups_P, SETTINGS.advantage_normalisation, SETTINGS.advantage_std_floor)


def _group_statistics(trajectory_groups_P: list[TrajectoryGroup]) -> dict[str, float]:
    return metrics.group_statistics(trajectory_groups_P, configured_compute_advantages)


def compute_training_trajectory_metrics(trajectory_groups_P, taglist_P):
    """Metrics of a training batch after the constant-reward filter. The cookbook's `by_group/*` keys are dropped
    (after the filter they are constant)."""
    out = {key: value for key, value in _cookbook_compute_trajectory_metrics(trajectory_groups_P, taglist_P).items()
           if "/by_group/" not in key}
    out.update(metrics.per_tag(trajectory_groups_P, taglist_P, _group_statistics))
    return out


def compute_evaluation_trajectory_metrics(trajectory_groups_P, taglist_P):
    out = dict(_cookbook_compute_trajectory_metrics(trajectory_groups_P, taglist_P))
    if trajectory_groups_P:
        out.update(metrics.per_tag(trajectory_groups_P, taglist_P, _group_statistics))
        out.update({f"env/all/{key}": value
                    for key, value in metrics.paired_evaluation_metrics(trajectory_groups_P, SETTINGS.grader_order_by_pair).items()})
    return out


def _push_extra_wandb_config() -> None:
    try:
        import wandb

        if wandb.run is not None and SETTINGS.extra_wandb_config:
            wandb.run.config.update(SETTINGS.extra_wandb_config, allow_val_change=True)
    except Exception as exception:  # logging must never break training
        logger.warning("could not push extra config to wandb: %s", exception)


@dataclass
class SampledBatch:
    batch_index: int
    policy_step: int  # number of training steps behind the weights the batch was sampled with
    builders_P: list[EnvGroupBuilder]
    results_P: list[TrajectoryGroup | None]  # None = the group failed to sample
    spans: list
    launched_at: float
    finished_at: float


async def _sample_batch(batch_index: int, policy_step: int, sampling_client: tinker.SamplingClient, dataset: RLDataset,
                        config, strategy) -> SampledBatch:
    launched_at = time.time()
    builders_P = list(dataset.get_batch(batch_index))
    with trace.trace_iteration(step=batch_index) as sampling_window, cookbook_train._get_logtree_scope(
            output_dir=iteration_dir(config.log_path, batch_index), num_groups_to_log=config.num_groups_to_log, f_name="train",
            scope_name=f"RL Iteration {batch_index} (sampled with policy {policy_step})"):

        def sample_prompt(index: int, builder: EnvGroupBuilder):
            def sample_group(group_builder: EnvGroupBuilder):
                return cookbook_train.do_group_rollout_and_filter_constant_reward(
                    sampling_client, group_builder, max_tokens=config.max_tokens, temperature=config.temperature,
                    do_remove_constant_reward_groups=False, enable_logging=index < config.num_groups_to_log, strategy=strategy)

            if SETTINGS.expansion_rollouts_per_prompt is None:
                return sample_group(builder)
            return dynamic_sampling.sample_group_with_expansion(sample_group, builder, SETTINGS.expansion_rollouts_per_prompt)

        results_P = await asyncio.gather(*(sample_prompt(index, builder) for index, builder in enumerate(builders_P)))
    logger.info(f"[pipeline] sampled batch {batch_index} with policy {policy_step} in {time.time() - launched_at:.0f}s")
    return SampledBatch(batch_index, policy_step, builders_P, list(results_P), list(sampling_window.spans), launched_at, time.time())


def filter_constant_reward_groups(builders_P: list[EnvGroupBuilder], trajectory_groups_P: list[TrajectoryGroup]
                                  ) -> tuple[list[EnvGroupBuilder], list[TrajectoryGroup], list[bool]]:
    """The cookbook's rule (drop groups with all-equal rewards; keep one group if all are constant), builders kept aligned."""
    kept_ids = {id(group) for group in _cookbook_remove_constant_reward_groups(trajectory_groups_P)}
    kept_P = [id(group) in kept_ids for group in trajectory_groups_P]
    return ([b for b, kept in zip(builders_P, kept_P) if kept], [g for g, kept in zip(trajectory_groups_P, kept_P) if kept], kept_P)


def held_out_evaluation_already_logged(log_path, step: int) -> bool:
    """Whether metrics.jsonl already holds held-out evaluation metrics (`test/...`) at `step`."""
    path = Path(log_path) / "metrics.jsonl"
    if not path.exists():
        return False
    rows = iter_jsonl(path)
    return any(row.get("step") == step and any(key.startswith("test/") for key in row) for row in rows)


async def do_pipelined_training(start_batch: int, end_batch: int, num_batches: int, config, training_client,
                                kl_reference_client, evaluators: list, dataset: RLDataset, ml_logger, tokenizer,
                                error_counter=None, strategy=None, rolling_mgr=None):
    """Drop-in for `tinker_cookbook.rl.train.do_sync_training` (module docstring)."""
    lag = SETTINGS.sampling_lag_steps
    _push_extra_wandb_config()
    evaluated_at_start = start_batch > 0 and held_out_evaluation_already_logged(config.log_path, start_batch)
    sampling_client, _ = await cookbook_train.save_checkpoint_and_get_sampling_client(
        training_client, start_batch, config.log_path, config.save_every, start_batch, config.ttl_seconds)
    pending: dict[int, asyncio.Task[SampledBatch]] = {}

    def launch(batch_index: int, client, policy_step: int) -> None:
        if batch_index < end_batch and batch_index not in pending:
            pending[batch_index] = asyncio.create_task(_sample_batch(batch_index, policy_step, client, dataset, config, strategy),
                                                       name=f"sample_batch_{batch_index}", context=contextvars.Context())

    for batch_index in range(start_batch, start_batch + lag + 1):
        launch(batch_index, sampling_client, start_batch)
    previous_step_done_at = time.time()
    policy_step = start_batch  # training steps behind the current sampling client's weights
    batches_skipped = 0
    try:
        for i_batch in range(start_batch, end_batch):
            step_metrics: dict[str, Any] = {"progress/batch": i_batch, "optim/lr": config.learning_rate,
                                            "progress/done_frac": (i_batch + 1) / num_batches}
            with trace.trace_iteration(step=i_batch) as window:
                eval_task = None
                if config.eval_every > 0 and i_batch % config.eval_every == 0 and not (i_batch == start_batch and evaluated_at_start):
                    eval_task = asyncio.create_task(
                        cookbook_train.run_evaluations_parallel(evaluators, sampling_client, config, i_batch), name=f"eval_{i_batch}")
                async with trace.scope_span("waiting_for_sampled_batch"):
                    sampled = await pending.pop(i_batch)
                window.merge_spans(sampled.spans)
                step_metrics["sampling/policy_lag_in_steps"] = i_batch - sampled.policy_step
                step_metrics["time/sampling_batch_wall_seconds"] = sampled.finished_at - sampled.launched_at
                step_metrics["time/waiting_for_sampled_batch_seconds"] = max(0.0, sampled.finished_at - previous_step_done_at)
                if error_counter is not None:
                    for result in sampled.results_P:
                        error_counter.ingest(result)
                successful = [(b, g) for b, g in safezip(sampled.builders_P, sampled.results_P) if g is not None]
                step_metrics["sampling/batch_skipped_because_every_group_failed"] = float(not successful)
                if not successful:
                    batches_skipped += 1
                    logger.error(f"[pipeline] batch {i_batch}: every one of its {len(sampled.builders_P)} groups failed; no training "
                                 f"step at step {i_batch} (the policy stays at step {policy_step})")
                else:
                    sampling_client, train_step_metrics = await _train_on_sampled_batch(
                        i_batch, sampled.policy_step, [b for b, _ in successful], [g for _, g in successful], config, training_client,
                        kl_reference_client, tokenizer)
                    step_metrics.update(train_step_metrics)
                    policy_step = i_batch + 1
                step_metrics["sampling/batches_skipped_because_every_group_failed_so_far"] = float(batches_skipped)
                launch(i_batch + 1 + lag, sampling_client, policy_step)
                previous_step_done_at = time.time()
                if rolling_mgr is not None:
                    await rolling_mgr.maybe_save_async(step=i_batch + 1, loop_state={"batch": i_batch + 1})
                if eval_task is not None:
                    async with trace.scope_span("waiting_for_eval"):
                        step_metrics.update(await eval_task)
            step_metrics.update(window.get_timing_metrics())
            if error_counter is not None:
                step_metrics.update(error_counter.get_metrics())
            window.write_spans_jsonl(Path(config.log_path) / "timing_spans.jsonl", step=i_batch)
            ml_logger.log_metrics(step_metrics, step=i_batch)
        if SETTINGS.evaluate_at_final_step and end_batch > start_batch and config.eval_every > 0:
            logger.info(f"[pipeline] final-step held-out evaluation at step {end_batch}")
            final_metrics: dict[str, Any] = {"progress/batch": end_batch}
            final_metrics.update(await cookbook_train.run_evaluations_parallel(evaluators, sampling_client, config, end_batch))
            ml_logger.log_metrics(final_metrics, step=end_batch)
    finally:
        for task in pending.values():
            task.cancel()


async def _train_on_sampled_batch(i_batch: int, sampled_with_policy_step: int, builders_P: list[EnvGroupBuilder],
                                  trajectory_groups_P: list[TrajectoryGroup], config, training_client, kl_reference_client,
                                  tokenizer) -> tuple[tinker.SamplingClient, dict[str, Any]]:
    """Write the batch's rollout summaries, compute the pre-filter metrics, remove constant-reward groups and take one
    training step. Returns (sampling client with the updated weights, the step's metrics)."""
    taglist_P = [builder.logging_tags() for builder in builders_P]
    cookbook_train._maybe_export_rollout_summary_jsonl(
        config=config, output_dir=iteration_dir(config.log_path, i_batch), base_name="train", split="train", iteration=i_batch,
        groups_P=[RolloutSummaryGroup(trajectory_group=group, tags=tags, sampling_client_step=sampled_with_policy_step)
                  for group, tags in safezip(trajectory_groups_P, taglist_P)])
    step_metrics = metrics.per_tag(trajectory_groups_P, taglist_P, metrics.all_sampled_rollout_means)
    if SETTINGS.expansion_rollouts_per_prompt is not None:
        step_metrics.update(metrics.per_tag(trajectory_groups_P, taglist_P,
                                            lambda groups: dynamic_sampling.batch_metrics(groups, metrics.PRE_FILTER_METRIC_PREFIXES)))
    if config.remove_constant_reward_groups:
        kept_builders_P, kept_groups_P, kept_P = filter_constant_reward_groups(builders_P, trajectory_groups_P)
    else:
        kept_builders_P, kept_groups_P, kept_P = builders_P, trajectory_groups_P, [True] * len(builders_P)
    step_metrics.update(metrics.constant_reward_filter_counts(trajectory_groups_P, taglist_P, kept_P))
    if SETTINGS.advantage_normalisation == PER_GRADER_STD_OF_TRAINING_STEP_FLOORED:
        step_metrics.update(per_grader_advantage_scaling_metrics(trajectory_groups_P, SETTINGS.advantage_std_floor))
    sampling_client, train_step_metrics = await cookbook_train.do_train_step_and_get_sampling_client(
        config, i_batch, training_client, kl_reference_client, tokenizer, kept_builders_P, kept_groups_P)
    step_metrics.update(train_step_metrics)
    return sampling_client, step_metrics
