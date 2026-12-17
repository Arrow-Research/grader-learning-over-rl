"""RL training of one run config on Tinker (entry point: scripts/06_train_rl.py).

Writes into `outputs/rl/<run name>/`:
  lineage.json            the run's settings, the sha256 of every input file (run config, grader pairs, prompt templates,
                          nudge wordings, prompt pools), the initial checkpoint, command and git commit
  config.json, metrics.jsonl, checkpoints.jsonl, logs.log   written by tinker-cookbook
  iteration_<NNNNNN>/train_rollout_summaries.jsonl          every sampled training rollout of step N
  iteration_<NNNNNN>/eval_test_rollout_summaries.jsonl      the held-out evaluation of the policy after N updates
Rollout summaries hold the full system and user prompt, thinking and answer of every rollout, with its rewards and
metrics (`rollout_files.py` reads them). Metric names: `metrics.py`, `environments/episode_grading.py`.

Resuming: rerun the identical command. The run continues from its last saved checkpoint S; rows of metrics.jsonl for
steps that are run again are first moved to `metrics_rows_superseded_on_resume.jsonl`, so metrics.jsonl holds each step
once, and the rollout files of those steps are overwritten. A rerun with different settings or input files into an
existing run directory is refused. W&B: a resumed run continues the same W&B run (the run id is kept in
`wandb_run_id.txt`); W&B ignores steps logged again, so metrics.jsonl is the reference for them.

Checkpoints saved during training expire on Tinker after the cookbook's default time-to-live (7 days); the final
checkpoint does not expire.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import uuid
from pathlib import Path

from tinker_cookbook.rl import train as cookbook_train

from grader_learning.lineage import write_config
from grader_learning.rl_training import pipelined_loop
from grader_learning.rl_training.environment import MixtureDatasetBuilder
from grader_learning.rl_training.run_config import RLRunConfig, load_run_config, smoke_version
from grader_learning.settings import BASE_MODEL, LORA_RANK, OUTPUTS_DIR, REPO_ROOT, load_api_keys, wandb_entity, wandb_project
from grader_learning.environments.two_turn_episode import renderer_name_for_model

SAMPLING_TEMPERATURE = 1.0
SUPERSEDED_METRICS_FILE_NAME = "metrics_rows_superseded_on_resume.jsonl"


def run_directory(config: RLRunConfig) -> Path:
    return OUTPUTS_DIR / "rl" / config.run_name


def initial_checkpoint_state_path(initial_checkpoint: str | None) -> str | None:
    """The Tinker training-state path of the final checkpoint of the NTP run in directory `initial_checkpoint` (from its
    `checkpoints.json`: {"checkpoints": [{"name", "step", "state_path", "sampler_path"}, ...], "final": <name>});
    None for the off-the-shelf base model."""
    if initial_checkpoint is None:
        return None
    path = REPO_ROOT / initial_checkpoint / "checkpoints.json"
    if not path.exists():
        raise SystemExit(f"{path} does not exist: train that NTP run first (scripts/04_train_ntp.py)")
    record = json.loads(path.read_text())
    (final,) = [checkpoint for checkpoint in record["checkpoints"] if checkpoint["name"] == record["final"]]
    return final["state_path"]


def dataset_builder(config: RLRunConfig) -> MixtureDatasetBuilder:
    return MixtureDatasetBuilder(
        environment_pairs_json=json.dumps(config.environment_pairs), prompts_per_step=config.training.prompts_per_step,
        rollouts_per_prompt=config.training.rollouts_per_prompt, seed=config.seed,
        evaluation_prompts_per_pair=config.held_out_evaluation.prompts_per_environment_pair,
        evaluation_samples_per_prompt=config.held_out_evaluation.samples_per_prompt, model_name=BASE_MODEL)


def last_checkpoint_step(run_dir: Path) -> int:
    """Training steps completed according to the cookbook's checkpoints.jsonl (0 if there is none)."""
    path = run_dir / "checkpoints.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    rows = [row for row in rows if "state_path" in row]
    return int(rows[-1]["batch"]) if rows else 0


def move_metrics_rows_of_steps_to_run_again(run_dir: Path, start_step: int) -> int:
    """Move the metrics.jsonl rows that a run resumed at checkpoint step `start_step` logs again (every row at a later
    step, and the training row at `start_step`; a row at `start_step` holding only a final-step held-out evaluation is
    kept) to SUPERSEDED_METRICS_FILE_NAME. Returns the number of rows moved."""
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.exists():
        return 0
    kept, moved = [], []
    for line in metrics_path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        is_evaluation_only = all(key in ("step", "progress/batch") or key.startswith("test/") for key in row)
        (kept if row["step"] < start_step or (row["step"] == start_step and is_evaluation_only) else moved).append(line)
    if moved:
        with open(run_dir / SUPERSEDED_METRICS_FILE_NAME, "a") as handle:
            handle.writelines(line + "\n" for line in moved)
        temporary = metrics_path.with_suffix(".jsonl.rewriting")
        temporary.write_text("".join(line + "\n" for line in kept))
        temporary.replace(metrics_path)
    return len(moved)


def wandb_run_id(run_dir: Path) -> str:
    """The run's W&B id, created at the first launch and reused on every resume."""
    path = run_dir / "wandb_run_id.txt"
    if not path.exists():
        path.write_text(uuid.uuid4().hex[:12] + "\n")
    return path.read_text().strip()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="run config, e.g. configs/illustration_2_three_pairs/three_pairs_rl_headline_seed_3.yaml")
    parser.add_argument("--smoke", action="store_true", help="3-step version of the run (run name suffix _smoke)")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print the resolved plan and exit (no API calls)")
    arguments = parser.parse_args(argv)

    config = load_run_config(arguments.config)
    if arguments.smoke:
        config = smoke_version(config)
    builder = dataset_builder(config)
    environment_pairs = builder.environment_pairs()
    training_dataset, evaluation_dataset = builder.build_datasets()
    if config.training.number_of_steps > len(training_dataset):
        raise SystemExit(f"number_of_steps {config.training.number_of_steps} exceeds the {len(training_dataset)} full training "
                         "batches of this run (prompts per step, epochs and pool sizes)")
    run_dir = run_directory(config)
    input_files = {str(path.relative_to(REPO_ROOT)): path
                   for path in dict.fromkeys([config.path, *(path for pair in environment_pairs for path in pair.input_files())])}
    use_wandb = not arguments.no_wandb
    settings = {**config.settings(), "smoke": arguments.smoke, "base_model": BASE_MODEL, "lora_rank": LORA_RANK,
                "sampling_temperature": SAMPLING_TEMPERATURE, "kl_penalty_coefficient": 0.0}
    if arguments.dry_run:
        checkpoints_file = None if config.initial_checkpoint is None else REPO_ROOT / config.initial_checkpoint / "checkpoints.json"
        print(json.dumps({
            "run_name": config.run_name, "output_directory": str(run_dir), "settings": settings, "input_files": sorted(input_files),
            "initial_checkpoint_file": None if checkpoints_file is None else f"{checkpoints_file} ({'exists' if checkpoints_file.exists() else 'MISSING'})",
            "training_steps_available": len(training_dataset),
            "training_prompts_per_step": len(training_dataset.episode_prompts_for_step(0)),
            "held_out_evaluation_prompt_groups": len(evaluation_dataset.episode_prompts),
            "resumes_from_step": last_checkpoint_step(run_dir) if run_dir.exists() else None}, indent=2))
        return

    load_api_keys()
    initial_state_path = initial_checkpoint_state_path(config.initial_checkpoint)
    lineage = write_config(run_dir, {**settings, "initial_checkpoint_state_path": initial_state_path}, input_files, filename="lineage.json")
    start_step = last_checkpoint_step(run_dir)
    moved = move_metrics_rows_of_steps_to_run_again(run_dir, start_step)
    if moved:
        print(f"resume from step {start_step}: moved {moved} metrics.jsonl rows of steps to be run again to {SUPERSEDED_METRICS_FILE_NAME}", flush=True)
    if use_wandb:
        os.environ["WANDB_RUN_ID"] = wandb_run_id(run_dir)
        os.environ["WANDB_RESUME"] = "allow"
        os.environ["WANDB_NOTES"] = f"{config.description}\ncommit {lineage['git_commit']}{' (dirty)' if lineage['git_dirty'] else ''}"
        if wandb_entity():
            os.environ["WANDB_ENTITY"] = wandb_entity()

    pipelined_loop.install(pipelined_loop.TrainingLoopSettings(
        advantage_normalisation=config.training.advantage_normalisation,
        advantage_std_floor=config.training.advantage_std_floor,
        sampling_lag_steps=config.training.sampling_lag_steps,
        evaluate_at_final_step=config.held_out_evaluation.at_final_step,
        expansion_rollouts_per_prompt=None if config.dynamic_sampling is None else config.dynamic_sampling.expansion_rollouts_per_prompt,
        grader_order_by_pair={pair.name: list(pair.grader_pair.grader_keys) for pair in environment_pairs},
        extra_wandb_config={"grader_learning": lineage}))
    cookbook_config = cookbook_train.Config(
        learning_rate=config.training.learning_rate, dataset_builder=builder, model_name=BASE_MODEL,
        renderer_name=renderer_name_for_model(BASE_MODEL), lora_rank=LORA_RANK,
        max_tokens=max(pair.max_tokens_per_turn for pair in environment_pairs),  # replaced per pair by pipelined_loop
        temperature=SAMPLING_TEMPERATURE, log_path=str(run_dir), eval_every=config.held_out_evaluation.every_steps,
        save_every=config.training.save_checkpoint_every_steps, max_steps=config.training.number_of_steps,
        load_checkpoint_path=initial_state_path, kl_penalty_coef=0.0,
        wandb_project=wandb_project() if use_wandb else None, wandb_name=config.run_name if use_wandb else None,
        rollout_error_tolerance=True, remove_constant_reward_groups=config.training.remove_constant_reward_groups)
    print(f"RL {config.run_name}: pairs {[pair.name for pair in environment_pairs]}, {config.training.prompts_per_step} prompts x "
          f"{config.training.rollouts_per_prompt} rollouts per step, steps {start_step} -> {config.training.number_of_steps}, "
          f"initial checkpoint {config.initial_checkpoint or 'off-the-shelf base model'} -> {run_dir}", flush=True)
    asyncio.run(cookbook_train.main(cookbook_config))


if __name__ == "__main__":
    main()
