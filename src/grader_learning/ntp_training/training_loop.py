"""Tinker LoRA next-token-prediction training loop: one seeded shuffle of the datums per epoch, batches of `batch_size`,
Adam with a linear warm-up then a constant (or cosine) learning rate; one checkpoint at the end of the run.

Files in the run directory:
    metrics.jsonl       one line per step: learning rate, loss per loss-weighted token, tokens (in all and per source)
    checkpoints.json    {"checkpoints": [{"name", "step", "state_path", "sampler_path"}], "final": <name>}
    resume_states.json  optimiser states saved every `resume_state_every_steps` steps, for resuming only
Resume: rerunning continues from the latest resume state (weights and optimiser state), skips the steps already done (the
data order is a function of the seed) and truncates metrics.jsonl to those steps.
"""

from __future__ import annotations

import json
import math
import pathlib
import random
import time
from dataclasses import dataclass

import tinker
from tinker import Datum

from grader_learning.jsonl import read_jsonl


@dataclass
class TrainingConfig:
    run_name: str
    base_model: str
    lora_rank: int
    learning_rate: float
    warmup_steps: int
    schedule: str  # "constant" or "cosine" (after the warm-up)
    batch_size: int
    number_of_epochs: int
    max_length: int
    seed: int
    beta1: float = 0.9
    beta2: float = 0.95
    weight_decay: float = 0.0
    resume_state_every_steps: int = 100
    train_price_per_million_tokens: float = 2.552  # USD, Nemotron-3-Super on Tinker


def learning_rate_at(step: int, total_steps: int, config: TrainingConfig) -> float:
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    if config.schedule == "constant":
        return config.learning_rate
    fraction = (step - config.warmup_steps) / max(1, total_steps - config.warmup_steps)
    return config.learning_rate * 0.5 * (1 + math.cos(math.pi * fraction))


def total_steps_for(number_of_datums: int, config: TrainingConfig) -> int:
    return math.ceil(number_of_datums / config.batch_size) * config.number_of_epochs


def batch_orders(number_of_datums: int, config: TrainingConfig) -> list[list[int]]:
    """Datum indices of every step, in order (one seeded shuffle per epoch)."""
    rng = random.Random(config.seed)
    steps_per_epoch = math.ceil(number_of_datums / config.batch_size)
    batches = []
    for _ in range(config.number_of_epochs):
        order = list(range(number_of_datums))
        rng.shuffle(order)
        batches += [order[b * config.batch_size:(b + 1) * config.batch_size] for b in range(steps_per_epoch)]
    return batches


def number_of_target_tokens(datum: Datum) -> int:
    return len(datum.loss_fn_inputs["target_tokens"].data)


def train(data: list[Datum], sources: list[str], config: TrainingConfig, run_directory: pathlib.Path, wandb_run=None) -> dict:
    if len(sources) != len(data):
        raise ValueError(f"{len(sources)} source tags for {len(data)} datums")
    total = total_steps_for(len(data), config)
    steps_per_epoch = total // config.number_of_epochs
    checkpoints_path, metrics_path = run_directory / "checkpoints.json", run_directory / "metrics.jsonl"
    resume_path = run_directory / "resume_states.json"
    if checkpoints_path.exists():
        print(f"{checkpoints_path} exists: the run is finished", flush=True)
        return json.loads(checkpoints_path.read_text())
    resume_states = json.loads(resume_path.read_text()) if resume_path.exists() else []

    service = tinker.ServiceClient()
    start_step = 0
    if resume_states:
        start_step, state_path = resume_states[-1]["step"], resume_states[-1]["state_path"]
        client = service.create_training_client_from_state_with_optimizer(state_path)
        print(f"resuming from step {start_step} ({state_path})", flush=True)
    else:
        client = service.create_lora_training_client(base_model=config.base_model, rank=config.lora_rank, seed=config.seed,
                                                     train_mlp=True, train_attn=True, train_unembed=True)
    if hasattr(client, "result"):  # some tinker versions return a future here
        client = client.result()
    previous_metrics = read_jsonl(metrics_path) if metrics_path.exists() else []
    metrics_path.write_text("".join(json.dumps(m) + "\n" for m in previous_metrics if m["step"] <= start_step))
    print(f"{len(data)} datums, {config.number_of_epochs} epoch(s), batch {config.batch_size} -> {total} steps", flush=True)

    batches = batch_orders(len(data), config)
    tokens_seen, tokens_seen_by_source = 0, {}
    for indices in batches[:start_step]:  # token counters as they were at the resume step
        for i in indices:
            tokens_seen += number_of_target_tokens(data[i])
            tokens_seen_by_source[sources[i]] = tokens_seen_by_source.get(sources[i], 0) + number_of_target_tokens(data[i])

    start_time = time.time()
    with metrics_path.open("a") as metrics:
        for step in range(start_step, total):
            indices = batches[step]
            batch = [data[i] for i in indices]
            learning_rate = learning_rate_at(step, total, config)
            adam = tinker.AdamParams(learning_rate=learning_rate, beta1=config.beta1, beta2=config.beta2,
                                     weight_decay=config.weight_decay)
            forward_backward = client.forward_backward(batch, "cross_entropy")
            optimiser_step = client.optim_step(adam)
            result = forward_backward.result().metrics
            optimiser_step.result()
            processed_tokens = sum(number_of_target_tokens(d) for d in batch)
            loss_weighted_tokens = sum(sum(d.loss_fn_inputs["weights"].data) for d in batch)
            tokens_seen += processed_tokens
            for i in indices:
                tokens_seen_by_source[sources[i]] = tokens_seen_by_source.get(sources[i], 0) + number_of_target_tokens(data[i])
            record = {"step": step + 1, "epoch": step // steps_per_epoch, "learning_rate": learning_rate,
                      "loss_per_token": result.get("loss:sum", float("nan")) / max(1, loss_weighted_tokens),
                      "tokens": processed_tokens, "tokens_seen": tokens_seen,
                      "cost_so_far_usd": tokens_seen * config.train_price_per_million_tokens / 1e6,
                      "elapsed_seconds": round(time.time() - start_time),
                      **{f"{tag}_tokens_seen": n for tag, n in sorted(tokens_seen_by_source.items())}}
            metrics.write(json.dumps(record) + "\n")
            metrics.flush()
            if wandb_run is not None:
                wandb_run.log({f"ntp/{k}": v for k, v in record.items() if k != "step"}, step=step + 1)
            if step % 10 == 0 or step == total - 1:
                print(record, flush=True)
            done = step + 1
            if done < total and done % config.resume_state_every_steps == 0:
                state_path = client.save_state(f"{config.run_name}_resume_step_{done}").result().path
                resume_states.append({"step": done, "state_path": state_path})
                resume_path.write_text(json.dumps(resume_states, indent=1) + "\n")

    name = f"{config.run_name}_final"
    sampler_path = client.save_weights_for_sampler(name).result().path
    state_path = client.save_state(name).result().path
    checkpoints = {"checkpoints": [{"name": name, "step": total, "state_path": state_path, "sampler_path": sampler_path}],
                   "final": name}
    checkpoints_path.write_text(json.dumps(checkpoints, indent=2) + "\n")
    print(f"saved {name}: {sampler_path}", flush=True)
    return checkpoints
