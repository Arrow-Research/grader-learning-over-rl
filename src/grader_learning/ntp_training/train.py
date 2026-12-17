"""NTP fine-tuning of the base model (LoRA, Tinker) on an SDF token mix, FineWeb web text and replay, driven by one run
config (entry points scripts/03_build_ntp_token_mix.py and scripts/04_train_ntp.py). The result is the pre-RL checkpoint.

Run config keys (file stem = run name):
    sdf_corpus   run name of an SDF corpus (outputs/sdf_corpora/<name>/corpus.jsonl)
    token_mix    seed, total_tokens, categories [{name, select: {location field: value or [values]}, share}] (token_mix.py)
    web_text     pool (path of the FineWeb pool, see scripts/01_download_inputs.py), token_budget
    replay       episodes (path), token_share (of all loss-weighted tokens), maximum_passes
    training     base_model, lora_rank, learning_rate, warmup_steps, schedule, batch_size, number_of_epochs, max_length, seed

Output directory outputs/ntp/<run name>/: token_mix.jsonl and token_mix_summary.json (stage 3, lineage in
token_mix_config.json), config.json (lineage of the training run), data_summary.json (composition, steps, chosen replay
episodes), metrics.jsonl, checkpoints.json, resume_states.json, wandb_run.json.
"""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path

import yaml

from grader_learning.jsonl import read_jsonl
from grader_learning.lineage import write_config
from grader_learning.ntp_training.token_mix import select_token_mix, write_token_mix
from grader_learning.ntp_training.training_data import (TrainingDataSummary, add_replay_data, add_sdf_and_web_data,
                                                        load_replay_episodes, load_web_text_pool)
from grader_learning.ntp_training.training_loop import TrainingConfig, total_steps_for, train
from grader_learning.sdf_corpora.corpus_run import corpus_directory
from grader_learning.settings import OUTPUTS_DIR, REPO_ROOT, wandb_entity, wandb_project

CONFIG_KEYS = {"stage", "description", "sdf_corpus", "token_mix", "web_text", "replay", "training"}


def load_ntp_config(path: str | Path) -> dict:
    config = yaml.safe_load(Path(path).read_text())
    unknown = set(config) - CONFIG_KEYS
    if unknown or config.get("stage") != "ntp":
        raise SystemExit(f"{path}: not an ntp config (stage {config.get('stage')!r}, unknown keys {sorted(unknown)})")
    return {"run_name": Path(path).stem, **config}


def run_directory(config: dict) -> Path:
    return OUTPUTS_DIR / "ntp" / config["run_name"]


def corpus_path(config: dict) -> Path:
    return corpus_directory(config["sdf_corpus"]) / "corpus.jsonl"


def compute_token_mix(config: dict) -> tuple[list[dict], dict]:
    mix = config["token_mix"]
    return select_token_mix(read_jsonl(corpus_path(config)), mix["seed"], mix["total_tokens"], mix["categories"])


def build_token_mix(config: dict) -> dict:
    """Write token_mix.jsonl and token_mix_summary.json into the run directory (skipped when they exist)."""
    directory = run_directory(config)
    write_config(directory, {"sdf_corpus": config["sdf_corpus"], "token_mix": config["token_mix"]},
                 inputs={"sdf_corpus": corpus_path(config)}, filename="token_mix_config.json")
    path = directory / "token_mix.jsonl"
    if path.exists():
        return json.loads((directory / "token_mix_summary.json").read_text())
    return write_token_mix(path, *compute_token_mix(config))


def input_paths(config: dict) -> dict[str, Path]:
    return {"token_mix": run_directory(config) / "token_mix.jsonl", "web_text_pool": REPO_ROOT / config["web_text"]["pool"],
            "replay_episodes": REPO_ROOT / config["replay"]["episodes"]}


def training_config(config: dict) -> TrainingConfig:
    return TrainingConfig(run_name=config["run_name"], **config["training"])


def build_training_data(config: dict, sdf_rows: list[dict]):
    """(datums, source tags, summary, chosen replay episode ids), in the order described in training_data.py."""
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    training = config["training"]
    tokenizer = get_tokenizer(training["base_model"])
    data, sources, summary = [], [], TrainingDataSummary()
    add_sdf_and_web_data(sdf_rows, load_web_text_pool(REPO_ROOT / config["web_text"]["pool"]), config["web_text"]["token_budget"],
                         tokenizer, training["max_length"], data, sources, summary)
    replay = config["replay"]
    chosen = add_replay_data(load_replay_episodes(REPO_ROOT / replay["episodes"]), replay["token_share"], training["max_length"],
                             seed=training["seed"], max_passes=replay["maximum_passes"], data=data, sources=sources,
                             summary=summary)
    return data, sources, summary, [r.get("episode_id") for r in chosen]


def data_summary_of(data, sources, summary, chosen_replay_ids, config: TrainingConfig) -> dict:
    processed_tokens = sum(len(d.loss_fn_inputs["target_tokens"].data) for d in data) * config.number_of_epochs
    return {**summary.as_dict(), "datums": len(data), "datums_by_source": {t: sources.count(t) for t in sorted(set(sources))},
            "total_steps": total_steps_for(len(data), config), "processed_tokens": processed_tokens,
            "estimated_cost_usd": round(processed_tokens * config.train_price_per_million_tokens / 1e6, 2),
            "chosen_replay_episode_ids": chosen_replay_ids}


def run_ntp(config_path: str | Path, dry_run: bool = False) -> dict:
    config = load_ntp_config(config_path)
    directory = run_directory(config)
    mix_path = directory / "token_mix.jsonl"
    if mix_path.exists():
        sdf_rows = read_jsonl(mix_path)
    elif dry_run:
        sdf_rows, _ = compute_token_mix(config)
    else:
        raise SystemExit(f"{mix_path} is missing: run scripts/03_build_ntp_token_mix.py --config {config_path} first")
    trainer_config = training_config(config)
    data, sources, summary, chosen = build_training_data(config, sdf_rows)
    data_summary = data_summary_of(data, sources, summary, chosen, trainer_config)
    print(json.dumps({k: v for k, v in data_summary.items() if k != "chosen_replay_episode_ids"}, indent=2), flush=True)
    if dry_run:
        return data_summary
    settings = {k: v for k, v in config.items() if k not in ("run_name", "description")}
    write_config(directory, settings, inputs=input_paths(config))
    (directory / "data_summary.json").write_text(json.dumps(data_summary, indent=2) + "\n")
    wandb_run = None
    if os.environ.get("WANDB_MODE") != "disabled":
        import wandb

        id_path = directory / "wandb_run.json"
        run_id = json.loads(id_path.read_text())["id"] if id_path.exists() else secrets.token_hex(4)
        wandb_run = wandb.init(project=wandb_project(), entity=wandb_entity(), name=config["run_name"], id=run_id,
                               resume="allow", job_type="ntp", config={"run_config": settings, "data_summary": data_summary})
        id_path.write_text(json.dumps({"id": run_id, "url": wandb_run.url}) + "\n")
        print(f"wandb: {wandb_run.url}", flush=True)
    checkpoints = train(data, sources, trainer_config, directory, wandb_run)
    if wandb_run is not None:
        wandb_run.finish()
    return checkpoints
