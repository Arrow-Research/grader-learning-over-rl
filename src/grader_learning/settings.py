"""Settings shared by every pipeline stage: repository paths, the base model, API keys and the Weights & Biases
destination of the training runs.

API keys (Tinker, OpenRouter, W&B) are read from environment variables. `load_api_keys()` additionally loads the
dotenv file named by the environment variable GRADER_LEARNING_ENV_FILE, or `.env` in the repository root when that
variable is unset (see `.env.example`). Variables already set in the environment are never overridden.

Outputs: every stage writes under OUTPUTS_DIR, `outputs/` in the repository root unless the environment variable
GRADER_LEARNING_OUTPUTS_DIR names another directory (for example a copy restored from the published datasets by
`scripts/01_download_inputs.py --post-runs`). Paths in configs that start with `outputs/` (NTP run directories) are
resolved under OUTPUTS_DIR by `repository_path`.

W&B: runs go to project $WANDB_PROJECT (default "grader-learning") under entity $WANDB_ENTITY (default: the API
key's default entity). Both variables are the ones the wandb library itself reads.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"  # committed task prompt pools (data/task_prompt_pools/) and downloaded inputs (data/downloads/, not committed)
OUTPUTS_DIR_VARIABLE = "GRADER_LEARNING_OUTPUTS_DIR"
OUTPUTS_DIR = Path(os.path.expanduser(os.environ.get(OUTPUTS_DIR_VARIABLE) or REPO_ROOT / "outputs")).absolute()  # every run's outputs, one directory per run

BASE_MODEL = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"
LORA_RANK = 32

ENV_FILE_VARIABLE = "GRADER_LEARNING_ENV_FILE"
DEFAULT_WANDB_PROJECT = "grader-learning"


def repository_path(path: str | Path) -> Path:
    """A repository-relative path as written in a config; one under `outputs/` resolves under OUTPUTS_DIR."""
    parts = Path(path).parts
    return OUTPUTS_DIR.joinpath(*parts[1:]) if parts and parts[0] == "outputs" else REPO_ROOT / path


def shown_path(path: Path) -> str:
    """A path as printed and recorded: relative to the repository root when inside it, else absolute."""
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def load_api_keys() -> Path:
    """Load the dotenv file ($GRADER_LEARNING_ENV_FILE, else REPO_ROOT/.env) if it exists; return its path."""
    path = Path(os.path.expanduser(os.environ.get(ENV_FILE_VARIABLE) or REPO_ROOT / ".env"))
    if path.exists():
        load_dotenv(path)
    return path


def wandb_project() -> str:
    return os.environ.get("WANDB_PROJECT") or DEFAULT_WANDB_PROJECT


def wandb_entity() -> str | None:
    return os.environ.get("WANDB_ENTITY") or None
