"""Pipeline stage 4: NTP fine-tuning (LoRA on Tinker) of the base model on one run's token mix, FineWeb web text and replay
(src/grader_learning/ntp_training/): the pre-RL checkpoint. Needs the token mix of stage 3.

  uv run python scripts/04_train_ntp.py --config configs/illustration_1_length_targets/length_targets_ntp.yaml
  uv run python scripts/04_train_ntp.py --config <config> --dry-run    # composition, steps and cost; no Tinker call

Outputs: outputs/ntp/<run name>/ (checkpoints.json names the final checkpoint). Needs TINKER_API_KEY, and WANDB_API_KEY
unless WANDB_MODE=disabled (or offline). Resumable: rerun the same command. On a small machine wrap it in
`systemd-run --scope -p MemoryMax=2500M --quiet --`.
"""
import argparse

from grader_learning.ntp_training.train import run_ntp
from grader_learning.settings import load_api_keys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="an ntp run config (YAML)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    load_api_keys()
    run_ntp(args.config, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
