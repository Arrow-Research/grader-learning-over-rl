"""Pipeline stage 6: RL training of one run config, with held-out evaluations during training.
Code: src/grader_learning/rl_training/train.py; config keys: src/grader_learning/rl_training/run_config.py.

  uv run python scripts/06_train_rl.py --config configs/illustration_2_three_pairs/three_pairs_rl_headline_seed_3.yaml
  uv run python scripts/06_train_rl.py --config configs/illustration_1_length_targets/length_targets_rl_headline_seed_2.yaml --dry-run
  uv run python scripts/06_train_rl.py --config <run config> --smoke     # 3 steps, 4 prompts per pair, run name suffix _smoke

Outputs: outputs/rl/<run name>/ (run name = config file stem). Rerun the identical command to resume.
"""
from grader_learning.rl_training.train import main

if __name__ == "__main__":
    main()
